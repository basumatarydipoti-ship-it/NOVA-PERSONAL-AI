"""Held-out task challenge runner for NOVA V2.

Runs a checkpoint against owner-approved evaluation-only prompts. Supports
transparent exact-match and required-term metrics; never claims semantic
understanding, trains weights, or promotes a checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Protocol

from .challenge_integrity import audit_heldout_isolation


class Generator(Protocol):
    def generate(self, prompt: str, **kwargs: Any) -> dict: ...


def _normalise(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def load_challenge_set(path: str | Path) -> tuple[list[dict], str]:
    source = Path(path)
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows = []
    seen = set()
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_no}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"line {line_no}: each record must be an object")
        if row.get("approved_for_evaluation") is not True or row.get("split") != "eval":
            raise ValueError(f"line {line_no}: evaluation approval and split='eval' required")
        task_id = row.get("task_id")
        prompt = row.get("prompt")
        expected = row.get("expected_answer")
        mode = row.get("grading_mode")
        if not all(isinstance(x, str) and x.strip() for x in (task_id, prompt, expected)):
            raise ValueError(f"line {line_no}: task_id, prompt and expected_answer are required")
        if task_id in seen:
            raise ValueError(f"line {line_no}: duplicate task_id")
        seen.add(task_id)
        if mode not in {"exact_match", "required_terms"}:
            raise ValueError(f"line {line_no}: unsupported grading_mode")
        terms = row.get("required_terms", [])
        if mode == "required_terms" and (
            not isinstance(terms, list) or not terms or
            any(not isinstance(term, str) or not term.strip() for term in terms)
        ):
            raise ValueError(f"line {line_no}: required_terms mode needs non-empty string terms")
        if mode == "exact_match" and terms:
            raise ValueError(f"line {line_no}: exact_match must not include required_terms")
        rows.append(row)
    if not rows:
        raise ValueError("challenge set is empty")
    return rows, digest


def run_heldout_challenge(*, engine: Generator, dataset_path: str | Path,
                          report_path: str | Path, max_new_tokens: int = 96,
                          comparison_dataset_paths: list[str | Path] | None = None) -> dict:
    """Generate answers and score only against the held-out expected outputs."""
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 1 <= max_new_tokens <= 512:
        raise ValueError("max_new_tokens must be between 1 and 512")
    rows, dataset_sha256 = load_challenge_set(dataset_path)
    isolation_audit = (
        audit_heldout_isolation(challenge_path=dataset_path, comparison_dataset_paths=comparison_dataset_paths)
        if comparison_dataset_paths is not None else None
    )
    if isolation_audit is not None and not isolation_audit["passed"]:
        raise ValueError("held-out challenge dataset overlaps with a comparison dataset")
    results = []
    for row in rows:
        generated = engine.generate(row["prompt"], max_new_tokens=max_new_tokens,
                                    temperature=0.2, top_k=1, top_p=1.0,
                                    repetition_penalty=1.0)
        answer = generated.get("text", "") if isinstance(generated, dict) else ""
        predicted = _normalise(answer)
        expected = _normalise(row["expected_answer"])
        if row["grading_mode"] == "exact_match":
            score = 1.0 if predicted == expected else 0.0
            passed = score == 1.0
            metric = {"exact_match": passed}
        else:
            terms = [_normalise(term) for term in row["required_terms"]]
            matches = [term for term in terms if term and term in predicted]
            score = len(matches) / len(terms)
            passed = score == 1.0
            metric = {"required_terms": terms, "matched_terms": matches,
                      "term_recall": round(score, 4)}
        results.append({
            "task_id": row["task_id"],
            "domain": str(row.get("domain", "unspecified")),
            "grading_mode": row["grading_mode"],
            "generated_answer": answer[:4000],
            "score": round(score, 4),
            "passed": passed,
            "metrics": metric,
        })
    passed_count = sum(item["passed"] for item in results)
    report = {
        "dataset_sha256": dataset_sha256,
        "isolation_audit": isolation_audit,
        "isolation_audit_performed": isolation_audit is not None,
        "task_count": len(results),
        "passed_tasks": passed_count,
        "failed_tasks": len(results) - passed_count,
        "pass_rate": round(passed_count / len(results), 4),
        "mean_score": round(sum(item["score"] for item in results) / len(results), 4),
        "results": results,
        "model": getattr(engine, "model_info", {"model": "test-or-custom-generator"}),
        "semantic_correctness_verified": False,
        "training_started": False,
        "checkpoint_changed": False,
        "model_promoted": False,
        "production_changed": False,
        "limitations": [
            "Exact-match and required-term scoring are mechanical proxies, not semantic grading.",
            "Required-term presence does not prove a correct explanation or reasoning.",
            "A low score may reflect generation quality, tokenizer limits, or benchmark design.",
            "Evaluation records must remain excluded from all training and validation datasets.",
        ],
    }
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


__all__ = ["load_challenge_set", "run_heldout_challenge"]
