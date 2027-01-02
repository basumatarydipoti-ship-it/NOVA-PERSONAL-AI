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
from .challenge_analytics import build_challenge_analytics
from .remediation_planner import build_remediation_plan
from .objective_grading import grade_objective_row
from .sandbox_execution import run_python_io_cases


class Generator(Protocol):
    def generate(self, prompt: str, **kwargs: Any) -> dict: ...


class SemanticEvaluator(Protocol):
    def __call__(self, *, row: dict, generated_answer: str) -> dict: ...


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
        if mode not in {"exact_match", "required_terms", "semantic_rubric", "numeric_tolerance", "multiple_choice", "io_cases", "python_execution"}:
            raise ValueError(f"line {line_no}: unsupported grading_mode")
        terms = row.get("required_terms", [])
        if mode == "required_terms" and (
            not isinstance(terms, list) or not terms or
            any(not isinstance(term, str) or not term.strip() for term in terms)
        ):
            raise ValueError(f"line {line_no}: required_terms mode needs non-empty string terms")
        if mode == "exact_match" and terms:
            raise ValueError(f"line {line_no}: exact_match must not include required_terms")
        if mode == "semantic_rubric":
            if not isinstance(row.get("rubric"), str) or not row["rubric"].strip():
                raise ValueError(f"line {line_no}: semantic_rubric needs a non-empty rubric")
            if not isinstance(row.get("reference_context"), str) or not row["reference_context"].strip():
                raise ValueError(f"line {line_no}: semantic_rubric needs reference_context")
        if mode == "numeric_tolerance":
            value = row.get("expected_numeric")
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"line {line_no}: numeric_tolerance needs expected_numeric")
        if mode == "multiple_choice":
            options = row.get("options")
            expected_option = row.get("expected_option")
            if not isinstance(options, list) or len(options) < 2 or not isinstance(expected_option, str):
                raise ValueError(f"line {line_no}: multiple_choice needs options and expected_option")
        if mode == "io_cases":
            cases = row.get("test_cases")
            if not isinstance(cases, list) or not cases or any(
                not isinstance(case, dict) or not isinstance(case.get("expected_output"), str)
                for case in cases
            ):
                raise ValueError(f"line {line_no}: io_cases needs test_cases with expected_output strings")
        if mode == "python_execution":
            cases = row.get("test_cases")
            digest = row.get("sandbox_image_digest")
            # Validate the pinned execution image first so missing security
            # configuration is reported before any test-case schema issue.
            if not isinstance(digest, str) or not re.fullmatch(r"[^@\\s]+@sha256:[0-9a-f]{64}", digest):
                raise ValueError(f"line {line_no}: python_execution needs an immutable sandbox_image_digest")
            if not isinstance(cases, list) or not cases or any(
                not isinstance(case, dict)
                or not isinstance(case.get("input"), str)
                or not isinstance(case.get("expected_output"), str)
                for case in cases
            ):
                raise ValueError(f"line {line_no}: python_execution needs valid input/output test_cases")
        rows.append(row)
    if not rows:
        raise ValueError("challenge set is empty")
    return rows, digest


def run_heldout_challenge(*, engine: Generator, dataset_path: str | Path,
                          report_path: str | Path, max_new_tokens: int = 96,
                          comparison_dataset_paths: list[str | Path] | None = None,
                          semantic_evaluator: SemanticEvaluator | None = None) -> dict:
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
        semantic_review = None
        if row["grading_mode"] == "exact_match":
            score = 1.0 if predicted == expected else 0.0
            passed = score == 1.0
            metric = {"exact_match": passed}
        elif row["grading_mode"] == "required_terms":
            terms = [_normalise(term) for term in row["required_terms"]]
            matches = [term for term in terms if term and term in predicted]
            score = len(matches) / len(terms)
            passed = score == 1.0
            metric = {"required_terms": terms, "matched_terms": matches,
                      "term_recall": round(score, 4)}
        elif row["grading_mode"] in {"numeric_tolerance", "multiple_choice", "io_cases"}:
            objective = grade_objective_row(row, answer)
            passed = objective["passed"]
            score = objective.get("case_accuracy", 1.0 if passed else 0.0)
            metric = objective
        elif row["grading_mode"] == "python_execution":
            objective = run_python_io_cases(
                answer, row["test_cases"],
                image_digest=row["sandbox_image_digest"],
            )
            passed = objective["passed"]
            score = objective["case_accuracy"]
            metric = objective
        elif semantic_evaluator is None:
            score = None
            passed = None
            metric = {"semantic_review": "not_run_no_evaluator"}
        else:
            review = semantic_evaluator(row=row, generated_answer=answer)
            if not isinstance(review, dict):
                raise ValueError("semantic evaluator must return an object")
            review_score = review.get("score")
            if (not isinstance(review_score, int) or isinstance(review_score, bool)
                    or not 0 <= review_score <= 100):
                raise ValueError("semantic evaluator score must be an integer from 0 to 100")
            correctness = review.get("correctness")
            if correctness not in {"correct", "partly_correct", "incorrect", "insufficient_evidence"}:
                raise ValueError("semantic evaluator correctness label is invalid")
            if not isinstance(review.get("feedback"), str):
                raise ValueError("semantic evaluator feedback must be text")
            for field in ("key_missing", "unsupported_claims", "evidence"):
                if not isinstance(review.get(field), list) or any(
                    not isinstance(item, str) for item in review[field]
                ):
                    raise ValueError(f"semantic evaluator {field} must be an array of strings")
            semantic_review = {
                "score": review_score, "correctness": correctness,
                "feedback": review["feedback"][:3000],
                "key_missing": review["key_missing"][:20],
                "unsupported_claims": review["unsupported_claims"][:20],
                "evidence": review["evidence"][:20],
                "review_status": "pending_owner_review",
                "approved_for_training": False,
            }
            score = review_score / 100
            passed = None
            metric = {"semantic_review": "completed_pending_owner_review"}
        results.append({
            "task_id": row["task_id"],
            "domain": str(row.get("domain", "unspecified")),
            "language": str(row.get("language", "unspecified")),
            "grading_mode": row["grading_mode"],
            "generated_answer": answer[:4000],
            "score": round(score, 4) if score is not None else None,
            "passed": passed,
            "metrics": metric,
            "semantic_review": semantic_review,
        })
    mechanical_results = [item for item in results if item["passed"] is not None]
    semantic_results = [item for item in results if item["semantic_review"] is not None]
    scored_results = [item for item in results if item["score"] is not None]
    passed_count = sum(item["passed"] is True for item in mechanical_results)
    report = {
        "dataset_sha256": dataset_sha256,
        "isolation_audit": isolation_audit,
        "isolation_audit_performed": isolation_audit is not None,
        "task_count": len(results),
        "mechanically_scored_tasks": len(mechanical_results),
        "semantic_reviewed_tasks": len(semantic_results),
        "ungraded_tasks": len(results) - len(scored_results),
        "passed_tasks": passed_count,
        "failed_tasks": sum(item["passed"] is False for item in mechanical_results),
        "pass_rate": round(passed_count / len(mechanical_results), 4) if mechanical_results else None,
        "mechanical_mean_score": round(
            sum(item["score"] for item in mechanical_results if item["score"] is not None) /
            len([item for item in mechanical_results if item["score"] is not None]), 4
        ) if any(item["score"] is not None for item in mechanical_results) else None,
        "semantic_mean_score_0_to_100_pending_review": round(
            sum(item["semantic_review"]["score"] for item in semantic_results) /
            len(semantic_results), 2
        ) if semantic_results else None,
        "analytics": build_challenge_analytics(results),
        "remediation_plan": build_remediation_plan(results),
        "results": results,
        "model": getattr(engine, "model_info", {"model": "test-or-custom-generator"}),
        "semantic_correctness_verified": False,
        "semantic_reviews_pending_owner": len(semantic_results),
        "semantic_evaluator_invoked": semantic_evaluator is not None,
        "training_started": False,
        "checkpoint_changed": False,
        "model_promoted": False,
        "production_changed": False,
        "limitations": [
            "Exact-match and required-term scoring are mechanical proxies, not semantic grading.",
            "Optional semantic reviews are model-generated judgements, not ground truth, and remain pending owner review.",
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
