"""Transparent, reference-based benchmark runner for NOVA checkpoints.

Scores are simple lexical proxies and must not be interpreted as semantic
understanding or a complete measure of assistant quality.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .inference import InferenceEngine


def _normalise(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold(), flags=re.UNICODE))


def load_benchmark(path: str | Path) -> list[dict[str, Any]]:
    """Load explicitly approved, held-out benchmark cases."""
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid benchmark JSON on line {line_no}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"benchmark line {line_no} must be an object")
            if row.get("approved_for_evaluation") is not True or row.get("split") != "eval":
                raise ValueError(f"benchmark line {line_no} is not approved held-out evaluation data")
            prompt, expected = row.get("prompt"), row.get("expected_answer")
            category, language = row.get("category"), row.get("language")
            terms = row.get("required_terms", [])
            if not all(isinstance(value, str) and value.strip() for value in (prompt, expected, category, language)):
                raise ValueError(f"benchmark line {line_no} has missing or invalid text fields")
            if not isinstance(terms, list) or any(not isinstance(term, str) or not term.strip() for term in terms):
                raise ValueError(f"benchmark line {line_no} required_terms must be a list of non-empty strings")
            fingerprint = _normalise(prompt)
            if fingerprint in seen:
                raise ValueError(f"duplicate benchmark prompt on line {line_no}")
            seen.add(fingerprint)
            cases.append({
                "prompt": prompt,
                "expected_answer": expected,
                "category": category,
                "language": language,
                "required_terms": terms,
            })
    if not cases:
        raise ValueError("benchmark contains no approved evaluation cases")
    return cases


def run_benchmark(
    checkpoint_path: str | Path,
    benchmark_path: str | Path,
    *,
    device: str = "cpu",
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    """Generate responses and report exact-match and required-term proxies."""
    cases = load_benchmark(benchmark_path)
    engine = InferenceEngine(checkpoint_path, device=device)
    rows: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)\n    languages: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        result = engine.generate(
            case["prompt"],
            max_new_tokens=max_new_tokens,
            temperature=0.05,
            top_k=1,
            top_p=1.0,
            repetition_penalty=1.0,
        )
        answer = result["text"].strip()
        expected = _normalise(case["expected_answer"])
        actual = _normalise(answer)
        terms = [_normalise(term) for term in case["required_terms"]]
        hits = sum(1 for term in terms if term and term in actual)
        term_recall = hits / len(terms) if terms else None
        row = {
            "category": case["category"],
            "language": case["language"],
            "prompt": case["prompt"],
            "expected_answer": case["expected_answer"],
            "generated_answer": answer,
            "exact_match": actual == expected,
            "required_term_hits": hits,
            "required_term_count": len(terms),
            "required_term_recall": term_recall,
            "non_empty": bool(answer),
            "generated_tokens": result["generated_tokens"],
        }
        rows.append(row)
        groups[case["category"]].append(row)\n        languages[case["language"]].append(row)

    def summarise(items: list[dict[str, Any]]) -> dict[str, Any]:
        term_rows = [item for item in items if item["required_term_recall"] is not None]
        return {
            "cases": len(items),
            "exact_match_rate": sum(item["exact_match"] for item in items) / len(items),
            "non_empty_rate": sum(item["non_empty"] for item in items) / len(items),
            "required_term_recall": (
                sum(item["required_term_recall"] for item in term_rows) / len(term_rows)
                if term_rows else None
            ),
        }

    return {
        "model": engine.model_info,
        "summary": summarise(rows),
        "by_category": {category: summarise(items) for category, items in sorted(groups.items())},\n        "by_language": {language: summarise(items) for language, items in sorted(languages.items())},
        "results": rows,
        "interpretation": (
            "Lexical proxy metrics only. They do not establish semantic correctness, "
            "reasoning ability, factuality, safety or overall assistant quality. "
            "Human review is required."
        ),
    }


__all__ = ["load_benchmark", "run_benchmark"]
