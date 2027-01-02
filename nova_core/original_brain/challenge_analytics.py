"""Transparent per-domain and per-language challenge diagnostics.

Mechanical scores and optional teacher-review scores are kept separate.
These summaries are diagnostics, not proof of competence.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any


def build_challenge_analytics(results: list[dict[str, Any]]) -> dict:
    if not isinstance(results, list):
        raise ValueError("results must be a list")
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    modes: dict[str, list[dict]] = defaultdict(list)
    for item in results:
        if not isinstance(item, dict):
            raise ValueError("each result must be an object")
        domain = item.get("domain", "unspecified")
        language = item.get("language", "unspecified")
        mode = item.get("grading_mode", "unspecified")
        if not all(isinstance(value, str) and value for value in (domain, language, mode)):
            raise ValueError("domain, language and grading_mode must be non-empty strings")
        groups[(domain, language)].append(item)
        modes[mode].append(item)

    def summarize(items: list[dict]) -> dict:
        mechanical = [item for item in items if item.get("passed") is not None]
        semantic = [item["semantic_review"]["score"] for item in items
                    if isinstance(item.get("semantic_review"), dict)
                    and isinstance(item["semantic_review"].get("score"), int)
                    and not isinstance(item["semantic_review"].get("score"), bool)]
        scores = [item["score"] for item in mechanical
                  if isinstance(item.get("score"), (int, float))
                  and not isinstance(item.get("score"), bool)]
        passed = sum(item.get("passed") is True for item in mechanical)
        return {
            "task_count": len(items),
            "mechanically_scored": len(mechanical),
            "mechanical_passed": passed,
            "mechanical_failed": sum(item.get("passed") is False for item in mechanical),
            "mechanical_pass_rate": round(passed / len(mechanical), 4) if mechanical else None,
            "mechanical_mean_score": round(sum(scores) / len(scores), 4) if scores else None,
            "semantic_reviews_pending_owner": len(semantic),
            "semantic_mean_score_0_to_100_pending_review": round(sum(semantic) / len(semantic), 2) if semantic else None,
        }

    by_domain_language = {
        domain + "/" + language: summarize(items)
        for (domain, language), items in sorted(groups.items())
    }
    by_grading_mode = {mode: summarize(items) for mode, items in sorted(modes.items())}
    return {
        "overall": summarize(results),
        "by_domain_language": by_domain_language,
        "by_grading_mode": by_grading_mode,
        "interpretation_limits": [
            "Mechanical pass rates apply only to mechanically scored tasks in each group.",
            "Semantic teacher scores are separate, provisional and pending owner review.",
            "Small or uneven groups are not reliable estimates of general capability.",
            "Coverage and scores do not prove reasoning, factuality or real-world competence.",
        ],
    }


__all__ = ["build_challenge_analytics"]
