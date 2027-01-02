"""Create a transparent practice-remediation plan from challenge outcomes.

This module diagnoses observable failure patterns only. It does not infer why a
model failed, invent correct answers, train weights, or alter evaluation data.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def build_remediation_plan(results: list[dict[str, Any]], *, max_items: int = 50) -> dict:
    if not isinstance(results, list):
        raise ValueError("results must be a list")
    if not isinstance(max_items, int) or isinstance(max_items, bool) or not 1 <= max_items <= 500:
        raise ValueError("max_items must be between 1 and 500")

    failed_by_domain: dict[str, list[dict]] = defaultdict(list)
    ungraded_by_domain: dict[str, list[dict]] = defaultdict(list)
    mode_failures: Counter[str] = Counter()
    actions = []
    for item in results:
        if not isinstance(item, dict):
            raise ValueError("each result must be an object")
        domain = item.get("domain", "unspecified")
        language = item.get("language", "unspecified")
        mode = item.get("grading_mode", "unspecified")
        if not all(isinstance(v, str) and v for v in (domain, language, mode)):
            raise ValueError("domain, language and grading_mode must be non-empty strings")
        if item.get("passed") is False:
            failed_by_domain[domain].append(item)
            mode_failures[mode] += 1
            actions.append({
                "task_id": item.get("task_id"),
                "domain": domain,
                "language": language,
                "grading_mode": mode,
                "priority": "high",
                "observed_issue": "mechanical_check_failed",
                "recommended_next_step": _next_step(mode),
                "owner_review_required": True,
            })
        elif item.get("passed") is None:
            ungraded_by_domain[domain].append(item)
            actions.append({
                "task_id": item.get("task_id"),
                "domain": domain,
                "language": language,
                "grading_mode": mode,
                "priority": "review",
                "observed_issue": "not_mechanically_scored",
                "recommended_next_step": (
                    "Review the answer with a trusted rubric and reference evidence; "
                    "ungraded tasks are not failures, and an absent score must not be treated as one."
                ),
                "owner_review_required": True,
            })

    domain_summary = {}
    for domain in sorted(set(failed_by_domain) | set(ungraded_by_domain)):
        domain_summary[domain] = {
            "mechanical_failures": len(failed_by_domain[domain]),
            "ungraded_tasks": len(ungraded_by_domain[domain]),
            "failed_grading_modes": dict(sorted(Counter(
                item.get("grading_mode", "unspecified") for item in failed_by_domain[domain]
            ).items())),
        }

    actions.sort(key=lambda row: (0 if row["priority"] == "high" else 1,
                                  row["domain"], str(row["task_id"])))
    return {
        "task_count": len(results),
        "mechanical_failures": sum(len(items) for items in failed_by_domain.values()),
        "ungraded_tasks": sum(len(items) for items in ungraded_by_domain.values()),
        "failure_counts_by_grading_mode": dict(sorted(mode_failures.items())),
        "domain_summary": domain_summary,
        "recommended_actions": actions[:max_items],
        "truncated": len(actions) > max_items,
        "training_started": False,
        "evaluation_data_modified": False,
        "checkpoint_changed": False,
        "production_changed": False,
        "limitations": [
            "A failed check identifies an observed mismatch, not its root cause.",
            "A task may be ambiguous or have a faulty answer key; owner review is required.",
            "Ungraded semantic tasks are review items, not failures.",
            "Recommendations are practice guidance only and do not generate training labels.",
        ],
    }


def _next_step(mode: str) -> str:
    steps = {
        "numeric_tolerance": "Practise the underlying calculation with worked steps, then retry with a new value.",
        "multiple_choice": "Explain each option and practise identifying the decisive condition before choosing.",
        "io_cases": "Trace the program line by line on small inputs and predict each output.",
        "python_execution": "Review the failing input/output case, reproduce it locally in the isolated sandbox, and fix the smallest cause.",
        "required_terms": "Write a complete explanation that connects each required concept rather than listing terms.",
        "exact_match": "Check whether the strict expected wording is appropriate; if valid, practise concise precise responses.",
        "semantic_rubric": "Review the rubric and source evidence with a trusted human reviewer before assigning a score.",
    }
    return steps.get(mode, "Inspect the prompt, expected answer and evidence with the owner before choosing a practice task.")


__all__ = ["build_remediation_plan"]
