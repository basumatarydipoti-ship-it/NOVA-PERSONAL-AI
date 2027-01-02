"""Objective arithmetic probes for isolated NOVA V2 checkpoints.

The probes are fixed, bilingual, and kept outside training data. They measure
only exact numeric response accuracy on this small task set; they are not a
general reasoning or intelligence benchmark.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

TASKS: tuple[dict[str, Any], ...] = (
    {"id": "en_add_01", "language": "en", "prompt": "Calculate 48 + 37. Return only the final number.", "expected": 85},
    {"id": "hi_add_01", "language": "hi", "prompt": "48 और 37 का योग निकालो। केवल अंतिम संख्या लिखो।", "expected": 85},
    {"id": "en_sub_01", "language": "en", "prompt": "Calculate 203 - 78. Return only the final number.", "expected": 125},
    {"id": "hi_sub_01", "language": "hi", "prompt": "203 में से 78 घटाओ। केवल अंतिम संख्या लिखो।", "expected": 125},
    {"id": "en_mul_01", "language": "en", "prompt": "Calculate 17 multiplied by 24. Return only the final number.", "expected": 408},
    {"id": "hi_mul_01", "language": "hi", "prompt": "17 को 24 से गुणा करो। केवल अंतिम संख्या लिखो।", "expected": 408},
    {"id": "en_div_01", "language": "en", "prompt": "Calculate 936 divided by 18. Return only the final number.", "expected": 52},
    {"id": "hi_div_01", "language": "hi", "prompt": "936 को 18 से भाग दो। केवल अंतिम संख्या लिखो।", "expected": 52},
    {"id": "en_percent_01", "language": "en", "prompt": "What is 15 percent of 240? Return only the final number.", "expected": 36},
    {"id": "hi_percent_01", "language": "hi", "prompt": "240 का 15 प्रतिशत कितना है? केवल अंतिम संख्या लिखो।", "expected": 36},
    {"id": "en_ratio_01", "language": "en", "prompt": "Three identical panels produce 1.2 kW in the same conditions. What is the proportional output of 15 panels in kW? Return only the number.", "expected": 6},
    {"id": "hi_ratio_01", "language": "hi", "prompt": "समान परिस्थितियों में 3 समान पैनल 1.2 kW देते हैं। 15 पैनल का आनुपातिक आउटपुट kW में कितना होगा? केवल संख्या लिखो।", "expected": 6},
    {"id": "en_fraction_01", "language": "en", "prompt": "Calculate three quarters of 128. Return only the final number.", "expected": 96},
    {"id": "hi_fraction_01", "language": "hi", "prompt": "128 का तीन-चौथाई कितना है? केवल अंतिम संख्या लिखो।", "expected": 96},
    {"id": "en_equation_01", "language": "en", "prompt": "Solve 5x + 7 = 42 for x. Return only the value of x.", "expected": 7},
    {"id": "hi_equation_01", "language": "hi", "prompt": "5x + 7 = 42 में x का मान निकालो। केवल x का मान लिखो।", "expected": 7},
    {"id": "en_unit_01", "language": "en", "prompt": "Convert 3.6 kW to watts. Return only the number of watts.", "expected": 3600},
    {"id": "hi_unit_01", "language": "hi", "prompt": "3.6 kW को watts में बदलो। केवल watts की संख्या लिखो।", "expected": 3600},
    {"id": "en_average_01", "language": "en", "prompt": "Find the arithmetic mean of 12, 18, 24, and 30. Return only the number.", "expected": 21},
    {"id": "hi_average_01", "language": "hi", "prompt": "12, 18, 24 और 30 का अंकगणितीय औसत निकालो। केवल संख्या लिखो।", "expected": 21},
)


def validate_tasks(tasks: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> None:
    if not isinstance(tasks, (tuple, list)) or not tasks:
        raise ValueError("tasks must be a non-empty sequence")
    seen: set[str] = set()
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise ValueError(f"task {index} must be an object")
        task_id, language, prompt, expected = (
            task.get("id"), task.get("language"), task.get("prompt"), task.get("expected")
        )
        if not isinstance(task_id, str) or not task_id.strip() or task_id in seen:
            raise ValueError(f"task {index} has a missing or duplicate id")
        if language not in {"en", "hi"}:
            raise ValueError(f"task {task_id} has unsupported language")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"task {task_id} has an empty prompt")
        if isinstance(expected, bool) or not isinstance(expected, (int, float)) or not math.isfinite(expected):
            raise ValueError(f"task {task_id} has an invalid expected value")
        seen.add(task_id)


def evaluate_generators(baseline: Any, candidate: Any, *, tasks=TASKS,
                        max_new_tokens: int = 32) -> dict:
    """Compare two generator-compatible objects using fixed numeric probes."""
    from .objective_grading import grade_numeric

    validate_tasks(tasks)
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    results = []
    for task in tasks:
        prompt = f"<user>\\n{task['prompt']}\\n<assistant>\\n"
        row = {"id": task["id"], "language": task["language"], "prompt": task["prompt"],
               "expected": task["expected"]}
        for label, generator in (("baseline", baseline), ("candidate", candidate)):
            output = generator.generate(prompt, max_new_tokens=max_new_tokens)
            try:
                grade = grade_numeric(output, task["expected"], absolute_tolerance=1e-9, relative_tolerance=1e-9)
            except ValueError as exc:
                grade = {"passed": False, "error": str(exc), "expected": float(task["expected"])}
            row[label] = {"output": output, "grade": grade}
        results.append(row)
    summary = {}
    for label in ("baseline", "candidate"):
        for language in ("en", "hi"):
            subset = [row for row in results if row["language"] == language]
            passed = sum(bool(row[label]["grade"]["passed"]) for row in subset)
            summary[f"{label}_{language}"] = {
                "passed": passed, "total": len(subset),
                "accuracy": passed / len(subset) if subset else 0.0,
            }
        passed = sum(bool(row[label]["grade"]["passed"]) for row in results)
        summary[f"{label}_overall"] = {
            "passed": passed, "total": len(results),
            "accuracy": passed / len(results) if results else 0.0,
        }
    return {
        "suite": "nova_v2_fixed_bilingual_numeric_probes_v1",
        "task_count": len(results),
        "results": results,
        "summary": summary,
        "interpretation": "Small exact-numeric probe only; not a broad reasoning or intelligence score.",
        "training_data_used": False,
        "production_changed": False,
        "promotion_attempted": False,
    }


def evaluate_checkpoints(baseline_path: str | Path, candidate_path: str | Path,
                         output_path: str | Path, *, max_new_tokens: int = 32) -> dict:
    from .generation_v2 import V2CheckpointGenerator

    baseline = V2CheckpointGenerator(baseline_path)
    candidate = V2CheckpointGenerator(candidate_path)
    report = evaluate_generators(baseline, candidate, max_new_tokens=max_new_tokens)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    return report


__all__ = ["TASKS", "validate_tasks", "evaluate_generators", "evaluate_checkpoints"]
