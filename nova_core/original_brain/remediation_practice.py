"""Generate fresh, isolated arithmetic practice variants from reviewed templates.

This creates practice-only material. It never reads held-out evaluation files,
writes training data, or changes checkpoints.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any


_OPERATIONS = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / b,
}


def build_numeric_practice_variants(
    templates: list[dict[str, Any]], *, variants_per_template: int = 3,
    seed: int = 17, max_operand: int = 30,
) -> dict:
    """Create deterministic new arithmetic tasks from explicitly approved templates."""
    if not isinstance(templates, list) or not templates:
        raise ValueError("templates must be a non-empty list")
    if not isinstance(variants_per_template, int) or isinstance(variants_per_template, bool) or not 1 <= variants_per_template <= 20:
        raise ValueError("variants_per_template must be between 1 and 20")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not isinstance(max_operand, int) or isinstance(max_operand, bool) or not 2 <= max_operand <= 10000:
        raise ValueError("max_operand must be between 2 and 10000")

    rng = random.Random(seed)
    seen_ids: set[str] = set()
    output = []
    template_ids = set()
    for index, template in enumerate(templates):
        if not isinstance(template, dict) or template.get("practice_template_approved") is not True:
            raise ValueError(f"template {index}: explicit practice approval required")
        template_id = template.get("template_id")
        prompt_template = template.get("prompt_template")
        operation = template.get("operation")
        language = template.get("language")
        domain = template.get("domain", "mathematics")
        if not isinstance(template_id, str) or not template_id.strip() or template_id in template_ids:
            raise ValueError(f"template {index}: unique template_id required")
        template_ids.add(template_id)
        if not isinstance(prompt_template, str) or not prompt_template.strip():
            raise ValueError(f"template {index}: prompt_template required")
        if operation not in _OPERATIONS:
            raise ValueError(f"template {index}: unsupported operation")
        if language not in {"en", "hi"}:
            raise ValueError(f"template {index}: language must be en or hi")
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError(f"template {index}: domain must be non-empty text")

        made = 0
        attempts = 0
        while made < variants_per_template and attempts < variants_per_template * 100:
            attempts += 1
            a = rng.randint(2, max_operand)
            b = rng.randint(2, max_operand)
            if operation == "divide":
                # Integer division only; avoid ambiguous decimal rounding.
                b = rng.randint(2, max_operand)
                a = b * rng.randint(2, max(2, max_operand // b))
                if a > max_operand * max_operand:
                    continue
            value = _OPERATIONS[operation](a, b)
            prompt = prompt_template.format(a=a, b=b)
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("rendered prompt must be non-empty text")
            identity = f"{template_id}|{operation}|{a}|{b}|{prompt}"
            task_id = "practice-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
            if task_id in seen_ids:
                continue
            seen_ids.add(task_id)
            output.append({
                "task_id": task_id,
                "template_id": template_id,
                "domain": domain,
                "language": language,
                "split": "practice",
                "grading_mode": "numeric_tolerance",
                "prompt": prompt,
                "expected_answer": str(value),
                "expected_numeric": value,
                "absolute_tolerance": 1e-9,
                "relative_tolerance": 1e-9,
                "practice_only": True,
                "approved_for_evaluation": False,
                "approved_for_training": False,
                "operands": {"a": a, "b": b},
                "operation": operation,
            })
            made += 1
        if made != variants_per_template:
            raise ValueError(f"could not create enough distinct variants for template {template_id}")

    return {
        "task_count": len(output),
        "templates_used": len(templates),
        "variants_per_template": variants_per_template,
        "seed": seed,
        "split": "practice",
        "approved_for_evaluation": False,
        "approved_for_training": False,
        "training_started": False,
        "evaluation_data_modified": False,
        "checkpoint_changed": False,
        "production_changed": False,
        "tasks": output,
        "limitations": [
            "Only arithmetic numeric-tolerance practice is generated.",
            "Template approval is an owner-supplied flag; the generator does not verify source quality.",
            "Fresh operands reduce prompt reuse but do not prove transfer or mastery.",
            "Generated tasks are practice only and must not be added to held-out evaluation or training automatically.",
        ],
    }


def write_numeric_practice_variants(
    templates_path: str | Path, output_path: str | Path, *,
    variants_per_template: int = 3, seed: int = 17, max_operand: int = 30,
) -> dict:
    rows = []
    with Path(templates_path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_no}: invalid JSON") from exc
    report = build_numeric_practice_variants(
        rows, variants_per_template=variants_per_template,
        seed=seed, max_operand=max_operand,
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in report["tasks"]),
        encoding="utf-8",
    )
    report["output_path"] = str(destination)
    return report


__all__ = ["build_numeric_practice_variants", "write_numeric_practice_variants"]
