"""Ordered, provenance-preserving curriculum views for approved NOVA data."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterator

CURRICULUM_STAGES = (
    ("language", "Core Hindi and English vocabulary, grammar and sentence patterns"),
    ("conversation", "Natural dialogue, turn-taking, tone and context continuity"),
    ("knowledge", "Reviewed factual and explanatory material with source context"),
    ("instructions", "Following constraints, formats and multi-part requests"),
    ("reasoning", "Worked examples, comparisons and multi-step problem solving"),
)
STAGE_ORDER = {name: index for index, (name, _) in enumerate(CURRICULUM_STAGES)}
VALID_SPLITS = {"train", "eval"}


def _read_records(path: str | Path) -> Iterator[dict]:
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"record on line {line_number} must be an object")
            yield row


def analyze_curriculum(path: str | Path) -> dict:
    """Count explicitly approved records by declared stage and split."""
    counts = {stage: Counter() for stage in STAGE_ORDER}
    unassigned = Counter()
    invalid_stage_records = 0
    for row in _read_records(path):
        if row.get("approved_for_training") is not True:
            continue
        split = row.get("split", "train")
        if split not in VALID_SPLITS:
            continue
        stage = row.get("stage") or row.get("training_stage")
        if stage is None or stage == "":
            unassigned[split] += 1
        elif stage not in STAGE_ORDER:
            invalid_stage_records += 1
        else:
            counts[stage][split] += 1
    return {
        "stage_order": [
            {
                "stage": stage,
                "description": description,
                "train_records": counts[stage]["train"],
                "eval_records": counts[stage]["eval"],
            }
            for stage, description in CURRICULUM_STAGES
        ],
        "unassigned": {
            "train_records": unassigned["train"],
            "eval_records": unassigned["eval"],
        },
        "invalid_stage_records": invalid_stage_records,
        "note": (
            "Stages are explicit editorial labels, not automatically inferred. "
            "Unassigned or invalid records are never silently placed into a stage."
        ),
    }


def ordered_curriculum_records(
    path: str | Path, *, split: str = "train"
) -> Iterator[dict]:
    """Yield approved, staged records in curriculum order, preserving source order within a stage."""
    if split not in VALID_SPLITS:
        raise ValueError("split must be train or eval")
    staged: dict[str, list[dict]] = {stage: [] for stage in STAGE_ORDER}
    for row in _read_records(path):
        if row.get("approved_for_training") is not True or row.get("split", "train") != split:
            continue
        stage = row.get("stage") or row.get("training_stage")
        if stage in STAGE_ORDER:
            staged[stage].append(row)
    for stage, _ in CURRICULUM_STAGES:
        yield from staged[stage]
