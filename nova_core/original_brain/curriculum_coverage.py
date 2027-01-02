"""Fail-closed coverage audit for NOVA's explicitly labelled curriculum data."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .curriculum import CURRICULUM_STAGES

# The supervised trainer currently implements only these exact stage identifiers.
SUPERVISED_STAGE_MAPPING = {"conversation": "conversation", "instructions": "instructions"}


def audit_curriculum_coverage(path: str | Path, *, minimum_train: int = 1,
                              minimum_validation: int = 1,
                              minimum_eval: int = 1) -> dict:
    """Count approved examples by exact stage and split; never infer missing labels."""
    for name, value in (("minimum_train", minimum_train),
                        ("minimum_validation", minimum_validation),
                        ("minimum_eval", minimum_eval)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    counts = {stage: Counter() for stage, _ in CURRICULUM_STAGES}
    unassigned = Counter()
    invalid = 0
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
            if row.get("approved_for_training") is not True:
                continue
            split = row.get("split", "train")
            if split not in {"train", "validation", "eval"}:
                continue
            stage = row.get("stage") or row.get("training_stage")
            if not stage:
                unassigned[split] += 1
            elif stage not in counts:
                invalid += 1
            else:
                counts[stage][split] += 1

    stages = []
    for stage, description in CURRICULUM_STAGES:
        values = counts[stage]
        trainer_stage = SUPERVISED_STAGE_MAPPING.get(stage)
        supported = trainer_stage is not None
        enough = (values["train"] >= minimum_train
                  and values["validation"] >= minimum_validation
                  and values["eval"] >= minimum_eval)
        stages.append({
            "stage": stage,
            "description": description,
            "train_records": values["train"],
            "validation_records": values["validation"],
            "eval_records": values["eval"],
            "trainer_supported": supported,
            "trainer_stage": trainer_stage,
            "coverage_ready": enough,
            "trainable_now": supported and enough,
            "missing_splits": [
                split for split, minimum in (
                    ("train", minimum_train),
                    ("validation", minimum_validation),
                    ("eval", minimum_eval),
                ) if values[split] < minimum
            ],
        })
    return {
        "stages": stages,
        "unassigned_approved_records": dict(unassigned),
        "invalid_stage_records": invalid,
        "minimums": {
            "train": minimum_train,
            "validation": minimum_validation,
            "eval": minimum_eval,
        },
        "note": (
            "Coverage is based only on explicit approved labels. A stage is not "
            "trainable unless all three splits meet minimums and its trainer is implemented."
        ),
    }


__all__ = ["SUPERVISED_STAGE_MAPPING", "audit_curriculum_coverage"]
