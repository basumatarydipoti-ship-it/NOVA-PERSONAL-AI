"""Deterministic, stage-balanced rehearsal sampling for continual learning.

Only approved training records are eligible. Evaluation records are never accepted
by this helper, and selected records retain their original provenance fields.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any


def build_rehearsal_batch(
    records: Iterable[Mapping[str, Any]],
    *,
    current_stage: str,
    stage_order: tuple[str, ...],
    replay_ratio: float = 0.25,
    seed: int = 17,
) -> dict[str, Any]:
    """Return current-stage records plus a balanced sample from earlier stages.

    replay_ratio is the maximum replay-record budget relative to the number of
    current-stage records. Earlier stages are sampled round-robin so a large
    stage cannot crowd out smaller earlier stages. Sampling is deterministic.
    """
    if not isinstance(current_stage, str) or current_stage not in stage_order:
        raise ValueError("current_stage must appear in stage_order")
    if not stage_order or len(set(stage_order)) != len(stage_order):
        raise ValueError("stage_order must contain unique stage names")
    if isinstance(replay_ratio, bool) or not isinstance(replay_ratio, (int, float)):
        raise ValueError("replay_ratio must be a finite non-negative number")
    if not math.isfinite(replay_ratio) or replay_ratio < 0 or replay_ratio > 5:
        raise ValueError("replay_ratio must be between 0 and 5")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    materialised = list(records)
    current = []
    future_records_excluded = 0
    earlier: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    stage_index = stage_order.index(current_stage)
    allowed_earlier = set(stage_order[:stage_index])

    for index, row in enumerate(materialised):
        if not isinstance(row, Mapping):
            raise ValueError(f"record {index} must be a mapping")
        if row.get("approved_for_training") is not True or row.get("split") != "train":
            raise ValueError("rehearsal accepts only approved training-split records")
        stage = row.get("stage")
        if stage not in stage_order:
            raise ValueError(f"record {index} has an unknown curriculum stage")
        if stage == current_stage:
            current.append(row)
        elif stage in allowed_earlier:
            earlier[stage].append(row)
        else:
            # Future-stage records belong to later curriculum rounds and must
            # not leak into the current stage's training file.
            future_records_excluded += 1

    if not current:
        raise ValueError("current stage has no approved training records")

    budget = min(
        sum(len(items) for items in earlier.values()),
        int(math.ceil(len(current) * float(replay_ratio))),
    )
    rng = random.Random(seed)
    pools: dict[str, list[Mapping[str, Any]]] = {}
    for stage in stage_order[:stage_index]:
        pool = list(earlier.get(stage, ()))
        rng.shuffle(pool)
        pools[stage] = pool

    selected: list[Mapping[str, Any]] = []
    counts = {stage: 0 for stage in stage_order[:stage_index]}
    while len(selected) < budget:
        progressed = False
        for stage in stage_order[:stage_index]:
            if pools[stage] and len(selected) < budget:
                selected.append(pools[stage].pop())
                counts[stage] += 1
                progressed = True
        if not progressed:
            break

    return {
        "records": current + selected,
        "current_records": len(current),
        "replay_records": len(selected),
        "replay_by_stage": {stage: count for stage, count in counts.items() if count},
        "replay_ratio": replay_ratio,
        "future_records_excluded": future_records_excluded,
        "seed": seed,
    }


__all__ = ["build_rehearsal_batch"]
