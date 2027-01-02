"""Build a reproducible, independently keyed virtual-world instruction corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .virtual_world import build_world


REPO = "https://github.com/basumatarydipoti-ship-it/NOVA-PERSONAL-AI"
SOURCE = REPO + "/blob/nova-original-brain/nova_core/original_brain/virtual_world.py"
LICENSE = REPO + "/blob/nova-original-brain/nova_core/original_brain/VIRTUAL_WORLD_V1.md"


def build_training_corpus(path: str | Path, *, seed: int = 20270102,
                          tasks_per_cell: int = 100, level: int = 2) -> dict:
    tasks = build_world(seed=seed, tasks_per_cell=tasks_per_cell, level=level)
    rows = []
    for position, task in enumerate(tasks):
        # build_world orders each domain/language cell contiguously.
        # Split by the original task index, never by a random task-ID suffix.
        task_index = position % tasks_per_cell
        split = "train" if task_index % 10 < 8 else (
            "validation" if task_index % 10 == 8 else "eval"
        )
        response = task.expected_answer + "\n" + task.explanation
        rows.append({
            "id": task.task_id,
            "source_lesson_id": task.task_id,
            "domain": task.domain,
            "language": task.language,
            "training_stage": "instruction",
            "task_type": "verified_virtual_world_exercise",
            "prompt": task.prompt,
            "response": response,
            "text": task.prompt + "\n" + response,
            "source_title": "NOVA Virtual Practice World V1 deterministic task " + task.task_id,
            "source_url": SOURCE + "#" + task.task_id,
            "license": "NOVA-PRIVATE-OWNER-APPROVED",
            "license_url": LICENSE,
            "split": split,
            "approved_for_training": True,
            "approved_for_evaluation": False,
            "owner_review_required": False,
            "approval_basis": "Owner authorized building and teaching NOVA with independently computed virtual-world tasks on 2027-01-02.",
            "answer_key_method": "deterministic generator; no model-generated answer used",
        })
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = Counter(row["split"] for row in rows)
    domains = Counter(row["domain"] for row in rows)
    languages = Counter(row["language"] for row in rows)
    return {
        "records": len(rows), "splits": dict(counts), "domains": dict(domains),
        "languages": dict(languages),
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "path": str(target), "external_teacher_calls": 0,
        "model_generated_training_answers": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--tasks-per-cell", type=int, default=100)
    parser.add_argument("--level", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(build_training_corpus(
        args.output, seed=args.seed, tasks_per_cell=args.tasks_per_cell,
        level=args.level,
    ), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
