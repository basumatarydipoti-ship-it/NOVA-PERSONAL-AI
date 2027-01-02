"""Evaluate a V2 checkpoint on held-out deterministic virtual-world tasks."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .virtual_world import build_world, normalize_answer


def evaluate_checkpoint(checkpoint: str | Path, *, seed: int = 20270103,
                        tasks_per_cell: int = 20, level: int = 2,
                        max_new_tokens: int = 64) -> dict:
    from .generation_v2 import V2CheckpointGenerator

    generator = V2CheckpointGenerator(str(checkpoint))
    tasks = build_world(seed=seed, tasks_per_cell=tasks_per_cell, level=level)
    results = []
    for task in tasks:
        prompt = (
            "Solve the following task. Return the final answer first, then a short explanation.\n"
            + task.prompt + "\nAnswer:"
        )
        raw = generator.generate(prompt, max_new_tokens=max_new_tokens)
        text = raw if isinstance(raw, str) else str(raw)
        # Conservative exact scoring: only a complete normalized final answer passes.
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
        expected = normalize_answer(task.expected_answer)
        predicted = normalize_answer(first_line)
        passed = predicted == expected
        results.append({
            "task_id": task.task_id, "domain": task.domain,
            "language": task.language, "expected": task.expected_answer,
            "prediction": text[:1000], "passed": passed,
        })
    totals = Counter(row["domain"] for row in results)
    correct = Counter(row["domain"] for row in results if row["passed"])
    by_language = Counter(row["language"] for row in results)
    language_correct = Counter(row["language"] for row in results if row["passed"])
    return {
        "checkpoint": Path(checkpoint).name, "seed": seed,
        "task_count": len(results), "correct": sum(row["passed"] for row in results),
        "accuracy": sum(row["passed"] for row in results) / len(results) if results else 0.0,
        "domain_accuracy": {
            domain: {"correct": correct[domain], "total": totals[domain],
                     "accuracy": correct[domain] / totals[domain]}
            for domain in sorted(totals)
        },
        "language_accuracy": {
            language: {"correct": language_correct[language], "total": by_language[language],
                       "accuracy": language_correct[language] / by_language[language]}
            for language in sorted(by_language)
        },
        "scoring_note": "Strict first-line exact-match; this undercounts valid explanatory answers and is not a broad intelligence measure.",
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20270103)
    parser.add_argument("--tasks-per-cell", type=int, default=20)
    parser.add_argument("--level", type=int, default=2)
    args = parser.parse_args()
    report = evaluate_checkpoint(
        args.checkpoint, seed=args.seed,
        tasks_per_cell=args.tasks_per_cell, level=args.level,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
