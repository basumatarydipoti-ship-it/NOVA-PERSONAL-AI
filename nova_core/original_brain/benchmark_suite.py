"""Run the complete five-domain held-out comparison for two NOVA V2 checkpoints.

Each benchmark must be a separate, owner-curated JSONL file with approved eval
records. This module measures response loss only; it does not claim semantic
competence or promote/deploy a checkpoint.
"""
from __future__ import annotations

import json
from pathlib import Path

from .candidate_pipeline import evaluate_v2_checkpoint
from .candidate_validation import DEFAULT_BENCHMARKS, validate_candidate_across_benchmarks
from .experiment_tracker import ExperimentTracker


def evaluate_benchmark_suite(
    *, baseline_checkpoint: str | Path, candidate_checkpoint: str | Path,
    benchmark_datasets: dict[str, str | Path], benchmark_stages: dict[str, str],
    tracker_db: str | Path, report_path: str | Path,
    batch_size: int = 4, device: str = "cpu", max_regression: float = 0.0,
) -> dict:
    """Evaluate baseline and candidate on all five distinct held-out domains."""
    if set(benchmark_datasets) != set(DEFAULT_BENCHMARKS):
        missing = sorted(set(DEFAULT_BENCHMARKS) - set(benchmark_datasets))
        extra = sorted(set(benchmark_datasets) - set(DEFAULT_BENCHMARKS))
        raise ValueError(f"benchmark dataset keys must be exactly the five required domains; missing={missing}, extra={extra}")
    if set(benchmark_stages) != set(DEFAULT_BENCHMARKS):
        raise ValueError("benchmark stages must be supplied for all five required domains")
    if len({str(Path(p).resolve()) for p in benchmark_datasets.values()}) != len(DEFAULT_BENCHMARKS):
        raise ValueError("each benchmark must use a separate dataset file")
    for name, stage in benchmark_stages.items():
        if stage not in {"conversation", "instruction"}:
            raise ValueError(f"{name}: stage must be conversation or instruction")
    for name, path in benchmark_datasets.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"{name} benchmark dataset not found: {path}")

    tracker = ExperimentTracker(tracker_db)
    pairs: dict[str, tuple[str, str]] = {}
    metrics: dict[str, dict] = {}
    for name in DEFAULT_BENCHMARKS:
        dataset = benchmark_datasets[name]
        stage = benchmark_stages[name]
        baseline_metrics = evaluate_v2_checkpoint(
            dataset=dataset, checkpoint=baseline_checkpoint, stage=stage,
            batch_size=batch_size, device=device,
        )
        candidate_metrics = evaluate_v2_checkpoint(
            dataset=dataset, checkpoint=candidate_checkpoint, stage=stage,
            batch_size=batch_size, device=device,
        )
        baseline = tracker.record_evaluation(
            label=f"baseline:{name}:{Path(baseline_checkpoint).name}",
            checkpoint_path=baseline_checkpoint, dataset_path=dataset, metrics=baseline_metrics,
        )
        candidate = tracker.record_evaluation(
            label=f"candidate:{name}:{Path(candidate_checkpoint).name}",
            checkpoint_path=candidate_checkpoint, dataset_path=dataset, metrics=candidate_metrics,
        )
        pairs[name] = (baseline["evaluation_id"], candidate["evaluation_id"])
        metrics[name] = {"baseline": baseline_metrics, "candidate": candidate_metrics}

    validation = validate_candidate_across_benchmarks(
        tracker, pairs, required_benchmarks=DEFAULT_BENCHMARKS,
        max_regression=max_regression,
    )
    report = {
        "benchmarks": metrics,
        "validation": validation.to_dict(),
        "eligible_for_human_review": validation.eligible_for_human_review,
        "promotion": "not_attempted",
        "production_changed": False,
        "interpretation": (
            "All five response-loss comparisons passed the configured non-regression gate."
            if validation.passed else
            "Candidate is blocked from human release review because one or more benchmarks are missing or regressed."
        ),
        "limitations": [
            "Loss/perplexity measure next-token prediction, not factual correctness or task success.",
            "Benchmark quality depends on independent, representative, owner-reviewed held-out datasets.",
            "No automatic promotion, deployment, or production access occurs.",
        ],
    }
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    return report


__all__ = ["evaluate_benchmark_suite"]
