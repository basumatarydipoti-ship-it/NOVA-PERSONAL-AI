"""Owner-gated end-to-end candidate training and five-domain evaluation.

The function trains only an isolated candidate. It never promotes or deploys.
All five benchmark datasets must be separate from training and from each other.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .approved_training_runner import run_approved_candidate_training
from .benchmark_suite import evaluate_benchmark_suite
from .candidate_validation import DEFAULT_BENCHMARKS


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_reviewed_candidate_and_benchmark(
    *, dataset: str | Path, manifest: str | Path,
    base_checkpoint: str | Path, candidate_checkpoint: str | Path,
    training_report: str | Path, benchmark_datasets: dict[str, str | Path],
    benchmark_stages: dict[str, str], tracker_db: str | Path,
    report_path: str | Path, owner_approved: bool = False,
    device: str = "cpu", epochs: int = 1, batch_size: int = 4,
    max_regression: float = 0.0,
) -> dict:
    if owner_approved is not True:
        raise PermissionError("explicit owner_approved confirmation is required")
    if set(benchmark_datasets) != set(DEFAULT_BENCHMARKS):
        raise ValueError("exactly the five required benchmark datasets must be supplied")
    if set(benchmark_stages) != set(DEFAULT_BENCHMARKS):
        raise ValueError("a stage must be supplied for every benchmark")
    training_path = Path(dataset).resolve()
    benchmark_paths = [Path(benchmark_datasets[name]).resolve() for name in DEFAULT_BENCHMARKS]
    if len(set(benchmark_paths)) != len(DEFAULT_BENCHMARKS):
        raise ValueError("each benchmark must use a separate file")
    if training_path in benchmark_paths:
        raise ValueError("training data cannot be reused as a held-out benchmark")
    if not Path(manifest).is_file():
        raise FileNotFoundError(manifest)
    approval = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if not isinstance(approval, dict) or approval.get("owner_approved") is not True:
        raise PermissionError("training manifest must contain owner_approved=true")
    if approval.get("dataset_sha256") != _sha256(training_path):
        raise PermissionError("training dataset no longer matches its approval manifest")
    if any(not path.is_file() for path in benchmark_paths):
        raise FileNotFoundError("one or more held-out benchmark files are missing")
    hashes = [_sha256(path) for path in benchmark_paths]
    if len(set(hashes)) != len(hashes) or _sha256(training_path) in hashes:
        raise ValueError("training and benchmark files must have distinct content hashes")

    training = run_approved_candidate_training(
        dataset=training_path, manifest=manifest, base_checkpoint=base_checkpoint,
        candidate_checkpoint=candidate_checkpoint, report_path=training_report,
        device=device, epochs=epochs, batch_size=batch_size,
    )
    benchmark = evaluate_benchmark_suite(
        baseline_checkpoint=base_checkpoint, candidate_checkpoint=candidate_checkpoint,
        benchmark_datasets=benchmark_datasets, benchmark_stages=benchmark_stages,
        tracker_db=tracker_db, report_path=report_path,
        batch_size=batch_size, device=device, max_regression=max_regression,
    )
    report = {
        "training": training,
        "five_domain_evaluation": benchmark,
        "eligible_for_human_release_review": benchmark["eligible_for_human_review"],
        "promotion": "not_attempted",
        "production_changed": False,
        "limitations": [
            "This gate compares response loss/perplexity, not factual correctness or full task competence.",
            "Distinct files and hashes do not prove semantic independence; audit source overlap and split quality.",
            "A passing benchmark only qualifies the candidate for human review, never automatic promotion.",
        ],
    }
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and five-domain evaluate an owner-approved NOVA candidate")
    for flag in ("dataset", "manifest", "base-checkpoint", "candidate-checkpoint",
                 "training-report", "tracker-db", "report"):
        parser.add_argument("--" + flag, required=True)
    for name in DEFAULT_BENCHMARKS:
        parser.add_argument("--" + name + "-dataset", required=True)
        parser.add_argument("--" + name + "-stage", choices=("conversation", "instruction"), required=True)
    parser.add_argument("--owner-approved", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-regression", type=float, default=0.0)
    args = parser.parse_args()
    datasets = {name: getattr(args, name + "_dataset") for name in DEFAULT_BENCHMARKS}
    stages = {name: getattr(args, name + "_stage") for name in DEFAULT_BENCHMARKS}
    result = train_reviewed_candidate_and_benchmark(
        dataset=args.dataset, manifest=args.manifest,
        base_checkpoint=args.base_checkpoint, candidate_checkpoint=args.candidate_checkpoint,
        training_report=args.training_report, benchmark_datasets=datasets,
        benchmark_stages=stages, tracker_db=args.tracker_db, report_path=args.report,
        owner_approved=args.owner_approved, device=args.device, epochs=args.epochs,
        batch_size=args.batch_size, max_regression=args.max_regression,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
