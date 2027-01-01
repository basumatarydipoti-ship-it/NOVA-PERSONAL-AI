"""Cross-benchmark candidate validation gate; never promotes or deploys."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping

from .experiment_tracker import ExperimentTracker


DEFAULT_BENCHMARKS = ("language", "conversation", "knowledge", "instructions", "reasoning")


@dataclass(frozen=True)
class BenchmarkResult:
    benchmark: str
    outcome: str
    baseline_loss: float
    candidate_loss: float
    loss_delta: float
    dataset_sha256: str


@dataclass(frozen=True)
class CandidateValidation:
    eligible_for_human_review: bool
    passed: bool
    required_benchmarks: tuple[str, ...]
    results: tuple[BenchmarkResult, ...]
    missing_benchmarks: tuple[str, ...]
    failed_benchmarks: tuple[str, ...]
    note: str = (
        "Validation only. Eligibility is not approval; no checkpoint was promoted or deployed."
    )

    def to_dict(self) -> dict:
        return asdict(self)


def validate_candidate_across_benchmarks(
    tracker: ExperimentTracker,
    evaluation_pairs: Mapping[str, tuple[str, str]],
    *,
    required_benchmarks: tuple[str, ...] = DEFAULT_BENCHMARKS,
    max_regression: float = 0.0,
) -> CandidateValidation:
    """Check a candidate against its baseline on every required benchmark.

    Each mapping value is (baseline_evaluation_id, candidate_evaluation_id).
    ExperimentTracker enforces identical dataset hashes and evaluation coverage
    within each pair. Missing or regressing benchmarks fail the gate.
    """
    if not isinstance(tracker, ExperimentTracker):
        raise TypeError("tracker must be an ExperimentTracker")
    if not isinstance(evaluation_pairs, Mapping):
        raise TypeError("evaluation_pairs must map benchmark names to evaluation ID pairs")
    if not required_benchmarks or any(
        not isinstance(name, str) or not name.strip() for name in required_benchmarks
    ):
        raise ValueError("required_benchmarks must contain non-empty names")
    if len(set(required_benchmarks)) != len(required_benchmarks):
        raise ValueError("required_benchmarks must be unique")
    if isinstance(max_regression, bool) or not isinstance(max_regression, (int, float)):
        raise ValueError("max_regression must be a non-negative number")
    if not math.isfinite(max_regression) or max_regression < 0:
        raise ValueError("max_regression must be a finite non-negative number")

    missing = tuple(name for name in required_benchmarks if name not in evaluation_pairs)
    results = []
    failed = []
    for name in required_benchmarks:
        if name not in evaluation_pairs:
            continue
        pair = evaluation_pairs[name]
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"{name}: expected (baseline_id, candidate_id)")
        baseline = tracker.get(pair[0])
        candidate = tracker.get(pair[1])
        if baseline is None or candidate is None:
            raise KeyError(f"{name}: unknown baseline or candidate evaluation")
        if baseline["dataset_sha256"] != candidate["dataset_sha256"]:
            raise ValueError(f"{name}: evaluations must use the exact same held-out dataset")
        if baseline["tokens"] != candidate["tokens"] or baseline["examples"] != candidate["examples"]:
            raise ValueError(f"{name}: evaluation coverage differs; comparison is not valid")
        delta = candidate["loss"] - baseline["loss"]
        outcome = "improved" if delta < 0 else "regressed" if delta > 0 else "unchanged"
        item = BenchmarkResult(
            benchmark=name,
            outcome=outcome,
            baseline_loss=baseline["loss"],
            candidate_loss=candidate["loss"],
            loss_delta=delta,
            dataset_sha256=baseline["dataset_sha256"],
        )
        results.append(item)
        if item.loss_delta > max_regression:
            failed.append(name)

    passed = not missing and not failed
    return CandidateValidation(
        eligible_for_human_review=passed,
        passed=passed,
        required_benchmarks=tuple(required_benchmarks),
        results=tuple(results),
        missing_benchmarks=missing,
        failed_benchmarks=tuple(failed),
    )


__all__ = [
    "BenchmarkResult",
    "CandidateValidation",
    "DEFAULT_BENCHMARKS",
    "validate_candidate_across_benchmarks",
]
