"""Cross-benchmark candidate validation gate; never promotes or deploys."""
from __future__ import annotations

from dataclasses import asdict, dataclass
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
    if max_regression < 0:
        raise ValueError("max_regression must be a non-negative number")

    missing = tuple(name for name in required_benchmarks if name not in evaluation_pairs)
    results = []
    failed = []
    for name in required_benchmarks:
        if name not in evaluation_pairs:
            continue
        pair = evaluation_pairs[name]
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"{name}: expected (baseline_id, candidate_id)")
        comparison = tracker.compare(pair[0], pair[1])
        item = BenchmarkResult(
            benchmark=name,
            outcome=comparison["outcome"],
            baseline_loss=comparison["baseline_loss"],
            candidate_loss=comparison["candidate_loss"],
            loss_delta=comparison["loss_delta"],
            dataset_sha256=comparison["dataset_sha256"],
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
