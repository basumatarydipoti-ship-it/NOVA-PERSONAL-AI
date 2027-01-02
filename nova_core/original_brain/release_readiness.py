"""Evidence-based V1.0 release qualification for NOVA's original brain.

The gate is deliberately advisory: passing makes a candidate eligible for
Master's review. It never promotes a model, deploys a service, or switches
the production Gemini-backed assistant.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import Mapping


REQUIRED_EVIDENCE = (
    "language", "conversation", "knowledge", "instructions", "reasoning",
    "memory", "tool_use", "coding", "latency",
)


@dataclass(frozen=True)
class ReleaseEvidence:
    checkpoint_sha256: str
    training_corpus_sha256: str
    heldout_dataset_sha256: str
    benchmark_results: Mapping[str, bool]
    human_evaluation_passed: bool
    security_review_passed: bool
    rollback_test_passed: bool
    owner_approval: bool = False


@dataclass(frozen=True)
class ReleaseReadinessReport:
    qualified_for_owner_review: bool
    status: str
    missing_evidence: tuple[str, ...]
    failed_evidence: tuple[str, ...]
    evidence_fingerprint: str
    production_switch_allowed: bool = False
    note: str = (
        "This gate never authorizes deployment or a production switch. "
        "Passing only qualifies the candidate for explicit owner review."
    )

    def to_dict(self) -> dict:
        return asdict(self)


def _valid_sha256(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def evaluate_release_readiness(evidence: ReleaseEvidence) -> ReleaseReadinessReport:
    """Validate complete, explicit V1.0 evidence without side effects."""
    if not isinstance(evidence, ReleaseEvidence):
        raise TypeError("evidence must be a ReleaseEvidence instance")

    missing: list[str] = []
    failed: list[str] = []
    for field_name in ("checkpoint_sha256", "training_corpus_sha256", "heldout_dataset_sha256"):
        value = getattr(evidence, field_name)
        if not value:
            missing.append(field_name)
        elif not _valid_sha256(value):
            failed.append(field_name)

    if not isinstance(evidence.benchmark_results, Mapping):
        raise TypeError("benchmark_results must be a mapping of benchmark names to booleans")
    for name in REQUIRED_EVIDENCE:
        if name not in evidence.benchmark_results:
            missing.append("benchmark:" + name)
        elif evidence.benchmark_results[name] is not True:
            failed.append("benchmark:" + name)

    for field_name in ("human_evaluation_passed", "security_review_passed", "rollback_test_passed"):
        value = getattr(evidence, field_name)
        if value is not True:
            failed.append(field_name)

    if evidence.owner_approval is not False:
        raise ValueError("owner_approval must remain false; this gate cannot approve production")

    canonical = {
        "checkpoint_sha256": evidence.checkpoint_sha256,
        "training_corpus_sha256": evidence.training_corpus_sha256,
        "heldout_dataset_sha256": evidence.heldout_dataset_sha256,
        "benchmark_results": dict(sorted(evidence.benchmark_results.items())),
        "human_evaluation_passed": evidence.human_evaluation_passed,
        "security_review_passed": evidence.security_review_passed,
        "rollback_test_passed": evidence.rollback_test_passed,
        "owner_approval": False,
    }
    fingerprint = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    qualified = not missing and not failed
    return ReleaseReadinessReport(
        qualified_for_owner_review=qualified,
        status="qualified_for_owner_review" if qualified else "blocked",
        missing_evidence=tuple(missing),
        failed_evidence=tuple(failed),
        evidence_fingerprint=fingerprint,
    )


__all__ = [
    "REQUIRED_EVIDENCE",
    "ReleaseEvidence",
    "ReleaseReadinessReport",
    "evaluate_release_readiness",
]
