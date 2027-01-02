"""Evidence gate for the NOVA V4.0 independent-brain production candidate.

This module is deliberately evidence-only. It does not train, promote, deploy,
or switch production. Passing means eligible for Master review, not automatic
approval. All evidence must come from real runs and reviewed datasets.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import Mapping

REQUIRED_BENCHMARKS = (
    "hindi_quality", "english_quality", "mixed_language_quality",
    "multi_turn", "knowledge", "reasoning", "memory_recall",
    "tool_use", "coding", "latency", "recovery",
)
REQUIRED_REVIEWS = (
    "dataset_provenance", "human_evaluation", "privacy",
    "security", "authorization", "rollback", "hardware_compatibility",
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

@dataclass(frozen=True)
class V4ReleaseEvidence:
    model_checkpoint_sha256: str
    tokenizer_sha256: str
    training_dataset_sha256: str
    heldout_dataset_sha256: str
    training_run_id: str
    benchmark_passes: Mapping[str, bool]
    review_passes: Mapping[str, bool]
    independent_inference_verified: bool
    production_isolation_verified: bool
    fallback_and_rollback_verified: bool
    owner_approval: bool = False

@dataclass(frozen=True)
class V4ReleaseReport:
    qualified_for_owner_review: bool
    status: str
    missing: tuple[str, ...]
    failed: tuple[str, ...]
    evidence_sha256: str
    production_switch_allowed: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

def evaluate_v4_release(evidence: V4ReleaseEvidence) -> V4ReleaseReport:
    """Validate a complete V4 evidence package without side effects."""
    if not isinstance(evidence, V4ReleaseEvidence):
        raise TypeError("evidence must be V4ReleaseEvidence")
    missing: list[str] = []
    failed: list[str] = []
    for name in ("model_checkpoint_sha256", "tokenizer_sha256",
                 "training_dataset_sha256", "heldout_dataset_sha256"):
        value = getattr(evidence, name)
        if not value:
            missing.append(name)
        elif not isinstance(value, str) or not _SHA256.fullmatch(value):
            failed.append(name)
    if not isinstance(evidence.training_run_id, str) or not evidence.training_run_id.strip():
        missing.append("training_run_id")
    for group_name, values, required in (
        ("benchmark", evidence.benchmark_passes, REQUIRED_BENCHMARKS),
        ("review", evidence.review_passes, REQUIRED_REVIEWS),
    ):
        if not isinstance(values, Mapping):
            raise TypeError(group_name + "_passes must be a mapping")
        for name in required:
            key = group_name + ":" + name
            if name not in values:
                missing.append(key)
            elif values[name] is not True:
                failed.append(key)
    for name in ("independent_inference_verified",
                 "production_isolation_verified",
                 "fallback_and_rollback_verified"):
        if getattr(evidence, name) is not True:
            failed.append(name)
    if evidence.owner_approval is not False:
        raise ValueError("owner_approval must remain false; only Master can approve the switch")
    payload = asdict(evidence)
    digest = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")).hexdigest()
    qualified = not missing and not failed
    return V4ReleaseReport(
        qualified, "qualified_for_owner_review" if qualified else "blocked",
        tuple(missing), tuple(failed), digest, False,
    )

__all__ = ["REQUIRED_BENCHMARKS", "REQUIRED_REVIEWS", "V4ReleaseEvidence",
           "V4ReleaseReport", "evaluate_v4_release"]