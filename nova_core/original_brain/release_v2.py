"""V2.0 evidence gate: candidate may be reviewed, never auto-promoted/deployed."""
from __future__ import annotations
from dataclasses import dataclass,asdict
import hashlib,json,re
from typing import Mapping

_REQUIRED=("language","conversation","knowledge","instructions","reasoning","memory","tool_use","coding","latency")
_HEX=re.compile(r"^[0-9a-f]{64}$")
@dataclass(frozen=True)
class V2ReleaseEvidence:
    checkpoint_sha256: str
    corpus_sha256: str
    heldout_sha256: str
    preference_sha256: str
    tool_trace_sha256: str
    training_run_id: str
    benchmark_passes: Mapping[str,bool]
    corpus_audit_passed: bool
    adversarial_passed: bool
    human_evaluation_passed: bool
    security_review_passed: bool
    rollback_test_passed: bool
    owner_approval: bool = False

@dataclass(frozen=True)
class V2ReleaseReport:
    qualified_for_owner_review: bool
    status: str
    missing: tuple[str,...]
    failed: tuple[str,...]
    evidence_sha256: str
    production_switch_allowed: bool = False
    def to_dict(self): return asdict(self)

def evaluate_v2_release(evidence: V2ReleaseEvidence) -> V2ReleaseReport:
    if not isinstance(evidence,V2ReleaseEvidence): raise TypeError("evidence must be V2ReleaseEvidence")
    missing=[]; failed=[]
    for field in ("checkpoint_sha256","corpus_sha256","heldout_sha256","preference_sha256","tool_trace_sha256"):
        value=getattr(evidence,field)
        if not value: missing.append(field)
        elif not isinstance(value,str) or not _HEX.fullmatch(value): failed.append(field)
    if not isinstance(evidence.training_run_id,str) or not evidence.training_run_id.strip(): missing.append("training_run_id")
    if not isinstance(evidence.benchmark_passes,Mapping): raise TypeError("benchmark_passes must be a mapping")
    for name in _REQUIRED:
        if name not in evidence.benchmark_passes: missing.append("benchmark:"+name)
        elif evidence.benchmark_passes[name] is not True: failed.append("benchmark:"+name)
    for field in ("corpus_audit_passed","adversarial_passed","human_evaluation_passed","security_review_passed","rollback_test_passed"):
        if getattr(evidence,field) is not True: failed.append(field)
    if evidence.owner_approval is not False: raise ValueError("owner_approval must remain false; this gate cannot approve production")
    payload=asdict(evidence)
    digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),default=str).encode()).hexdigest()
    qualified=not missing and not failed
    return V2ReleaseReport(qualified,"qualified_for_owner_review" if qualified else "blocked",tuple(missing),tuple(failed),digest)

__all__=["V2ReleaseEvidence","V2ReleaseReport","evaluate_v2_release"]
