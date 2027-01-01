"""Typed experience records for future learning workflows."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4


class ExperienceKind(str, Enum):
    CONVERSATION = "conversation"
    TASK = "task"
    CORRECTION = "correction"
    EVALUATION = "evaluation"


@dataclass(frozen=True)
class Experience:
    """A traceable event; collection does not imply training permission."""

    kind: ExperienceKind
    summary: str
    source: str
    consent_for_training: bool = False
    explicit_positive_feedback: bool = False
    explicit_correction: bool = False
    outcome_verified: bool = False
    experience_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    schema_version: int = 1

    def to_dict(self) -> dict:
        data = asdict(self)
        data["kind"] = self.kind.value
        return data
