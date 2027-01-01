"""Conservative gate for selecting future training examples.

This is a policy gate, not a trainer. It deliberately defaults to rejection.
"""

from dataclasses import dataclass
import re

from .experience import Experience


_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(api[_-]?key|password|secret|access[_-]?token)\b\s*[:=]"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
)


@dataclass(frozen=True)
class LearningDecision:
    accepted: bool
    reason: str


def assess_training_candidate(experience: Experience) -> LearningDecision:
    """Require consent plus a meaningful label; reject obvious secret patterns."""
    if not experience.consent_for_training:
        return LearningDecision(False, "No explicit training consent.")
    if not experience.summary.strip():
        return LearningDecision(False, "Empty experience.")
    if any(pattern.search(experience.summary) for pattern in _SECRET_PATTERNS):
        return LearningDecision(False, "Possible credential material detected.")
    if not (
        experience.explicit_positive_feedback
        or experience.explicit_correction
        or experience.outcome_verified
    ):
        return LearningDecision(False, "No feedback or verified outcome.")
    return LearningDecision(True, "Eligible for human-reviewed dataset curation.")
