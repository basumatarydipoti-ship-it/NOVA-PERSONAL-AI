"""NOVA's isolated original-brain research package.

This package must not be imported by the production application until its
components have been implemented, tested, and deliberately integrated.
"""

from .config import BrainConfig
from .experience import Experience, ExperienceKind
from .learning_policy import LearningDecision, assess_training_candidate

__all__ = [
    "BrainConfig",
    "Experience",
    "ExperienceKind",
    "LearningDecision",
    "assess_training_candidate",
]
