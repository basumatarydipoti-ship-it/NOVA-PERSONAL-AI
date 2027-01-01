"""NOVA's isolated original-brain research package.

This package must not be imported by the production application until its
components have been implemented, tested, and deliberately integrated.
"""

from .config import BrainConfig
from .memory import Memory, MemoryLink, MemoryMatch, MemoryStore
from .context import AssembledContext, ContextMessage, assemble_context
from .intent import Intent, IntentResult, classify_intent
from .planner import CognitivePlan, create_plan
from .runtime import CognitiveResult, CognitiveRuntime
from .experience import Experience, ExperienceKind
from .identity import founder_record, preferred_form_of_address
from .learning_policy import LearningDecision, assess_training_candidate
from .learning import LearningItem, LearningQueue
from .model_registry import ModelRegistry
from .pipeline import run_training_pipeline

__all__ = [
    "BrainConfig",
    "Memory",
    "MemoryLink",
    "MemoryMatch",
    "MemoryStore",
    "AssembledContext",
    "ContextMessage",
    "assemble_context",
    "Intent",
    "IntentResult",
    "classify_intent",
    "CognitivePlan",
    "create_plan",
    "CognitiveResult",
    "CognitiveRuntime",
    "Experience",
    "ExperienceKind",
    "LearningDecision",
    "assess_training_candidate",
    "LearningItem",
    "LearningQueue",
    "ModelRegistry",
    "run_training_pipeline",
    "founder_record",
    "preferred_form_of_address",
]
