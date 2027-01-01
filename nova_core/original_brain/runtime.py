"""Orchestrate context assembly, intent routing and task planning."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .context import AssembledContext, ContextMessage, assemble_context
from .intent import IntentResult, classify_intent
from .planner import CognitivePlan, create_plan


@dataclass(frozen=True)
class CognitiveResult:
    context: AssembledContext
    intent: IntentResult
    plan: CognitivePlan


class CognitiveRuntime:
    """Deterministic cognitive scaffold; no model inference or tools are run."""

    def __init__(self, *, max_context_characters: int = 6000) -> None:
        if max_context_characters < 1:
            raise ValueError("max_context_characters must be positive")
        self.max_context_characters = max_context_characters

    def process(
        self,
        user_message: str,
        *,
        history: Iterable[ContextMessage] = (),
        memories: Iterable[str] = (),
    ) -> CognitiveResult:
        context = assemble_context(
            user_message,
            history=history,
            memories=memories,
            max_characters=self.max_context_characters,
        )
        intent = classify_intent(user_message)
        plan = create_plan(intent, user_message)
        return CognitiveResult(context=context, intent=intent, plan=plan)
