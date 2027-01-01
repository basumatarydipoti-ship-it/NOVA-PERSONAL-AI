"""Orchestrate memory retrieval, context assembly, intent routing and planning."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .context import AssembledContext, ContextMessage, assemble_context
from .intent import IntentResult, classify_intent
from .memory import MemoryMatch, MemoryStore
from .planner import CognitivePlan, create_plan


@dataclass(frozen=True)
class CognitiveResult:
    context: AssembledContext
    intent: IntentResult
    plan: CognitivePlan
    retrieved_memories: tuple[MemoryMatch, ...] = ()


class CognitiveRuntime:
    """Deterministic cognitive scaffold; memory access is explicitly injected."""

    def __init__(
        self, *, max_context_characters: int = 6000,
        memory_store: MemoryStore | None = None, memory_limit: int = 5,
    ) -> None:
        if max_context_characters < 1:
            raise ValueError("max_context_characters must be positive")
        if memory_limit < 1:
            raise ValueError("memory_limit must be positive")
        self.max_context_characters = max_context_characters
        self.memory_store = memory_store
        self.memory_limit = memory_limit

    def process(
        self,
        user_message: str,
        *,
        history: Iterable[ContextMessage] = (),
        memories: Iterable[str] = (),
    ) -> CognitiveResult:
        retrieved = tuple(
            self.memory_store.retrieve(user_message, limit=self.memory_limit)
            if self.memory_store is not None else ()
        )
        memory_texts = [match.memory.content for match in retrieved]
        memory_texts.extend(memories)
        context = assemble_context(
            user_message,
            history=history,
            memories=memory_texts,
            max_characters=self.max_context_characters,
        )
        intent = classify_intent(user_message)
        plan = create_plan(intent, user_message)
        return CognitiveResult(
            context=context, intent=intent, plan=plan,
            retrieved_memories=retrieved,
        )
