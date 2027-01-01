"""Orchestrate memory retrieval, context assembly, intent routing and planning."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .context import AssembledContext, ContextMessage, assemble_context
from .intent import IntentResult, classify_intent
from .memory import MemoryMatch, MemoryStore
from .knowledge import KnowledgeMatch, KnowledgeStore
from .planner import CognitivePlan, create_plan
from .reasoning import ReasoningAssessment, ReasoningEngine, ReasoningEvidence


@dataclass(frozen=True)
class CognitiveResult:
    context: AssembledContext
    intent: IntentResult
    plan: CognitivePlan
    retrieved_memories: tuple[MemoryMatch, ...] = ()
    retrieved_knowledge: tuple[KnowledgeMatch, ...] = ()
    reasoning: ReasoningAssessment | None = None


class CognitiveRuntime:
    """Deterministic cognitive scaffold; memory access is explicitly injected."""

    def __init__(
        self, *, max_context_characters: int = 6000,
        memory_store: MemoryStore | None = None, memory_limit: int = 5,
        knowledge_store: KnowledgeStore | None = None, knowledge_limit: int = 8,
        reasoning_engine: ReasoningEngine | None = None,
    ) -> None:
        if max_context_characters < 1:
            raise ValueError("max_context_characters must be positive")
        if memory_limit < 1 or knowledge_limit < 1:
            raise ValueError("memory_limit and knowledge_limit must be positive")
        self.max_context_characters = max_context_characters
        self.memory_store = memory_store
        self.memory_limit = memory_limit
        self.knowledge_store = knowledge_store
        self.knowledge_limit = knowledge_limit
        self.reasoning_engine = reasoning_engine or ReasoningEngine()

    def process(
        self,
        user_message: str,
        *,
        history: Iterable[ContextMessage] = (),
        memories: Iterable[str] = (),
    ) -> CognitiveResult:
        history_items = list(history)
        memory_queries = [user_message]
        # Recent user turns add retrieval context for short follow-ups such as
        # "what about the cost?" without replacing the current request.
        memory_queries.extend(
            item.content for item in reversed(history_items)
            if item.role == "user"
        )
        retrieved = tuple(
            self.memory_store.retrieve_associated(memory_queries[:4], limit=self.memory_limit)
            if self.memory_store is not None else ()
        )
        knowledge = tuple(
            self.knowledge_store.retrieve(user_message, limit=self.knowledge_limit)
            if self.knowledge_store is not None else ()
        )
        memory_texts = [match.memory.content for match in retrieved]
        memory_texts.extend(
            f"Knowledge: {match.fact.subject} {match.fact.predicate} {match.fact.object} "
            f"(source: {match.fact.source}; confidence: {match.fact.confidence:.2f})"
            for match in knowledge
        )
        memory_texts.extend(memories)
        evidence = [
            ReasoningEvidence(
                content=match.memory.content,
                source=f"memory:{match.memory.category}",
                confidence=min(1.0, max(0.0, match.score)),
                evidence_type="memory",
            )
            for match in retrieved
        ]
        evidence.extend(
            ReasoningEvidence(
                content=f"{match.fact.subject} {match.fact.predicate} {match.fact.object}",
                source=match.fact.source,
                confidence=match.fact.confidence,
                subject=match.fact.subject,
                predicate=match.fact.predicate,
                object=match.fact.object,
                evidence_type="knowledge",
            )
            for match in knowledge
        )
        reasoning = self.reasoning_engine.analyze(user_message, evidence)
        context = assemble_context(
            user_message,
            history=history_items,
            memories=memory_texts,
            max_characters=self.max_context_characters,
        )
        intent = classify_intent(user_message)
        plan = create_plan(intent, user_message)
        return CognitiveResult(
            context=context, intent=intent, plan=plan,
            retrieved_memories=retrieved, retrieved_knowledge=knowledge,
            reasoning=reasoning,
        )
