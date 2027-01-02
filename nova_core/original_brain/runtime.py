"""Orchestrate memory retrieval, context assembly, intent routing and planning."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .context import AssembledContext, ContextMessage, assemble_context, resolve_reference
from .intent import IntentResult, classify_intent
from .memory import MemoryMatch, MemoryStore
from .knowledge import KnowledgeMatch, KnowledgeStore
from .planner import CognitivePlan, create_plan
from .reasoning import ReasoningAssessment, ReasoningEngine, ReasoningEvidence
from .semantic_memory import SemanticMemoryEncoder
from .semantic_index import SemanticMemoryIndex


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
        memory_retrieval_mode: str = "associative",
        semantic_encoder: SemanticMemoryEncoder | None = None,
        semantic_index: SemanticMemoryIndex | None = None,
        history_strategy: str = "balanced",
    ) -> None:
        if max_context_characters < 1:
            raise ValueError("max_context_characters must be positive")
        if memory_limit < 1 or knowledge_limit < 1:
            raise ValueError("memory_limit and knowledge_limit must be positive")
        if history_strategy not in {"recent", "balanced"}:
            raise ValueError("history_strategy must be recent or balanced")
        self.history_strategy = history_strategy
        self.max_context_characters = max_context_characters
        self.memory_store = memory_store
        self.memory_limit = memory_limit
        self.knowledge_store = knowledge_store
        self.knowledge_limit = knowledge_limit
        if memory_retrieval_mode not in {"associative", "semantic", "hybrid"}:
            raise ValueError("memory_retrieval_mode must be associative, semantic or hybrid")
        if memory_retrieval_mode != "associative" and semantic_encoder is None:
            raise ValueError("semantic and hybrid retrieval require a trained semantic encoder")
        if semantic_encoder is not None and not semantic_encoder.is_trained:
            raise ValueError("semantic_encoder must be trained")
        if memory_retrieval_mode != "associative" and memory_store is None:
            raise ValueError("semantic and hybrid retrieval require a memory_store")
        if semantic_index is not None and memory_retrieval_mode != "semantic":
            raise ValueError("semantic_index can only be used with semantic retrieval mode")
        if semantic_index is not None and memory_store is None:
            raise ValueError("semantic_index requires a memory_store")
        self.memory_retrieval_mode = memory_retrieval_mode
        self.semantic_encoder = semantic_encoder
        self.semantic_index = semantic_index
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
        resolved_reference = resolve_reference(user_message, history_items)
        if resolved_reference is not None:
            memory_queries.append(resolved_reference.content)
        # Recent user turns add retrieval context for short follow-ups such as
        # "what about the cost?" without replacing the current request.
        memory_queries.extend(
            item.content for item in reversed(history_items)
            if item.role == "user"
        )
        retrieved: tuple[MemoryMatch, ...] = ()
        if self.memory_store is not None:
            if self.memory_retrieval_mode == "associative":
                retrieved = tuple(self.memory_store.retrieve_associated(memory_queries[:4], limit=self.memory_limit))
            elif self.memory_retrieval_mode == "semantic":
                assert self.semantic_encoder is not None
                matches = (
                    self.semantic_index.search(user_message, self.memory_store, self.semantic_encoder, limit=self.memory_limit)
                    if self.semantic_index is not None
                    else self.memory_store.retrieve_semantic(user_message, self.semantic_encoder, limit=self.memory_limit)
                )
                retrieved = tuple(matches)
            else:
                assert self.semantic_encoder is not None
                retrieved = tuple(self.memory_store.retrieve_hybrid(user_message, self.semantic_encoder, limit=self.memory_limit))
        knowledge = tuple(
            self.knowledge_store.retrieve(
                " ".join([user_message, resolved_reference.content])
                if resolved_reference is not None else user_message,
                limit=self.knowledge_limit,
            )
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
            history_strategy=self.history_strategy,
        )
        intent = classify_intent(user_message)
        plan = create_plan(intent, user_message)
        return CognitiveResult(
            context=context, intent=intent, plan=plan,
            retrieved_memories=retrieved, retrieved_knowledge=knowledge,
            reasoning=reasoning,
        )
