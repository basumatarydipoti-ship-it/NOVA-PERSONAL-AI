"""Single composition root joining NOVA's isolated original-brain subsystems.

This layer wires persistent stores, cognitive retrieval, response generation,
reviewed experience recall and verified performance feedback. It does not train,
promote, deploy, or modify model weights during conversation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .assistant import AssistantResponse, CognitiveAssistant
from .agent import AgentToolRegistry, GoalDirectedAgent
from .context import ContextMessage
from .experience import Experience
from .knowledge import KnowledgeFact, KnowledgeStore
from .learning import LearningItem, LearningQueue
from .memory import Memory, MemoryStore
from .performance import PerformanceEvaluator, PerformanceObservation, PerformanceReport
from .runtime import CognitiveRuntime
from .semantic_index import SemanticMemoryIndex
from .semantic_memory import SemanticMemoryEncoder


@dataclass(frozen=True)
class BrainHealth:
    status: str
    response_generator_ready: bool
    memory_records: int
    approved_knowledge_facts: int
    pending_knowledge_facts: int
    approved_experiences: int
    pending_experiences: int
    verified_outcomes: int
    memory_retrieval_mode: str
    semantic_retrieval_ready: bool
    training_during_conversation: bool = False
    automatic_model_promotion: bool = False


class IntegratedBrain:
    """Persistent one-owner brain composition for a checkpoint-backed generator.

    All stores are local SQLite databases in one directory. New memories and
    knowledge facts are explicit writes; knowledge is pending until reviewed.
    Experiences remain pending and cannot be used for training without consent
    and an explicit review. Conversation never trains or promotes a model.
    """

    def __init__(
        self,
        generator: Any,
        database_directory: str | Path,
        *,
        max_context_characters: int = 6000,
        memory_limit: int = 5,
        knowledge_limit: int = 8,
        memory_retrieval_mode: str = "associative",
        semantic_encoder: SemanticMemoryEncoder | None = None,
        semantic_index: SemanticMemoryIndex | None = None,
        history_strategy: str = "balanced",
    ) -> None:
        if not callable(getattr(generator, "generate", None)):
            raise TypeError("generator must provide generate()")
        self.database_directory = Path(database_directory)
        self.database_directory.mkdir(parents=True, exist_ok=True)
        self.memories = MemoryStore(self.database_directory / "memories.sqlite3")
        self.knowledge = KnowledgeStore(self.database_directory / "knowledge.sqlite3")
        self.learning = LearningQueue(self.database_directory / "learning.sqlite3")
        self.performance = PerformanceEvaluator(self.database_directory / "performance.sqlite3")
        self.runtime = CognitiveRuntime(
            max_context_characters=max_context_characters,
            memory_store=self.memories,
            memory_limit=memory_limit,
            knowledge_store=self.knowledge,
            knowledge_limit=knowledge_limit,
            memory_retrieval_mode=memory_retrieval_mode,
            semantic_encoder=semantic_encoder,
            semantic_index=semantic_index,
            history_strategy=history_strategy,
        )
        self.assistant = CognitiveAssistant(
            generator,
            runtime=self.runtime,
            learning_queue=self.learning,
            performance_evaluator=self.performance,
        )

    def create_agent(self, tools: AgentToolRegistry) -> GoalDirectedAgent:
        """Create a bounded goal-directed agent using only explicitly supplied tools."""
        return GoalDirectedAgent(tools)

    def respond(
        self,
        user_message: str,
        *,
        history: Iterable[ContextMessage] = (),
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
        max_revision_attempts: int = 1,
    ) -> AssistantResponse:
        """Run the complete retrieval -> reasoning -> generation -> reflection path."""
        return self.assistant.respond(
            user_message,
            history=history,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            max_revision_attempts=max_revision_attempts,
        )

    def remember(
        self, content: str, *, category: str = "general",
        importance: int = 3, source: str = "user_provided",
        tags: Iterable[str] = (),
    ) -> Memory:
        return self.memories.add(
            content, category=category, importance=importance,
            source=source, tags=tags,
        )

    def add_knowledge(
        self, subject: str, predicate: str, object: str, *,
        category: str = "general", source: str, confidence: float = 0.5,
    ) -> KnowledgeFact:
        """Add a pending fact; callers must explicitly review it before recall."""
        return self.knowledge.add_fact(
            subject, predicate, object, category=category,
            source=source, confidence=confidence,
        )

    def review_knowledge(self, fact_id: str, *, approve: bool) -> KnowledgeFact:
        return self.knowledge.review(fact_id, approve=approve)

    def capture_experience(self, experience: Experience) -> LearningItem:
        return self.learning.capture(experience)

    def review_experience(
        self, experience_id: str, *, approve: bool, note: str = "",
    ) -> LearningItem:
        return self.learning.review(experience_id, approve=approve, note=note)

    def record_verified_outcome(
        self, *, category: str, rating: int, note: str = "",
        weakness: str = "",
    ) -> PerformanceObservation:
        return self.assistant.record_outcome(
            category=category, rating=rating, verified=True,
            note=note, weakness=weakness,
        )

    def performance_report(self, category: str) -> PerformanceReport:
        return self.performance.report(category)

    def health(self) -> BrainHealth:
        """Return a factual component snapshot without exposing stored content."""
        knowledge = self.knowledge.list_facts(status="all")
        experiences = self.learning.list()
        semantic_ready = (
            self.runtime.memory_retrieval_mode == "associative"
            or self.runtime.semantic_encoder is not None
            and self.runtime.semantic_encoder.is_trained
        )
        return BrainHealth(
            status="ready" if callable(getattr(self.assistant.generator, "generate", None)) else "not_ready",
            response_generator_ready=callable(getattr(self.assistant.generator, "generate", None)),
            memory_records=len(self.memories.list()),
            approved_knowledge_facts=sum(item.status == "approved" for item in knowledge),
            pending_knowledge_facts=sum(item.status == "pending" for item in knowledge),
            approved_experiences=sum(item.status == "approved" for item in experiences),
            pending_experiences=sum(item.status == "pending" for item in experiences),
            verified_outcomes=len(self.performance.list()),
            memory_retrieval_mode=self.runtime.memory_retrieval_mode,
            semantic_retrieval_ready=semantic_ready,
        )


__all__ = ["BrainHealth", "IntegratedBrain"]
