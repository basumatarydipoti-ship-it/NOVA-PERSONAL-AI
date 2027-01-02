"""Persistent conversation runtime for an isolated NOVA replacement candidate."""
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from uuid import uuid4
from pathlib import Path
from typing import Any

from .assistant import AssistantResponse
from .brain import IntegratedBrain
from .conversation_store import ConversationStore


@dataclass(frozen=True)
class CandidateChatResult:
    conversation_id: str
    assistant_response: AssistantResponse
    stored_message_count: int


class PersistentCandidateRuntime:
    """Compose the original model, cognitive brain and durable conversation log.

    A chat turn is committed only after generation succeeds. A process-local lock
    keeps read -> generate -> append ordered for concurrent calls in this runtime.
    This is a candidate service, not a production switch or a claim of model quality.
    """

    def __init__(
        self,
        generator: Any,
        database_directory: str | Path,
        *,
        max_history_messages: int = 30,
    ) -> None:
        if isinstance(max_history_messages, bool) or not isinstance(max_history_messages, int):
            raise ValueError("max_history_messages must be an integer")
        if not 1 <= max_history_messages <= 100:
            raise ValueError("max_history_messages must be between 1 and 100")
        self.database_directory = Path(database_directory)
        self.database_directory.mkdir(parents=True, exist_ok=True)
        self.brain = IntegratedBrain(generator, self.database_directory / "brain")
        self.conversations = ConversationStore(
            self.database_directory / "conversations.sqlite3"
        )
        self.max_history_messages = max_history_messages
        self._lock = RLock()

    def chat(
        self,
        message: str,
        *,
        conversation_id: str | None = None,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
    ) -> CandidateChatResult:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        key = conversation_id or str(uuid4())
        with self._lock:
            history = self.conversations.history(
                key, limit=self.max_history_messages
            ) if conversation_id is not None else []
            result = self.brain.respond(
                message,
                history=history,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            self.conversations.append_turn(key, message, result.response)
            return CandidateChatResult(
                conversation_id=key,
                assistant_response=result,
                stored_message_count=self.conversations.message_count(key),
            )

    def history(self, conversation_id: str) -> list:
        return self.conversations.history(
            conversation_id, limit=self.max_history_messages
        )


__all__ = ["CandidateChatResult", "PersistentCandidateRuntime"]
