"""Durable, isolated conversation history for NOVA's one-owner candidate runtime."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .context import ContextMessage


class ConversationStore:
    """SQLite conversation log with atomic user/assistant turn writes."""

    def __init__(self, database_path: str | Path) -> None:
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS conversation_messages (
                    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversation_messages
                ON conversation_messages(conversation_id, message_id)
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _validate_id(conversation_id: str) -> str:
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("conversation_id must be a non-empty string")
        value = conversation_id.strip()
        if len(value) > 128 or any(ord(char) < 32 for char in value):
            raise ValueError("conversation_id must be at most 128 printable characters")
        return value

    @staticmethod
    def _validate_content(content: str, field: str) -> str:
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{field} must be a non-empty string")
        if len(content) > 16000:
            raise ValueError(f"{field} exceeds the 16000-character limit")
        return content.strip()

    def append_turn(
        self, conversation_id: str, user_message: str, assistant_message: str
    ) -> tuple[ContextMessage, ContextMessage]:
        """Persist both sides together; neither is written if validation fails."""
        key = self._validate_id(conversation_id)
        user_text = self._validate_content(user_message, "user_message")
        assistant_text = self._validate_content(assistant_message, "assistant_message")
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.executemany(
                """INSERT INTO conversation_messages
                   (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)""",
                ((key, "user", user_text, timestamp),
                 (key, "assistant", assistant_text, timestamp)),
            )
        return ContextMessage("user", user_text), ContextMessage("assistant", assistant_text)

    def history(
        self, conversation_id: str, *, limit: int = 30
    ) -> list[ContextMessage]:
        key = self._validate_id(conversation_id)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100")
        with self._connect() as db:
            rows = db.execute(
                """SELECT role, content FROM conversation_messages
                   WHERE conversation_id = ? ORDER BY message_id DESC LIMIT ?""",
                (key, limit),
            ).fetchall()
        return [ContextMessage(row["role"], row["content"]) for row in reversed(rows)]

    def message_count(self, conversation_id: str) -> int:
        key = self._validate_id(conversation_id)
        with self._connect() as db:
            row = db.execute(
                "SELECT COUNT(*) AS count FROM conversation_messages WHERE conversation_id = ?",
                (key,),
            ).fetchone()
        return int(row["count"])


__all__ = ["ConversationStore"]
