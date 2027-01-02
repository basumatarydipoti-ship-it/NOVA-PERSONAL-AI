"""Tests for durable, isolated conversation history."""
import tempfile
import unittest
from pathlib import Path

from .conversation_store import ConversationStore


class ConversationStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "conversations.sqlite3"
        self.store = ConversationStore(self.path)

    def tearDown(self):
        self.temp.cleanup()

    def test_turn_is_persisted_and_reloaded_in_order(self):
        self.store.append_turn("session-a", "Hello", "Hi Master.")
        reopened = ConversationStore(self.path)
        history = reopened.history("session-a")
        self.assertEqual([(item.role, item.content) for item in history], [
            ("user", "Hello"), ("assistant", "Hi Master.")
        ])

    def test_conversations_are_isolated(self):
        self.store.append_turn("a", "private A", "reply A")
        self.store.append_turn("b", "private B", "reply B")
        self.assertEqual(self.store.message_count("a"), 2)
        self.assertEqual(self.store.history("a")[0].content, "private A")
        self.assertEqual(self.store.history("b")[0].content, "private B")

    def test_history_limit_returns_latest_messages_in_chronological_order(self):
        for index in range(3):
            self.store.append_turn("a", f"user {index}", f"assistant {index}")
        result = self.store.history("a", limit=3)
        self.assertEqual([item.content for item in result], [
            "assistant 1", "user 2", "assistant 2"
        ])

    def test_invalid_turn_does_not_write_partial_messages(self):
        with self.assertRaises(ValueError):
            self.store.append_turn("a", "valid user", " ")
        self.assertEqual(self.store.message_count("a"), 0)

    def test_invalid_ids_and_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            self.store.history(" ")
        with self.assertRaises(ValueError):
            self.store.history("a", limit=0)
        with self.assertRaises(ValueError):
            self.store.append_turn("bad\nkey", "hello", "hi")


if __name__ == "__main__":
    unittest.main()
