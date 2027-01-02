"""Tests for persistent end-to-end replacement-candidate conversations."""
import tempfile
import unittest
from pathlib import Path

from .candidate_runtime import PersistentCandidateRuntime


class RecordingGenerator:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, **options):
        self.prompts.append(prompt)
        return {"text": f"candidate reply {len(self.prompts)}", "generated_tokens": 3}


class PersistentCandidateRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.generator = RecordingGenerator()
        self.runtime = PersistentCandidateRuntime(
            self.generator, Path(self.temp.name) / "state"
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_chat_creates_session_and_persists_both_sides(self):
        result = self.runtime.chat("Hello NOVA")
        self.assertTrue(result.conversation_id)
        self.assertEqual(result.stored_message_count, 2)
        self.assertEqual(result.assistant_response.response, "candidate reply 1")
        self.assertEqual(
            [(item.role, item.content) for item in self.runtime.history(result.conversation_id)],
            [("user", "Hello NOVA"), ("assistant", "candidate reply 1")],
        )

    def test_follow_up_receives_prior_turn_as_context(self):
        first = self.runtime.chat("My project is called NOVA", conversation_id="master-session")
        second = self.runtime.chat("What is my project called?", conversation_id="master-session")
        self.assertEqual(first.conversation_id, second.conversation_id)
        self.assertIn("My project is called NOVA", self.generator.prompts[1])
        self.assertIn("candidate reply 1", self.generator.prompts[1])
        self.assertEqual(second.stored_message_count, 4)

    def test_session_survives_runtime_restart(self):
        self.runtime.chat("Remember this session", conversation_id="persistent")
        reopened = PersistentCandidateRuntime(
            RecordingGenerator(), Path(self.temp.name) / "state"
        )
        history = reopened.history("persistent")
        self.assertEqual([item.content for item in history], [
            "Remember this session", "candidate reply 1"
        ])

    def test_failed_generation_does_not_persist_half_turn(self):
        class BrokenGenerator:
            def generate(self, prompt, **options):
                raise RuntimeError("generation failed")

        broken = PersistentCandidateRuntime(
            BrokenGenerator(), Path(self.temp.name) / "broken"
        )
        with self.assertRaises(RuntimeError):
            broken.chat("Do not persist this", conversation_id="broken")
        self.assertEqual(broken.conversations.message_count("broken"), 0)

    def test_invalid_history_limit_is_rejected(self):
        with self.assertRaises(ValueError):
            PersistentCandidateRuntime(self.generator, Path(self.temp.name) / "bad", max_history_messages=0)


if __name__ == "__main__":
    unittest.main()
