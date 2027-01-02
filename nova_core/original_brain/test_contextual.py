"""Focused tests for V0.4 contextual selection and reference resolution."""
import unittest

from .context import ContextMessage, assemble_context, resolve_reference
from .runtime import CognitiveRuntime


class ContextReferenceTests(unittest.TestCase):
    def test_explicit_user_reference_selects_latest_user_turn(self):
        history = [
            ContextMessage("user", "The project target is five megawatts."),
            ContextMessage("assistant", "We can model its costs."),
            ContextMessage("user", "The grid connection needs review."),
        ]
        result = resolve_reference("What did I say earlier?", history)
        self.assertIn("The grid connection needs review.", result.content)
        self.assertEqual(result.role, "reference")

    def test_explicit_assistant_reference_selects_latest_assistant_turn(self):
        history = [
            ContextMessage("assistant", "First design used a small encoder."),
            ContextMessage("user", "Can you improve it?"),
            ContextMessage("assistant", "The revised design uses three views."),
        ]
        result = resolve_reference("What did you say before?", history)
        self.assertIn("The revised design uses three views.", result.content)

    def test_topical_follow_up_selects_matching_older_turn(self):
        history = [
            ContextMessage("user", "We discussed the solar project capacity and five MW target."),
            ContextMessage("assistant", "I can help compare the options."),
            ContextMessage("user", "I also enjoy classical piano."),
        ]
        result = resolve_reference("What about the solar capacity?", history)
        self.assertIn("solar project capacity", result.content)

    def test_ambiguous_pronoun_uses_latest_user_anchor(self):
        history = [
            ContextMessage("user", "The blue design is preferred."),
            ContextMessage("assistant", "I can compare the designs."),
            ContextMessage("user", "The black option is cheaper."),
        ]
        result = resolve_reference("Tell me more about it.", history)
        self.assertIn("The black option is cheaper.", result.content)

    def test_hindi_reference_cue_is_supported(self):
        history = [ContextMessage("user", "हम सोलर प्रोजेक्ट पर बात कर रहे थे।")]
        result = resolve_reference("इसके बारे में बताओ", history)
        self.assertIsNotNone(result)
        self.assertIn("सोलर प्रोजेक्ट", result.content)

    def test_no_reference_without_cue(self):
        self.assertIsNone(resolve_reference(
            "Explain semantic retrieval.",
            [ContextMessage("user", "We discussed solar energy.")],
        ))

    def test_empty_history_does_not_invent_reference(self):
        self.assertIsNone(resolve_reference("What about it?", []))


class ContextSelectionTests(unittest.TestCase):
    def test_balanced_selection_recovers_relevant_older_turn(self):
        history = [
            ContextMessage("user", "Solar project capacity target is five MW."),
            ContextMessage("assistant", "Unrelated filler " * 40),
            ContextMessage("user", "We were also discussing music."),
        ]
        result = assemble_context(
            "What about solar capacity?",
            history=history,
            max_characters=180,
            history_strategy="balanced",
        )
        contents = [item.content for item in result.messages]
        self.assertIn("Solar project capacity target is five MW.", contents)
        self.assertNotIn("Unrelated filler " * 40, contents)
        self.assertLessEqual(result.used_characters, 180)
        self.assertTrue(any(item.selected and item.history_index == 0
                            for item in result.selection_trace))

    def test_balanced_selection_skips_oversized_turn_and_continues(self):
        history = [
            ContextMessage("user", "Earlier relevant detail."),
            ContextMessage("assistant", "x" * 500),
            ContextMessage("user", "Latest short detail."),
        ]
        result = assemble_context(
            "Earlier relevant detail.",
            history=history,
            max_characters=130,
            history_strategy="balanced",
        )
        contents = [item.content for item in result.messages]
        self.assertIn("Earlier relevant detail.", contents)
        self.assertNotIn("x" * 500, contents)
        self.assertLessEqual(result.used_characters, 130)

    def test_recent_strategy_preserves_legacy_contiguous_window(self):
        history = [
            ContextMessage("user", "older short turn"),
            ContextMessage("assistant", "middle " * 60),
            ContextMessage("user", "latest short turn"),
        ]
        result = assemble_context("follow up", history=history, max_characters=100)
        contents = [item.content for item in result.messages]
        self.assertIn("latest short turn", contents)
        self.assertNotIn("older short turn", contents)

    def test_trace_reports_omissions_and_selection(self):
        result = assemble_context(
            "solar project",
            history=[
                ContextMessage("user", "solar project plan"),
                ContextMessage("assistant", "unrelated music discussion"),
            ],
            max_characters=300,
            history_strategy="balanced",
        )
        self.assertEqual(len(result.selection_trace), 2)
        self.assertTrue(any(item.selected for item in result.selection_trace))
        self.assertEqual(result.omitted_history, 0)

    def test_invalid_history_strategy_rejected(self):
        with self.assertRaisesRegex(ValueError, "history_strategy"):
            assemble_context("hello", history_strategy="random")

    def test_runtime_uses_balanced_context_by_default(self):
        runtime = CognitiveRuntime()
        result = runtime.process(
            "What about solar capacity?",
            history=[
                ContextMessage("user", "Solar project capacity target is five MW."),
                ContextMessage("assistant", "Unrelated filler " * 40),
                ContextMessage("user", "We were also discussing music."),
            ],
        )
        self.assertTrue(any(
            item.content.startswith("Solar project capacity")
            for item in result.context.messages
        ))
        self.assertTrue(result.context.selection_trace)

    def test_runtime_can_select_recent_context_explicitly(self):
        runtime = CognitiveRuntime(history_strategy="recent")
        result = runtime.process(
            "Follow up",
            history=[ContextMessage("user", "Earlier"), ContextMessage("user", "Latest")],
        )
        self.assertEqual(
            [m.content for m in result.context.messages if m.source == "conversation"],
            ["Earlier", "Latest"],
        )

    def test_resolved_reference_expands_persistent_memory_retrieval(self):
        import tempfile
        from pathlib import Path
        from .memory import MemoryStore

        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memories.sqlite3")
            saved = store.add("The solar project capacity target is five MW.", importance=5)
            runtime = CognitiveRuntime(memory_store=store)
            result = runtime.process(
                "Tell me more about it.",
                history=[ContextMessage("user", "We were discussing the solar project capacity target.")],
            )
            self.assertTrue(any(
                match.memory.memory_id == saved.memory_id
                for match in result.retrieved_memories
            ))


if __name__ == "__main__":
    unittest.main()
