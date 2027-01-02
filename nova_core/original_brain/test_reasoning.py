"""Tests for transparent evidence analysis."""
import unittest

from .reasoning import ReasoningEngine, ReasoningEvidence


class ReasoningEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = ReasoningEngine()

    def test_relevance_threshold_rejects_boolean_non_numeric_and_non_finite_values(self):
        for value in (True, False, "0.2", float("nan"), float("inf"), -0.1, 1.1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ReasoningEngine(minimum_relevance=value)

    def test_ranks_relevant_evidence_and_preserves_source(self):
        evidence = [
            ReasoningEvidence(
                "NOVA supports Hindi and English", "approved knowledge", 0.95,
                "NOVA", "supports languages", "Hindi and English",
            ),
            ReasoningEvidence("A bicycle has two wheels", "unrelated source"),
        ]
        result = self.engine.analyze("Which languages does NOVA support?", evidence)
        self.assertEqual(result.status, "supported")
        self.assertEqual(len(result.evidence), 1)
        self.assertEqual(result.evidence[0].evidence.source, "approved knowledge")
        self.assertEqual(result.evidence[0].evidence.evidence_type, "provided")
        self.assertTrue(any("matched" in step for step in result.reasoning_steps))
        self.assertTrue(any("confidence" in step for step in result.reasoning_steps))

    def test_flags_conflicting_structured_values(self):
        evidence = [
            ReasoningEvidence("NOVA language Hindi", "source A", 0.8, "NOVA", "language", "Hindi"),
            ReasoningEvidence("NOVA language English", "source B", 0.7, "NOVA", "language", "English"),
        ]
        result = self.engine.analyze("What language does NOVA use?", evidence)
        self.assertEqual(result.status, "conflicting")
        self.assertEqual(len(result.conflicts), 1)

    def test_reasoning_trace_marks_uncovered_question_terms(self):
        result = self.engine.analyze(
            "What is NOVA server region?",
            [ReasoningEvidence("NOVA server uses a private instance", "memory store",
                               evidence_type="memory")],
        )
        self.assertEqual(result.status, "supported")
        self.assertTrue(any("without evidence matches" in step
                            for step in result.reasoning_steps))
        self.assertEqual(result.evidence[0].evidence.evidence_type, "memory")

    def test_invalid_evidence_type_is_rejected(self):
        with self.assertRaises(ValueError):
            ReasoningEvidence("fact", "source", evidence_type="guess")

    def test_insufficient_evidence_is_explicit(self):
        result = self.engine.analyze("What is NOVA's current server region?", [])
        self.assertEqual(result.status, "insufficient")
        self.assertIn("source", result.suggested_next_step)

    def test_irrelevant_evidence_is_not_used(self):
        evidence = [ReasoningEvidence("A bicycle has two wheels", "general reference")]
        result = self.engine.analyze("What is NOVA's server region?", evidence)
        self.assertEqual(result.status, "insufficient")
        self.assertEqual(result.evidence, ())

    def test_invalid_evidence_and_question_are_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.analyze("!!!", [])
        with self.assertRaises(ValueError):
            ReasoningEvidence("fact", "source", 1.5)
        with self.assertRaises(TypeError):
            self.engine.analyze("NOVA server", ["raw string"])


if __name__ == "__main__":
    unittest.main()
