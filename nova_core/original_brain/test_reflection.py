"""Tests for evidence-bounded answer reflection."""
import unittest

from .reasoning import ReasoningAssessment, ReasoningEngine, ReasoningEvidence
from .reflection import SelfReflection


class SelfReflectionTests(unittest.TestCase):
    def setUp(self):
        self.engine = ReasoningEngine()
        self.reflector = SelfReflection()

    def assessment(self, evidence):
        return self.engine.analyze("What languages does NOVA support?", evidence)

    def test_grounded_answer_preserves_sources(self):
        assessment = self.assessment([
            ReasoningEvidence(
                "NOVA supports Hindi and English", "approved project record",
                0.95, "NOVA", "supports languages", "Hindi and English",
                evidence_type="knowledge",
            )
        ])
        result = self.reflector.evaluate(
            "NOVA supports Hindi and English.", assessment
        )
        self.assertEqual(result.status, "grounded")
        self.assertEqual(result.evidence_sources, ("approved project record",))
        self.assertEqual(result.unsupported_terms, ())

    def test_unsupported_detail_requires_review(self):
        assessment = self.assessment([
            ReasoningEvidence("NOVA supports Hindi and English", "memory")
        ])
        result = self.reflector.evaluate(
            "NOVA supports Hindi English and French.", assessment
        )
        self.assertEqual(result.status, "needs_review")
        self.assertIn("french", result.unsupported_terms)

    def test_conflicts_override_coverage(self):
        assessment = self.engine.analyze("What language NOVA supports?", [
            ReasoningEvidence("NOVA supports Hindi", "source A", 0.8,
                             "NOVA", "supports", "Hindi"),
            ReasoningEvidence("NOVA supports English", "source B", 0.7,
                             "NOVA", "supports", "English"),
        ])
        result = self.reflector.evaluate("NOVA supports Hindi.", assessment)
        self.assertEqual(result.status, "conflicted")

    def test_no_evidence_is_insufficient(self):
        assessment = self.assessment([])
        result = self.reflector.evaluate("NOVA supports Hindi.", assessment)
        self.assertEqual(result.status, "insufficient")

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            SelfReflection(minimum_answer_coverage=1.1)
        with self.assertRaises(ValueError):
            self.reflector.evaluate("", self.assessment([]))
        with self.assertRaises(TypeError):
            self.reflector.evaluate("Answer", "not an assessment")


if __name__ == "__main__":
    unittest.main()
