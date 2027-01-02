"""End-to-end tests for NOVA's integrated original-brain composition."""
import tempfile
import unittest
from pathlib import Path

from .brain import IntegratedBrain
from .context import ContextMessage
from .experience import Experience, ExperienceKind


class FakeGenerator:
    def generate(self, prompt, **options):
        self.prompt = prompt
        return {"text": "NOVA is ready to help.", "generated_tokens": 5}


class IntegratedBrainTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.generator = FakeGenerator()
        self.brain = IntegratedBrain(self.generator, Path(self.temp.name) / "state")

    def tearDown(self):
        self.temp.cleanup()

    def test_one_response_path_integrates_memory_knowledge_and_history(self):
        self.brain.remember("The NOVA project uses Hindi and English.", category="project")
        fact = self.brain.add_knowledge(
            "NOVA", "supports languages", "Hindi and English",
            source="user-confirmed project note", confidence=0.95,
        )
        self.brain.review_knowledge(fact.fact_id, approve=True)
        result = self.brain.respond(
            "Which languages does NOVA support?",
            history=[ContextMessage("user", "We are discussing NOVA.")],
        )
        self.assertEqual(result.response, "NOVA is ready to help.")
        self.assertEqual(len(result.cognitive.retrieved_memories), 1)
        self.assertEqual(len(result.cognitive.retrieved_knowledge), 1)
        self.assertIn("[EVIDENCE STATUS]", self.generator.prompt)
        self.assertIn("Hindi and English", self.generator.prompt)

    def test_unreviewed_knowledge_is_not_retrieved(self):
        self.brain.add_knowledge(
            "NOVA", "supports languages", "unverified language",
            source="unreviewed note",
        )
        result = self.brain.respond("Which languages does NOVA support?")
        self.assertEqual(result.cognitive.retrieved_knowledge, ())

    def test_experience_requires_consent_and_review_before_recall(self):
        experience = Experience(
            kind=ExperienceKind.CORRECTION,
            summary="NOVA should preserve the user's exact Hindi-English wording.",
            source="user feedback",
            consent_for_training=True,
            explicit_correction=True,
        )
        item = self.brain.capture_experience(experience)
        self.assertEqual(item.status, "pending")
        self.assertEqual(self.brain.health().pending_experiences, 1)
        approved = self.brain.review_experience(
            experience.experience_id, approve=True, note="Reviewed by Master",
        )
        self.assertEqual(approved.status, "approved")
        self.assertEqual(self.brain.health().approved_experiences, 1)

    def test_experience_without_consent_cannot_be_approved(self):
        experience = Experience(
            kind=ExperienceKind.CONVERSATION,
            summary="A conversation about NOVA memory.",
            source="conversation",
        )
        self.brain.capture_experience(experience)
        with self.assertRaises(ValueError):
            self.brain.review_experience(experience.experience_id, approve=True)

    def test_verified_feedback_is_persisted_and_reported(self):
        self.brain.record_verified_outcome(
            category="conversation", rating=5, note="Accurate",
        )
        report = self.brain.performance_report("conversation")
        self.assertEqual(report.observation_count, 1)
        self.assertEqual(report.average_rating, 5.0)

    def test_state_survives_reopening(self):
        self.brain.remember("Persistent private project memory.")
        reopened = IntegratedBrain(self.generator, Path(self.temp.name) / "state")
        self.assertEqual(reopened.health().memory_records, 1)

    def test_health_does_not_claim_training_or_promotion(self):
        health = self.brain.health()
        self.assertEqual(health.status, "ready")
        self.assertFalse(health.training_during_conversation)
        self.assertFalse(health.automatic_model_promotion)


if __name__ == "__main__":
    unittest.main()
