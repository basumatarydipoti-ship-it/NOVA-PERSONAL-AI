"""End-to-end tests for verified-feedback autonomous study planning."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .performance import PerformanceEvaluator, PerformanceObservation
from .study_cycle import build_study_cycle


class FakeDiscovery:
    def __init__(self):
        self.calls = []

    def search(self, query, *, language=None, limit=10):
        self.calls.append((query, language, limit))
        return [SimpleNamespace(
            title=f"{language} resource for {query}",
            resource_url=f"https://oersi.org/resource/{language}",
            description="Candidate metadata only.",
            language=language,
            license_name="CC BY 4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            provider="Test provider",
            record_id=f"{language}-1",
        )]


class StudyCycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.evaluator = PerformanceEvaluator(Path(self.temp.name) / "feedback.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def add(self, category, rating, weakness=""):
        self.evaluator.record(PerformanceObservation(
            category=category, rating=rating, verified=True, weakness=weakness
        ))

    def test_verified_weakness_creates_bilingual_study_plan(self):
        self.add("reasoning", 2, "multi-step comparison")
        self.add("reasoning", 3, "multi-step comparison")
        discovery = FakeDiscovery()
        destination = Path(self.temp.name) / "plans" / "next.json"
        plan = build_study_cycle(
            self.evaluator, discovery=discovery, destination=destination
        )
        self.assertEqual(plan["status"], "plan_created")
        self.assertEqual(plan["diagnosis"][0]["stage"], "reasoning")
        self.assertEqual(len(plan["objectives"]), 1)
        self.assertEqual({call[1] for call in discovery.calls}, {"hi", "en"})
        self.assertTrue(destination.is_file())
        self.assertFalse(plan["training_started"])
        self.assertFalse(plan["model_promoted"])
        self.assertFalse(plan["production_changed"])

    def test_no_verified_evidence_does_not_invent_a_learning_gap(self):
        discovery = FakeDiscovery()
        plan = build_study_cycle(self.evaluator, discovery=discovery)
        self.assertEqual(plan["status"], "insufficient_evidence")
        self.assertEqual(discovery.calls, [])
        self.assertEqual(plan["objectives"], [])

    def test_unverified_feedback_cannot_enter_cycle(self):
        with self.assertRaises(ValueError):
            self.evaluator.record(PerformanceObservation(
                category="reasoning", rating=1, verified=False,
                weakness="multi-step reasoning",
            ))


if __name__ == "__main__":
    unittest.main()
