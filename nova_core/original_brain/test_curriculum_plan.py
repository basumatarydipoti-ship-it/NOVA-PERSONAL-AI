"""Tests for approval-gated curriculum training plans."""
import json
import tempfile
import unittest
from pathlib import Path

from .curriculum_plan import build_curriculum_training_plan
from .performance import PerformanceEvaluator, PerformanceObservation


class CurriculumPlanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.evaluator = PerformanceEvaluator(Path(self.temp.name) / "performance.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def add(self, category, rating, weakness=""):
        self.evaluator.record(PerformanceObservation(
            category=category, rating=rating, verified=True, weakness=weakness
        ))

    def test_builds_reviewable_plan_for_recommended_stage(self):
        self.add("reasoning", 2)
        self.add("reasoning", 3)
        plan = build_curriculum_training_plan(self.evaluator)
        self.assertEqual(len(plan.proposals), 1)
        proposal = plan.proposals[0]
        self.assertEqual(proposal.stage, "reasoning")
        self.assertIn("worked examples", proposal.data_collection_task)
        self.assertIn("held-out", proposal.evaluation_task)

    def test_plan_is_proposal_only_and_json_serializable(self):
        self.add("knowledge", 2)
        self.add("knowledge", 2)
        before = self.evaluator.list()
        plan = build_curriculum_training_plan(self.evaluator)
        data = plan.to_dict()
        json.dumps(data)
        self.assertTrue(data["approval_required"])
        self.assertFalse(data["execution_started"])
        self.assertFalse(data["corpus_modified"])
        self.assertFalse(data["training_started"])
        self.assertFalse(data["deployment_started"])
        self.assertEqual(self.evaluator.list(), before)

    def test_plan_follows_curriculum_stage_order(self):
        self.add("reasoning", 2)
        self.add("reasoning", 2)
        self.add("language", 2)
        self.add("language", 2)
        self.add("knowledge", 2)
        self.add("knowledge", 2)
        plan = build_curriculum_training_plan(self.evaluator)
        self.assertEqual(
            [item.stage for item in plan.proposals],
            ["language", "knowledge", "reasoning"],
        )

    def test_no_recommendations_produces_empty_plan(self):
        self.add("unmapped", 5)
        plan = build_curriculum_training_plan(self.evaluator)
        self.assertEqual(plan.proposals, ())
        self.assertTrue(plan.approval_required)
        self.assertFalse(plan.training_started)


if __name__ == "__main__":
    unittest.main()
