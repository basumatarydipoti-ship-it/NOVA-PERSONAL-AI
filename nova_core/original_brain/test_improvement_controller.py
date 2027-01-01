"""Tests for the advisory improvement controller."""
import unittest

from .curriculum_plan import CurriculumStageProposal, CurriculumTrainingPlan
from .improvement_controller import recommend_next_improvement


def proposal(stage="reasoning", priority="high"):
    return CurriculumStageProposal(
        stage=stage, priority=priority, observation_count=3, average_rating=2.0,
        reasons=("Repeated verified weakness.",),
        data_collection_task="Collect reviewed examples.",
        evaluation_task="Evaluate on held-out examples.",
    )


class ImprovementControllerTests(unittest.TestCase):
    def test_selects_first_curriculum_proposal_without_experiments(self):
        plan = CurriculumTrainingPlan(proposals=(proposal("language"), proposal("reasoning")))
        result = recommend_next_improvement(plan)
        self.assertEqual(result.action, "collect_approved_data")
        self.assertEqual(result.target_stage, "language")
        self.assertTrue(result.requires_human_approval)

    def test_regression_takes_precedence(self):
        plan = CurriculumTrainingPlan(proposals=(proposal(),))
        result = recommend_next_improvement(plan, [{"outcome": "regressed"}])
        self.assertEqual(result.action, "investigate_regression")
        self.assertEqual(result.priority, "high")

    def test_unchanged_result_recommends_refinement(self):
        result = recommend_next_improvement(
            CurriculumTrainingPlan(proposals=()), [{"outcome": "unchanged"}]
        )
        self.assertEqual(result.action, "refine_experiment")

    def test_improvement_recommends_broader_validation(self):
        result = recommend_next_improvement(
            CurriculumTrainingPlan(proposals=()), [{"outcome": "improved"}]
        )
        self.assertEqual(result.action, "validate_improvement")
        self.assertIn("separate approved benchmarks", result.next_step)

    def test_no_data_recommends_verified_feedback(self):
        result = recommend_next_improvement(CurriculumTrainingPlan(proposals=()))
        self.assertEqual(result.action, "collect_verified_feedback")

    def test_rejects_invalid_comparison_outcome(self):
        with self.assertRaises(ValueError):
            recommend_next_improvement(
                CurriculumTrainingPlan(proposals=()), [{"outcome": "maybe"}]
            )

    def test_rejects_wrong_plan_type(self):
        with self.assertRaises(TypeError):
            recommend_next_improvement(None)


if __name__ == "__main__":
    unittest.main()
