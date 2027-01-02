import unittest

from .remediation_planner import build_remediation_plan


class RemediationPlannerTests(unittest.TestCase):
    def test_failures_and_ungraded_items_get_different_actions(self):
        results = [
            {"task_id": "m1", "domain": "math", "language": "en",
             "grading_mode": "numeric_tolerance", "passed": False, "score": 0.0},
            {"task_id": "s1", "domain": "science", "language": "hi",
             "grading_mode": "semantic_rubric", "passed": None, "score": None},
            {"task_id": "c1", "domain": "coding", "language": "en",
             "grading_mode": "python_execution", "passed": True, "score": 1.0},
        ]
        plan = build_remediation_plan(results)
        self.assertEqual(plan["mechanical_failures"], 1)
        self.assertEqual(plan["ungraded_tasks"], 1)
        actions = {item["task_id"]: item for item in plan["recommended_actions"]}
        self.assertEqual(actions["m1"]["priority"], "high")
        self.assertEqual(actions["s1"]["priority"], "review")
        self.assertIn("not failures", actions["s1"]["recommended_next_step"])
        self.assertNotIn("c1", actions)
        self.assertFalse(plan["training_started"])
        self.assertFalse(plan["evaluation_data_modified"])

    def test_groups_failure_patterns_by_domain_and_mode(self):
        results = [
            {"task_id": "a", "domain": "coding", "language": "en",
             "grading_mode": "python_execution", "passed": False},
            {"task_id": "b", "domain": "coding", "language": "hi",
             "grading_mode": "python_execution", "passed": False},
            {"task_id": "c", "domain": "math", "language": "en",
             "grading_mode": "numeric_tolerance", "passed": False},
        ]
        plan = build_remediation_plan(results)
        self.assertEqual(plan["failure_counts_by_grading_mode"]["python_execution"], 2)
        self.assertEqual(plan["domain_summary"]["coding"]["mechanical_failures"], 2)

    def test_limits_action_count_and_validates_arguments(self):
        rows = [
            {"task_id": str(i), "domain": "math", "language": "en",
             "grading_mode": "exact_match", "passed": False}
            for i in range(3)
        ]
        plan = build_remediation_plan(rows, max_items=2)
        self.assertEqual(len(plan["recommended_actions"]), 2)
        self.assertTrue(plan["truncated"])
        with self.assertRaises(ValueError):
            build_remediation_plan(rows, max_items=0)
        with self.assertRaises(ValueError):
            build_remediation_plan(["bad"])

    def test_empty_results_are_safe(self):
        plan = build_remediation_plan([])
        self.assertEqual(plan["task_count"], 0)
        self.assertEqual(plan["recommended_actions"], [])


if __name__ == "__main__":
    unittest.main()
