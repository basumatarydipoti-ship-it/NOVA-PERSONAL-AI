import unittest

from .challenge_analytics import build_challenge_analytics


class ChallengeAnalyticsTests(unittest.TestCase):
    def test_separates_mechanical_and_semantic_scores_by_domain_language(self):
        results = [
            {"domain": "math", "language": "en", "grading_mode": "numeric_tolerance",
             "passed": True, "score": 1.0, "semantic_review": None},
            {"domain": "math", "language": "en", "grading_mode": "numeric_tolerance",
             "passed": False, "score": 0.0, "semantic_review": None},
            {"domain": "reasoning", "language": "hi", "grading_mode": "semantic_rubric",
             "passed": None, "score": 0.82,
             "semantic_review": {"score": 82, "review_status": "pending_owner_review"}},
            {"domain": "reasoning", "language": "hi", "grading_mode": "semantic_rubric",
             "passed": None, "score": None, "semantic_review": None},
        ]
        report = build_challenge_analytics(results)
        math = report["by_domain_language"]["math/en"]
        self.assertEqual(math["mechanically_scored"], 2)
        self.assertEqual(math["mechanical_pass_rate"], 0.5)
        self.assertIsNone(math["semantic_mean_score_0_to_100_pending_review"])
        reasoning = report["by_domain_language"]["reasoning/hi"]
        self.assertEqual(reasoning["mechanically_scored"], 0)
        self.assertIsNone(reasoning["mechanical_pass_rate"])
        self.assertEqual(reasoning["semantic_mean_score_0_to_100_pending_review"], 82.0)
        self.assertEqual(report["overall"]["task_count"], 4)

    def test_empty_results_are_safe(self):
        report = build_challenge_analytics([])
        self.assertEqual(report["overall"]["task_count"], 0)
        self.assertIsNone(report["overall"]["mechanical_pass_rate"])

    def test_rejects_malformed_result(self):
        with self.assertRaisesRegex(ValueError, "each result"):
            build_challenge_analytics(["bad"])


if __name__ == "__main__":
    unittest.main()
