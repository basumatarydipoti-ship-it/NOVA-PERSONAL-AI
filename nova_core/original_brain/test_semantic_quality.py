import unittest

from .semantic_quality import (
    RetrievalCandidate, RetrievalPolicy, rank_retrieval_candidates,
    calibration_report, bootstrap_mean_interval,
)


class SemanticQualityTests(unittest.TestCase):
    def candidates(self):
        return [
            RetrievalCandidate("a", "solar panel installation finance", 0.9, 0.8, "solar"),
            RetrievalCandidate("b", "solar panel installation finance", 0.7, 0.9, "solar"),
            RetrievalCandidate("c", "logistics warehouse leasing", 0.5, 0.7, "logistics"),
            RetrievalCandidate("d", "archived solar memory", 1.0, 1.0, "solar", False),
        ]

    def test_weighted_ranking_is_deterministic(self):
        result = rank_retrieval_candidates("solar", self.candidates())
        self.assertTrue(result.accepted)
        self.assertEqual(result.results[0].candidate.memory_id, "a")
        self.assertEqual(result, rank_retrieval_candidates("solar", self.candidates()))

    def test_duplicate_text_is_suppressed_and_best_record_wins(self):
        result = rank_retrieval_candidates("solar", self.candidates())
        self.assertEqual(result.duplicate_count, 1)
        self.assertEqual(len(result.results), 2)
        self.assertEqual(result.results[0].candidate.memory_id, "a")

    def test_inactive_candidates_are_excluded(self):
        result = rank_retrieval_candidates("solar", self.candidates())
        self.assertEqual(result.inactive_count, 1)
        self.assertNotIn("d", [row.candidate.memory_id for row in result.results])

    def test_group_limit_is_enforced(self):
        result = rank_retrieval_candidates("solar", self.candidates(),
                                           RetrievalPolicy(max_per_group=1))
        self.assertEqual(len(result.results), 2)
        self.assertEqual(len({row.candidate.group for row in result.results}), 2)

    def test_low_score_abstains(self):
        result = rank_retrieval_candidates("unknown", [
            RetrievalCandidate("x", "unrelated", -0.9, 0.0)
        ], RetrievalPolicy(minimum_score=0.8))
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "below_minimum_score")

    def test_ambiguous_top_rank_abstains(self):
        result = rank_retrieval_candidates("query", [
            RetrievalCandidate("x", "first item", 0.5),
            RetrievalCandidate("y", "second item", 0.5),
        ], RetrievalPolicy(minimum_margin=0.1))
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "ambiguous_top_rank")

    def test_no_active_candidates_abstains(self):
        result = rank_retrieval_candidates("query", [
            RetrievalCandidate("x", "inactive item", 0.9, active=False)
        ])
        self.assertEqual(result.reason, "no_active_candidates")

    def test_trace_contains_decision_inputs(self):
        result = rank_retrieval_candidates("solar", self.candidates())
        self.assertTrue(any(item.startswith("weights=") for item in result.trace))
        self.assertTrue(any(item.startswith("deduplicated=") for item in result.trace))

    def test_policy_rejects_bad_weights_and_limits(self):
        with self.assertRaises(ValueError):
            RetrievalPolicy(semantic_weight=0.8, lexical_weight=0.8)
        with self.assertRaises(ValueError):
            RetrievalPolicy(max_results=True)
        with self.assertRaises(ValueError):
            RetrievalPolicy(diversity_lambda=float("nan"))

    def test_candidate_rejects_invalid_scores_and_identity(self):
        with self.assertRaises(ValueError):
            RetrievalCandidate("", "text", 0.2)
        with self.assertRaises(ValueError):
            RetrievalCandidate("x", "text", float("nan"))

    def test_calibration_report_returns_brier_and_ece(self):
        report = calibration_report([0.9, 0.1, 0.8, 0.2], [True, False, True, False], bins=5)
        self.assertAlmostEqual(report["brier_score"], 0.025)
        self.assertAlmostEqual(report["expected_calibration_error"], 0.15)
        self.assertEqual(report["count"], 4)

    def test_calibration_validates_labels_probabilities_and_bins(self):
        with self.assertRaises(ValueError):
            calibration_report([0.2], [1])
        with self.assertRaises(ValueError):
            calibration_report([1.2], [True])
        with self.assertRaises(ValueError):
            calibration_report([0.2], [True], bins=0)

    def test_bootstrap_is_deterministic_and_contains_mean(self):
        first = bootstrap_mean_interval([1, 2, 3, 4], samples=500, seed=9)
        second = bootstrap_mean_interval([1, 2, 3, 4], samples=500, seed=9)
        self.assertEqual(first, second)
        self.assertLessEqual(first["lower"], first["mean"])
        self.assertGreaterEqual(first["upper"], first["mean"])

    def test_bootstrap_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            bootstrap_mean_interval([])
        with self.assertRaises(ValueError):
            bootstrap_mean_interval([1, 2], samples=10)
        with self.assertRaises(ValueError):
            bootstrap_mean_interval([1], confidence=1.0)


if __name__ == "__main__":
    unittest.main()
