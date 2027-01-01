"""Tests for the cross-benchmark candidate validation gate."""
import tempfile
import unittest
from pathlib import Path

from .candidate_validation import validate_candidate_across_benchmarks
from .experiment_tracker import ExperimentTracker


class CandidateValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.tracker = ExperimentTracker(root / "tracker.sqlite3")
        self.data = {}
        self.checkpoints = {}
        for name in ("language", "conversation", "knowledge", "instructions", "reasoning"):
            data = root / f"{name}.jsonl"
            data.write_text(f"held-out-{name}", encoding="utf-8")
            baseline = root / f"{name}-baseline.pt"
            candidate = root / f"{name}-candidate.pt"
            baseline.write_bytes(f"baseline-{name}".encode())
            candidate.write_bytes(f"candidate-{name}".encode())
            self.data[name] = data
            self.checkpoints[name] = (baseline, candidate)

    def tearDown(self):
        self.temp.cleanup()

    def pair(self, name, baseline_loss=2.0, candidate_loss=1.8):
        baseline, candidate = self.checkpoints[name]
        first = self.tracker.record_evaluation(
            label=f"{name} baseline", checkpoint_path=baseline,
            dataset_path=self.data[name],
            metrics={"examples": 2, "tokens": 20, "loss": baseline_loss,
                     "perplexity": 7.4},
        )
        second = self.tracker.record_evaluation(
            label=f"{name} candidate", checkpoint_path=candidate,
            dataset_path=self.data[name],
            metrics={"examples": 2, "tokens": 20, "loss": candidate_loss,
                     "perplexity": 6.0},
        )
        return first["evaluation_id"], second["evaluation_id"]

    def test_all_five_improved_benchmarks_pass_for_human_review(self):
        pairs = {name: self.pair(name) for name in self.checkpoints}
        result = validate_candidate_across_benchmarks(self.tracker, pairs)
        self.assertTrue(result.passed)
        self.assertTrue(result.eligible_for_human_review)
        self.assertEqual(len(result.results), 5)

    def test_missing_benchmark_fails_closed(self):
        pairs = {name: self.pair(name) for name in ("language", "conversation")}
        result = validate_candidate_across_benchmarks(self.tracker, pairs)
        self.assertFalse(result.passed)
        self.assertEqual(result.missing_benchmarks, ("knowledge", "instructions", "reasoning"))

    def test_regression_in_one_benchmark_blocks_candidate(self):
        pairs = {name: self.pair(name) for name in self.checkpoints}
        pairs["reasoning"] = self.pair("reasoning", 2.0, 2.2)
        result = validate_candidate_across_benchmarks(self.tracker, pairs)
        self.assertFalse(result.passed)
        self.assertEqual(result.failed_benchmarks, ("reasoning",))

    def test_small_regression_within_explicit_tolerance_is_reported(self):
        pairs = {name: self.pair(name) for name in self.checkpoints}
        pairs["knowledge"] = self.pair("knowledge", 2.0, 2.05)
        result = validate_candidate_across_benchmarks(
            self.tracker, pairs, max_regression=0.1
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.results[2].outcome, "regressed")

    def test_validation_can_be_repeated_without_duplicate_tracker_writes(self):
        pairs = {name: self.pair(name) for name in self.checkpoints}
        first = validate_candidate_across_benchmarks(self.tracker, pairs)
        second = validate_candidate_across_benchmarks(self.tracker, pairs)
        self.assertEqual(first, second)
        self.assertEqual(len(self.tracker.comparisons()), 0)

    def test_non_finite_regression_tolerance_is_rejected(self):
        pairs = {name: self.pair(name) for name in self.checkpoints}
        with self.assertRaises(ValueError):
            validate_candidate_across_benchmarks(self.tracker, pairs, max_regression=float("nan"))

    def test_tracker_rejects_different_dataset_within_pair(self):
        first = self.pair("language")
        baseline, candidate = self.checkpoints["conversation"]
        different = self.data["conversation"]
        record = self.tracker.record_evaluation(
            label="wrong dataset", checkpoint_path=candidate, dataset_path=different,
            metrics={"examples": 2, "tokens": 20, "loss": 1.0, "perplexity": 2.7},
        )
        with self.assertRaises(ValueError):
            validate_candidate_across_benchmarks(
                self.tracker, {"language": (first[0], record["evaluation_id"])},
                required_benchmarks=("language",),
            )


if __name__ == "__main__":
    unittest.main()
