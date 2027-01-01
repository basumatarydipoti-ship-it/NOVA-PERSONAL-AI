"""Tests for held-out experiment tracking."""
import tempfile
import unittest
from pathlib import Path

from .experiment_tracker import ExperimentTracker


class ExperimentTrackerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.db = root / "experiments.sqlite3"
        self.dataset = root / "eval.jsonl"
        self.dataset.write_text('{"text":"held out example"}\n', encoding="utf-8")
        self.base = root / "baseline.pt"
        self.candidate = root / "candidate.pt"
        self.base.write_bytes(b"baseline checkpoint")
        self.candidate.write_bytes(b"candidate checkpoint")
        self.tracker = ExperimentTracker(self.db)
        self.metrics = {"examples": 4, "tokens": 40, "loss": 2.0, "perplexity": 7.39}

    def tearDown(self):
        self.temp.cleanup()

    def record(self, label, checkpoint, loss):
        metrics = dict(self.metrics, loss=loss)
        return self.tracker.record_evaluation(
            label=label, checkpoint_path=checkpoint,
            dataset_path=self.dataset, metrics=metrics,
        )

    def test_records_and_compares_same_held_out_dataset(self):
        baseline = self.record("baseline", self.base, 2.0)
        candidate = self.record("candidate", self.candidate, 1.8)
        result = self.tracker.compare(baseline["evaluation_id"], candidate["evaluation_id"])
        self.assertEqual(result["outcome"], "improved")
        self.assertLess(result["loss_delta"], 0)
        self.assertEqual(len(self.tracker.comparisons()), 1)

    def test_rejects_different_evaluation_dataset(self):
        baseline = self.record("baseline", self.base, 2.0)
        other = Path(self.temp.name) / "other.jsonl"
        other.write_text('{"text":"different held out set"}\n', encoding="utf-8")
        candidate = self.tracker.record_evaluation(
            label="candidate", checkpoint_path=self.candidate,
            dataset_path=other, metrics=self.metrics,
        )
        with self.assertRaisesRegex(ValueError, "same held-out dataset"):
            self.tracker.compare(baseline["evaluation_id"], candidate["evaluation_id"])

    def test_rejects_invalid_metrics(self):
        with self.assertRaises(ValueError):
            self.tracker.record_evaluation(
                label="bad", checkpoint_path=self.base, dataset_path=self.dataset,
                metrics=dict(self.metrics, loss=float("nan")),
            )

    def test_comparison_does_not_promote_or_deploy(self):
        baseline = self.record("baseline", self.base, 2.0)
        candidate = self.record("candidate", self.candidate, 2.1)
        result = self.tracker.compare(baseline["evaluation_id"], candidate["evaluation_id"])
        self.assertEqual(result["outcome"], "regressed")
        self.assertIn("no model was promoted", result["note"])
        self.assertEqual(len(self.tracker.list()), 2)

    def test_detects_unchanged_loss(self):
        baseline = self.record("baseline", self.base, 2.0)
        candidate = self.record("candidate", self.candidate, 2.0)
        result = self.tracker.compare(baseline["evaluation_id"], candidate["evaluation_id"])
        self.assertEqual(result["outcome"], "unchanged")


if __name__ == "__main__":
    unittest.main()
