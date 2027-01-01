"""Tests for approval-gated controlled training experiments."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .controlled_experiment import run_controlled_experiment


class ControlledExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.dataset = root / "corpus.jsonl"
        rows = [
            {"text": "Approved training example for NOVA.", "source_title": "Source A",
             "source_url": "https://example.org/a", "license": "CC-BY-4.0",
             "license_url": "https://example.org/license", "approved_for_training": True,
             "split": "train"},
            {"text": "Held out evaluation example for NOVA.", "source_title": "Source B",
             "source_url": "https://example.net/b", "license": "CC-BY-4.0",
             "license_url": "https://example.net/license", "approved_for_training": True,
             "split": "eval"},
        ]
        self.dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.baseline = root / "baseline.pt"
        self.baseline.write_bytes(b"baseline")
        self.candidate = root / "candidate.pt"
        self.tracker = root / "experiments.sqlite3"

    def tearDown(self):
        self.temp.cleanup()

    def test_requires_explicit_approval_before_work(self):
        with self.assertRaises(PermissionError):
            run_controlled_experiment(
                self.dataset, self.baseline, self.candidate, self.tracker, label="trial"
            )
        self.assertFalse(self.candidate.exists())
        self.assertFalse(self.tracker.exists())

    def test_trains_candidate_and_records_same_dataset_comparison(self):
        def fake_train(dataset, checkpoint, **kwargs):
            Path(checkpoint).write_bytes(b"candidate")
            self.assertEqual(Path(kwargs["initial_checkpoint_path"]), self.baseline)
            return {"steps": 1}

        evaluations = iter([
            {"examples": 1, "tokens": 10, "loss": 2.0, "perplexity": 7.39},
            {"examples": 1, "tokens": 10, "loss": 1.8, "perplexity": 6.05},
        ])
        config = {"vocab_size": 260, "max_sequence_length": 32, "width": 16,
                  "layers": 1, "heads": 2, "dropout": 0.0}
        with patch("nova_core.original_brain.controlled_experiment.torch.load",
                   return_value={"config": config, "tokenizer": {"format": "byte"}}), \
             patch("nova_core.original_brain.controlled_experiment.tokenizer_from_dict") as tokenizer, \
             patch("nova_core.original_brain.controlled_experiment.evaluate_checkpoint",
                   side_effect=lambda *args, **kwargs: next(evaluations)), \
             patch("nova_core.original_brain.controlled_experiment.train_model",
                   side_effect=fake_train):
            tokenizer.return_value.vocab_size = 260
            result = run_controlled_experiment(
                self.dataset, self.baseline, self.candidate, self.tracker,
                label="reasoning-stage", approved=True,
            )
        self.assertEqual(result["comparison"]["outcome"], "improved")
        self.assertFalse(result["promoted"])
        self.assertFalse(result["deployed"])

    def test_refuses_to_overwrite_candidate(self):
        self.candidate.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            run_controlled_experiment(
                self.dataset, self.baseline, self.candidate, self.tracker,
                label="trial", approved=True,
            )


if __name__ == "__main__":
    unittest.main()
