"""Tests for the validated end-to-end research training pipeline."""
import json
import tempfile
import unittest
from pathlib import Path

from .model import ModelConfig
from .pipeline import run_training_pipeline
from .training import TrainingConfig


class TrainingPipelineTests(unittest.TestCase):
    def test_pipeline_validates_trains_evaluates_and_registers_without_promoting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            rows = [
                {
                    "text": ("NOVA learns reviewed English and Hindi language examples. " * 4),
                    "approved_for_training": True,
                    "source_title": "Original training text",
                    "source_url": "https://example.org/train",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "train",
                },
                {
                    "text": ("Held out evaluation text checks language modelling. " * 4),
                    "approved_for_training": True,
                    "source_title": "Original evaluation text",
                    "source_url": "https://example.org/eval",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "eval",
                },
            ]
            corpus.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            result = run_training_pipeline(
                corpus,
                root / "nova.pt",
                root / "registry.json",
                model_config=ModelConfig(max_sequence_length=16, width=16, layers=1, heads=2),
                training_config=TrainingConfig(epochs=1, batch_size=2, learning_rate=1e-3),
            )
            self.assertTrue((root / "nova.pt").is_file())
            self.assertGreater(result["evaluation"]["tokens"], 0)
            self.assertIsNotNone(result["registered_model"]["model_id"])
            self.assertFalse(result["promoted"])

    def test_pipeline_rejects_invalid_corpus_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "bad.jsonl"
            corpus.write_text('{"text":"unreviewed","approved_for_training":false}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corpus validation failed"):
                run_training_pipeline(corpus, root / "nova.pt", root / "registry.json")


if __name__ == "__main__":
    unittest.main()
