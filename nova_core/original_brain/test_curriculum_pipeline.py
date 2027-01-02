"""Tests for sequential curriculum training and checkpoint continuation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .curriculum_pipeline import run_curriculum_pipeline
from .model import ModelConfig
from .training import TrainingConfig


class CurriculumPipelineTests(unittest.TestCase):
    def test_stages_continue_checkpoint_and_register_without_promoting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            rows = [
                {
                    "text": ("NOVA learns basic Hindi and English words. नमस्ते. " * 4),
                    "stage": "language",
                    "approved_for_training": True,
                    "source_title": "Language source",
                    "source_url": "https://example.org/language",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "train",
                },
                {
                    "text": ("NOVA follows a multi step instruction carefully. " * 4),
                    "stage": "instructions",
                    "approved_for_training": True,
                    "source_title": "Instruction source",
                    "source_url": "https://example.org/instructions",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "train",
                },
                {
                    "text": ("Held out language examples measure next token prediction. " * 4),
                    "stage": "language",
                    "approved_for_training": True,
                    "source_title": "Language evaluation source",
                    "source_url": "https://example.org/language-evaluation",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "eval",
                },
                {
                    "text": ("Held out instruction examples measure careful responses. " * 4),
                    "stage": "instructions",
                    "approved_for_training": True,
                    "source_title": "Instruction evaluation source",
                    "source_url": "https://example.org/instruction-evaluation",
                    "license": "CC0-1.0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "split": "eval",
                },
            ]
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            result = run_curriculum_pipeline(
                corpus,
                root / "candidate.pt",
                root / "registry.json",
                model_config=ModelConfig(max_sequence_length=16, width=16, layers=1, heads=2),
                training_config=TrainingConfig(epochs=1, batch_size=2, learning_rate=1e-3),
                max_regression=10.0,
            )
            trained = [stage for stage in result["stages"] if not stage["skipped"]]
            self.assertEqual([stage["stage"] for stage in trained], ["language", "instructions"])
            self.assertGreater(trained[0]["training"]["steps"], 0)
            self.assertGreater(trained[1]["training"]["steps"], 0)
            self.assertEqual(trained[0]["rehearsal"]["replay_records"], 0)
            self.assertGreater(trained[1]["rehearsal"]["replay_records"], 0)
            self.assertIn("language", trained[1]["rehearsal"]["replay_by_stage"])
            self.assertTrue(trained[0]["accepted"])
            self.assertTrue(trained[1]["accepted"])
            self.assertIn("language", trained[1]["retention_evaluation"])
            self.assertIn("instructions", trained[1]["retention_evaluation"])
            self.assertFalse(result["promoted"])
            self.assertTrue((root / "candidate.pt").is_file())

    def test_unassigned_training_record_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            base = {
                "text": "An approved but unassigned training record.",
                "approved_for_training": True,
                "source_title": "Source",
                "source_url": "https://example.org/train",
                "license": "CC0-1.0",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "split": "train",
            }
            evaluation = dict(
                base, text="Held out evaluation record.",
                source_url="https://example.org/eval", split="eval"
            )
            corpus.write_text(
                json.dumps(base) + "\n" + json.dumps(evaluation) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "valid curriculum stage"):
                run_curriculum_pipeline(
                    corpus, root / "candidate.pt", root / "registry.json"
                )


if __name__ == "__main__":
    unittest.main()
