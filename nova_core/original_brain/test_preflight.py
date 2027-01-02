"""Tests for reproducible neural-training preflight audits."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .model import ModelConfig
from .preflight import run_training_preflight


def _record(text: str, split: str, language: str) -> dict:
    return {
        "text": text,
        "source_title": "Test corpus fixture",
        "source_url": f"https://example.org/corpus/{split}-{language}",
        "license": "CC-BY-4.0",
        "license_url": "https://example.org/license",
        "split": split,
        "language": language,
        "approved_for_training": True,
    }


class TrainingPreflightTests(unittest.TestCase):
    def _dataset(self, directory: str) -> Path:
        path = Path(directory) / "corpus.jsonl"
        rows = [
            _record("नमस्ते, यह हिंदी प्रशिक्षण उदाहरण है।", "train", "hi"),
            _record("Hello, this is an English training example.", "train", "en"),
            _record("यह अलग रखा गया हिंदी मूल्यांकन उदाहरण है।", "eval", "hi"),
            _record("This is a separate English evaluation example.", "eval", "en"),
        ]
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def test_reports_hashes_tokens_windows_and_model_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._dataset(directory)
            report = run_training_preflight(
                path, model_config=ModelConfig(max_sequence_length=32, width=32, layers=1, heads=4)
            )
        self.assertEqual(report["status"], "ready_for_owner_review")
        self.assertFalse(report["training_started"])
        self.assertFalse(report["checkpoint_created"])
        self.assertEqual(len(report["corpus_sha256"]), 64)
        self.assertEqual(len(report["tokenizer_sha256"]), 64)
        self.assertGreater(report["model_parameters"], 0)
        self.assertGreater(report["dataset"]["train_supervised_windows"], 0)
        self.assertGreater(report["dataset"]["eval_supervised_windows"], 0)
        self.assertEqual(report["dataset"]["declared_language_records"]["hi"], 2)
        self.assertEqual(report["dataset"]["declared_language_records"]["en"], 2)

    def test_missing_language_is_reported_as_blocker_not_invented(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [
                _record("Training text for the model.", "train", "unknown"),
                _record("Held out evaluation text.", "eval", "unknown"),
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            report = run_training_preflight(path)
        self.assertEqual(report["status"], "data_incomplete")
        self.assertIn("no explicitly labelled Hindi records", report["blockers"])
        self.assertIn("no explicitly labelled English records", report["blockers"])

    def test_invalid_corpus_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            path.write_text('{"text":"unapproved"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corpus validation failed"):
                run_training_preflight(path)

    def test_model_and_tokenizer_vocabulary_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._dataset(directory)
            with self.assertRaisesRegex(ValueError, "vocabulary size"):
                run_training_preflight(path, model_config=ModelConfig(vocab_size=300))

    def test_missing_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                run_training_preflight(Path(directory) / "missing.jsonl")


if __name__ == "__main__":
    unittest.main()
