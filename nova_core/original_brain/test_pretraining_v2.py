"""Tests for document-isolated V2 causal pretraining."""
import json
import tempfile
import unittest
from pathlib import Path

from .model_v2 import NovaV2Config
from .pretraining_v2 import PackedPretrainingDataset, PretrainingConfig, train_v2_pretraining
from .tokenizer import ByteTokenizer


def _row(text, split, approved=True):
    return {
        "text": text,
        "source_title": "fixture " + split,
        "source_url": "https://example.org/" + split,
        "license": "CC-BY-4.0",
        "license_url": "https://example.org/license",
        "split": split,
        "approved_for_training": approved,
    }


class V2PretrainingTests(unittest.TestCase):
    def _corpus(self, root):
        path = Path(root) / "data.jsonl"
        rows = [
            _row("Hindi नमूना पाठ और सीखने के लिए कुछ अतिरिक्त शब्द।", "train"),
            _row("English sample document with enough tokens for training.", "train"),
            _row("Held out Hindi मूल्यांकन दस्तावेज़ के शब्द।", "eval"),
            _row("Held out English evaluation document with more words.", "eval"),
            _row("This unapproved document must not enter the dataset.", "train", False),
        ]
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_packing_keeps_approved_splits_separate(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._corpus(root)
            tokenizer = ByteTokenizer()
            train = PackedPretrainingDataset(path, tokenizer, sequence_length=12, split="train")
            evaluation = PackedPretrainingDataset(path, tokenizer, sequence_length=12, split="eval")
        self.assertEqual(train.document_count, 2)
        self.assertEqual(evaluation.document_count, 2)
        self.assertGreater(len(train), 2)
        self.assertGreater(len(evaluation), 2)

    def test_training_requires_heldout_data_and_saves_verified_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._corpus(root)
            checkpoint = Path(root) / "candidate.pt"
            config = NovaV2Config(vocab_size=260, max_sequence_length=32, width=32, layers=1, heads=4)
            metrics = train_v2_pretraining(
                path, checkpoint, model_config=config, tokenizer=ByteTokenizer(),
                training_config=PretrainingConfig(epochs=1, batch_size=2),
            )
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(metrics["trained_from_scratch"])
            self.assertGreater(metrics["heldout"]["tokens"], 0)
            self.assertTrue(metrics["production_changed"] is False)

    def test_training_rejects_empty_heldout_split(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "data.jsonl"
            path.write_text(json.dumps(_row("Only training data is available here.", "train")) + "\n")
            config = NovaV2Config(vocab_size=260, max_sequence_length=16, width=32, layers=1, heads=4)
            with self.assertRaisesRegex(ValueError, "both approved train"):
                train_v2_pretraining(path, Path(root) / "candidate.pt", model_config=config,
                                     tokenizer=ByteTokenizer())

    def test_config_vocab_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._corpus(root)
            config = NovaV2Config(vocab_size=300, max_sequence_length=16, width=32, layers=1, heads=4)
            with self.assertRaisesRegex(ValueError, "vocabulary size"):
                train_v2_pretraining(path, Path(root) / "candidate.pt", model_config=config,
                                     tokenizer=ByteTokenizer())


if __name__ == "__main__":
    unittest.main()
