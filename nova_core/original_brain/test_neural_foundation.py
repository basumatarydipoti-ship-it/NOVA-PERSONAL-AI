"""Smoke tests for NOVA's first tokenizer and consent-gated dataset."""
import json
import tempfile
import unittest
from pathlib import Path

from .tokenizer import ByteTokenizer, BOS_ID, EOS_ID


class TokenizerTests(unittest.TestCase):
    def test_round_trip_unicode(self):
        tokenizer = ByteTokenizer()
        source = "NOVA — नमस्ते 🌌"
        encoded = tokenizer.encode(source)
        self.assertEqual(encoded[0], BOS_ID)
        self.assertEqual(encoded[-1], EOS_ID)
        self.assertEqual(tokenizer.decode(encoded), source)

    def test_invalid_token_is_rejected(self):
        with self.assertRaises(ValueError):
            ByteTokenizer().decode([999])


class DatasetGateTests(unittest.TestCase):
    def test_unapproved_records_are_excluded(self):
        from .dataset import TokenWindowDataset
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.jsonl"
            rows = [
                {"text": "approved example", "approved_for_training": True},
                {"text": "private conversation", "approved_for_training": False},
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            dataset = TokenWindowDataset(path, ByteTokenizer(), sequence_length=32)
            self.assertGreater(len(dataset), 0)
            self.assertTrue(all(0 <= int(token) < 260 for token in dataset[0][0]))

    def test_unapproved_only_dataset_is_empty(self):
        from .dataset import TokenWindowDataset
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.jsonl"
            path.write_text(
                json.dumps({"text": "do not train", "approved_for_training": False}) + "\n",
                encoding="utf-8",
            )
            dataset = TokenWindowDataset(path, ByteTokenizer(), sequence_length=16)
            self.assertEqual(len(dataset), 0)


if __name__ == "__main__":
    unittest.main()
