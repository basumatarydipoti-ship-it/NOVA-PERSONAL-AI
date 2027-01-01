"""Regression tests for dataset record-boundary isolation."""
import json
import tempfile
import unittest
from pathlib import Path

from .dataset import TokenWindowDataset
from .tokenizer import BOS_ID, ByteTokenizer


class DatasetBoundaryTests(unittest.TestCase):
    def test_each_source_record_starts_its_own_token_window(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            rows = [
                {"text": "A", "approved_for_training": True, "split": "train"},
                {"text": "B", "approved_for_training": True, "split": "train"},
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            dataset = TokenWindowDataset(path, ByteTokenizer(), sequence_length=8)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset.windows[0][0], BOS_ID)
            self.assertEqual(dataset.windows[1][0], BOS_ID)

    def test_missing_split_defaults_to_train_not_eval(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text(
                json.dumps({"text": "default training record", "approved_for_training": True}) + "\n",
                encoding="utf-8",
            )
            train = TokenWindowDataset(path, ByteTokenizer(), sequence_length=8, split="train")
            evaluation = TokenWindowDataset(path, ByteTokenizer(), sequence_length=8, split="eval")
            self.assertGreater(len(train), 0)
            self.assertEqual(len(evaluation), 0)


if __name__ == "__main__":
    unittest.main()
