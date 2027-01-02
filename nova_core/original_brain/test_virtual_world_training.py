import json
import tempfile
import unittest
from pathlib import Path

from .virtual_world_training import build_training_corpus


class VirtualWorldTrainingTests(unittest.TestCase):
    def test_corpus_is_balanced_reproducible_and_split_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.jsonl"
            second = Path(directory) / "second.jsonl"
            report = build_training_corpus(first, seed=7, tasks_per_cell=10)
            build_training_corpus(second, seed=7, tasks_per_cell=10)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(report["records"], 60)
            self.assertEqual(report["splits"], {"train": 48, "validation": 6, "eval": 6})
            rows = [json.loads(line) for line in first.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(row["approved_for_training"] is True for row in rows))
            self.assertTrue(all(row["approved_for_evaluation"] is False for row in rows))
            self.assertEqual(len({row["id"] for row in rows}), 60)
            self.assertEqual(len({row["source_url"] for row in rows}), 60)
            self.assertEqual({row["language"] for row in rows}, {"en", "hi"})


if __name__ == "__main__":
    unittest.main()
