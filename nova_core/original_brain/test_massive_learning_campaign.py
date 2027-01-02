"""Regression tests for deterministic source-grouped campaign splits."""
from __future__ import annotations

import unittest

from .massive_learning_campaign import prepare_training_records


class MassiveCampaignSplitTests(unittest.TestCase):
    def test_same_source_page_never_crosses_train_and_validation(self):
        rows = [
            {"id": "a", "source_url": "https://example.org/lesson#part-a",
             "approved_for_training": True, "language": "en", "split": "train"},
            {"id": "b", "source_url": "https://example.org/lesson#part-b",
             "approved_for_training": True, "language": "hi", "split": "train"},
            {"id": "c", "source_url": "https://example.org/other",
             "approved_for_training": True, "language": "en", "split": "train"},
            {"id": "d", "source_url": "https://example.org/other-hi",
             "approved_for_training": True, "language": "hi", "split": "train"},
        ]
        # Find a fraction that deterministically exercises both possible groups.
        prepared = prepare_training_records(rows, validation_fraction=0.5)
        grouped = {}
        for row in prepared:
            page = row["source_url"].split("#", 1)[0]
            grouped.setdefault(page, set()).add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in grouped.values()))

    def test_eval_records_are_never_moved(self):
        rows = [
            {"id": "en", "source_url": "https://example.org/en",
             "approved_for_training": True, "language": "en", "split": "eval"},
            {"id": "hi", "source_url": "https://example.org/hi",
             "approved_for_training": True, "language": "hi", "split": "eval"},
            {"id": "train-en", "source_url": "https://example.org/train-en",
             "approved_for_training": True, "language": "en", "split": "train"},
            {"id": "train-hi", "source_url": "https://example.org/train-hi",
             "approved_for_training": True, "language": "hi", "split": "train"},
        ]
        prepared = prepare_training_records(rows, validation_fraction=0.5)
        self.assertEqual([row["split"] for row in prepared[:2]], ["eval", "eval"])


if __name__ == "__main__":
    unittest.main()
