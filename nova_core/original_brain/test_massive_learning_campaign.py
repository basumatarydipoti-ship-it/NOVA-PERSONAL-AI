"""Regression tests for deterministic source-grouped campaign splits."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .corpus import validate_corpus
from .massive_learning_campaign import _source_group_key, prepare_training_records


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

    def test_seed_record_fragments_remain_distinct_sources(self):
        first = "https://example.org/seed_conversations.jsonl#record-001"
        second = "https://example.org/seed_conversations.jsonl#record-002"
        self.assertNotEqual(_source_group_key(first), _source_group_key(second))

    def test_normal_page_anchors_share_one_source_group(self):
        first = "https://example.org/lesson#part-a"
        second = "https://example.org/lesson#part-b"
        self.assertEqual(_source_group_key(first), _source_group_key(second))

    def test_duplicate_normalized_prompts_stay_in_one_split(self):
        rows = [
            {"id": "a", "source_url": "https://example.org/a",
             "approved_for_training": True, "language": "en", "split": "train",
             "messages": [{"role": "user", "content": "Master: What is solar energy?"}]},
            {"id": "b", "source_url": "https://example.org/b",
             "approved_for_training": True, "language": "hi", "split": "train",
             "messages": [{"role": "user", "content": "MASTER what is solar energy"}]},
            {"id": "c", "source_url": "https://example.org/c",
             "approved_for_training": True, "language": "en", "split": "train",
             "messages": [{"role": "user", "content": "Explain battery storage"}]},
            {"id": "d", "source_url": "https://example.org/d",
             "approved_for_training": True, "language": "hi", "split": "train",
             "messages": [{"role": "user", "content": "Explain battery storage!"}]},
        ]
        prepared = prepare_training_records(rows, validation_fraction=0.5)
        self.assertEqual(prepared[0]["split"], prepared[1]["split"])
        self.assertEqual(prepared[2]["split"], prepared[3]["split"])

    def test_validation_split_keeps_both_languages_and_training_examples(self):
        rows = [
            {"id": f"en-{i}", "source_url": f"https://example.org/en/{i}",
             "approved_for_training": True, "language": "en", "split": "train"}
            for i in range(20)
        ] + [
            {"id": f"hi-{i}", "source_url": f"https://example.org/hi/{i}",
             "approved_for_training": True, "language": "hi", "split": "train"}
            for i in range(20)
        ]
        prepared = prepare_training_records(rows, validation_fraction=0.2)
        for language in ("en", "hi"):
            self.assertTrue(any(r["language"] == language and r["split"] == "validation" for r in prepared))
            self.assertTrue(any(r["language"] == language and r["split"] == "train" for r in prepared))

    def test_real_seed_corpus_retains_bilingual_train_and_validation(self):
        source = Path(__file__).with_name("seed_conversations.jsonl")
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        prepared = prepare_training_records(rows)
        for language in ("en", "hi"):
            self.assertTrue(any(r.get("language") == language and r.get("split") == "train" for r in prepared))
            self.assertTrue(any(r.get("language") == language and r.get("split") == "validation" for r in prepared))
        train_count = sum(r.get("split") == "train" for r in prepared)
        validation_count = sum(r.get("split") == "validation" for r in prepared)
        original_eval_count = sum(r.get("split") == "eval" for r in rows)
        prepared_eval_count = sum(r.get("split") == "eval" for r in prepared)
        self.assertGreater(train_count, len(rows) // 2)
        self.assertGreater(validation_count, 0)
        self.assertEqual(prepared_eval_count, original_eval_count)
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "prepared.jsonl"
            dataset.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in prepared),
                encoding="utf-8",
            )
            report = validate_corpus(dataset)
            self.assertEqual(report["errors"], [])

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
