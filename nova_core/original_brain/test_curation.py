"""Tests for provenance-aware external material curation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .corpus import validate_corpus
from .curation import MaterialCuration


class MaterialCurationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.queue = MaterialCuration(self.root / "curation.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def add(self, text="Hindi नमस्ते and English hello. " * 3, **changes):
        values = dict(
            source_title="Open educational sample",
            source_url="https://example.org/material",
            license_name="CC0-1.0",
            license_url="https://creativecommons.org/publicdomain/zero/1.0/",
            language="mixed",
            stage="language",
        )
        values.update(changes)
        return self.queue.add(text, **values)

    def test_new_material_is_pending_and_not_exported(self):
        item = self.add()
        self.assertEqual(item.status, "pending")
        output = self.root / "corpus.jsonl"
        self.assertEqual(self.queue.export_approved(output), 0)
        self.assertEqual(output.read_text(encoding="utf-8"), "")

    def test_approval_requires_explicit_split(self):
        item = self.add()
        with self.assertRaisesRegex(ValueError, "explicit train or eval"):
            self.queue.review(item.material_id, approve=True)
        self.assertEqual(self.queue.get(item.material_id).status, "pending")

    def test_only_approved_material_is_exported_with_curriculum_and_provenance(self):
        accepted = self.add()
        evaluation = self.add(
            text="A separate held-out passage for evaluation and validation.",
            source_url="https://example.org/evaluation",
        )
        rejected = self.add(
            text="A different sufficiently long learning sample for rejection.",
            source_url="https://example.org/rejected",
        )
        self.queue.review(accepted.material_id, approve=True, split="train", note="Licence checked.")
        self.queue.review(evaluation.material_id, approve=True, split="eval", note="Held out.")
        self.queue.review(rejected.material_id, approve=False, note="Source unclear.")
        output = self.root / "approved.jsonl"
        self.assertEqual(self.queue.export_approved(output), 2)
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["stage"], "language")
        self.assertEqual(rows[0]["language"], "mixed")
        self.assertEqual(rows[0]["split"], "train")
        self.assertEqual(rows[1]["split"], "eval")
        self.assertTrue(all(row["approved_for_training"] for row in rows))
        self.assertEqual(validate_corpus(output)["errors"], [])

    def test_duplicate_text_is_rejected_even_from_another_url(self):
        self.add()
        with self.assertRaisesRegex(ValueError, "duplicate material"):
            self.add(source_url="https://example.org/another-copy")

    def test_unknown_language_stage_and_licence_are_rejected(self):
        for changes, message in (
            ({"language": "bodo"}, "language must be"),
            ({"stage": "unreviewed"}, "unknown curriculum stage"),
            ({"license_name": "unknown"}, "unsupported or unverified"),
        ):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, message):
                    self.add(**changes)

    def test_secret_like_material_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "credential-like"):
            self.add("This is a long record containing api_key = abcdefghijklmnop.")

    def test_one_source_cannot_leak_across_train_and_eval(self):
        first = self.add()
        second = self.add(
            text="A separate passage from the exact same source document.",
        )
        self.queue.review(first.material_id, approve=True, split="train")
        with self.assertRaisesRegex(ValueError, "cannot be assigned to both"):
            self.queue.review(second.material_id, approve=True, split="eval")
        self.assertEqual(self.queue.get(second.material_id).status, "pending")

    def test_only_pending_items_can_be_reviewed_once(self):
        item = self.add()
        self.queue.review(item.material_id, approve=False)
        with self.assertRaisesRegex(ValueError, "only pending"):
            self.queue.review(item.material_id, approve=True, split="train")


if __name__ == "__main__":
    unittest.main()
