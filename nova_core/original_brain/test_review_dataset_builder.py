import json
import tempfile
import unittest
from pathlib import Path

from .review_dataset_builder import build_reviewed_dataset


class ReviewDatasetBuilderTests(unittest.TestCase):
    def _row(self, attempt_id, split):
        return {
            "attempt_id": attempt_id, "task_id": "solar-topic-1",
            "prompt": "Explain photovoltaic conversion.",
            "corrected_answer": "A photovoltaic cell converts light into electrical energy.",
            "source_url": "https://example.org/solar", "license": "CC-BY-4.0",
            "checkpoint_sha256": "a" * 64, "split": split,
            "owner_approved": True, "review_status": "approved",
        }

    def test_requires_explicit_owner_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reviews = root / "reviews.jsonl"
            reviews.write_text("", encoding="utf-8")
            with self.assertRaises(PermissionError):
                build_reviewed_dataset(
                    reviews_path=reviews, output_path=root / "data.jsonl",
                    manifest_path=root / "manifest.json",
                )

    def test_exports_only_approved_reviews_and_binds_manifest_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reviews = root / "reviews.jsonl"
            rows = [self._row("attempt-1", "train"),
                    self._row("attempt-2", "validation"),
                    self._row("attempt-3", "eval")]
            reviews.write_text("".join(json.dumps(row) + "\\n" for row in rows), encoding="utf-8")
            dataset, manifest = root / "data.jsonl", root / "manifest.json"
            result = build_reviewed_dataset(
                reviews_path=reviews, output_path=dataset, manifest_path=manifest,
                owner_approved=True,
            )
            exported = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(exported), 3)
            self.assertTrue(all(row["approved_for_training"] is True for row in exported))
            self.assertEqual(result["split_counts"], {"train": 1, "validation": 1, "eval": 1})
            self.assertEqual(json.loads(manifest.read_text())["dataset_sha256"], result["dataset_sha256"])

    def test_rejects_pending_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reviews = root / "reviews.jsonl"
            row = self._row("attempt-1", "train")
            row["review_status"] = "pending_owner_review"
            reviews.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaises(PermissionError):
                build_reviewed_dataset(
                    reviews_path=reviews, output_path=root / "data.jsonl",
                    manifest_path=root / "manifest.json", owner_approved=True,
                )

    def test_requires_all_disjoint_split_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reviews = root / "reviews.jsonl"
            rows = [self._row("attempt-1", "train"), self._row("attempt-2", "eval")]
            reviews.write_text("".join(json.dumps(row) + "\\n" for row in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "train, validation and eval"):
                build_reviewed_dataset(
                    reviews_path=reviews, output_path=root / "data.jsonl",
                    manifest_path=root / "manifest.json", owner_approved=True,
                )


if __name__ == "__main__":
    unittest.main()
