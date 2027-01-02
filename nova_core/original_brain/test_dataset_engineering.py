"""V2.2 deterministic dataset preparation and manifest tests."""
import json
import tempfile
import unittest
from pathlib import Path

from .dataset_engineering import (
    prepare_training_dataset, build_dataset_manifest,
    verify_dataset_manifest, write_dataset_manifest,
)
from .tokenizer import ByteTokenizer


class DatasetEngineeringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_rows(self, path, rows):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path

    def row(self, source, text, language="en", stage="conversation", approved=True):
        return {
            "text": text,
            "approved_for_training": approved,
            "source_title": "Reviewed source " + source,
            "source_url": "https://example.org/" + source,
            "license": "CC-BY-4.0",
            "license_url": "https://example.org/license",
            "language": language,
            "stage": stage,
            "review_note": "Human reviewed",
        }

    def test_prepare_is_deterministic_and_keeps_source_groups_together(self):
        rows = [
            self.row("a", "English conversation example number one."),
            self.row("a", "English conversation example number two."),
            self.row("b", "Hindi बातचीत का उदाहरण संख्या एक।", "hi"),
            self.row("b", "Hindi बातचीत का उदाहरण संख्या दो।", "hi"),
            self.row("c", "Instruction following example number one.", stage="instructions"),
            self.row("d", "Reasoning example with a clear explanation.", stage="reasoning"),
            self.row("pending", "This unapproved material is excluded.", approved=False),
        ]
        source = self.write_rows(self.root / "source.jsonl", rows)
        first, second = self.root / "first.jsonl", self.root / "second.jsonl"
        report = prepare_training_dataset(source, first, eval_fraction=0.35, seed=91)
        report2 = prepare_training_dataset(source, second, eval_fraction=0.35, seed=91)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(report["dataset_sha256"], report2["dataset_sha256"])
        self.assertEqual(report["excluded_unapproved_records"], 1)
        self.assertFalse(report["source_group_leakage"])
        prepared = [json.loads(line) for line in first.read_text(encoding="utf-8").splitlines()]
        by_source = {}
        for row in prepared:
            by_source.setdefault(row["source_url"], set()).add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in by_source.values()))
        self.assertEqual({row["split"] for row in prepared}, {"train", "eval"})

    def test_requires_multiple_sources_and_valid_fraction(self):
        source = self.write_rows(self.root / "single.jsonl", [self.row("one", "A single reviewed source example.")])
        with self.assertRaises(ValueError):
            prepare_training_dataset(source, self.root / "out.jsonl")
        source = self.write_rows(self.root / "multi.jsonl", [
            self.row("one", "First reviewed source example."),
            self.row("two", "Second reviewed source example."),
        ])
        with self.assertRaises(ValueError):
            prepare_training_dataset(source, self.root / "bad.jsonl", eval_fraction=1.0)

    def test_rejects_duplicate_text_and_bad_provenance(self):
        source = self.write_rows(self.root / "dupes.jsonl", [
            self.row("one", "This is a duplicate reviewed example."),
            self.row("two", "  THIS IS A DUPLICATE REVIEWED EXAMPLE. "),
        ])
        with self.assertRaises(ValueError):
            prepare_training_dataset(source, self.root / "out.jsonl")
        source = self.write_rows(self.root / "bad-url.jsonl", [
            {**self.row("one", "A reviewed example with invalid provenance."), "source_url": "http://example.org/no"}
        ])
        with self.assertRaises(ValueError):
            prepare_training_dataset(source, self.root / "out2.jsonl")

    def test_does_not_overwrite_existing_output_by_default(self):
        source = self.write_rows(self.root / "source.jsonl", [
            self.row("one", "First distinct reviewed example."),
            self.row("two", "Second distinct reviewed example."),
        ])
        output = self.root / "existing.jsonl"
        output.write_text("keep me", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            prepare_training_dataset(source, output)
        self.assertEqual(output.read_text(encoding="utf-8"), "keep me")

    def test_manifest_fingerprint_token_counts_and_verification(self):
        source = self.write_rows(self.root / "source.jsonl", [
            self.row("one", "A reviewed example for training."),
            self.row("two", "A reviewed example for evaluation."),
            self.row("three", "A third reviewed example for training."),
        ])
        output = self.root / "prepared.jsonl"
        prepare_training_dataset(source, output, eval_fraction=0.34, seed=4)
        manifest = build_dataset_manifest(output, tokenizer=ByteTokenizer())
        self.assertTrue(manifest["validation_passed"])
        self.assertEqual(manifest["records"], 3)
        self.assertIsNotNone(manifest["tokenizer_fingerprint"])
        self.assertTrue(verify_dataset_manifest(output, manifest)["verified"])
        manifest_path = self.root / "manifest.json"
        write_dataset_manifest(manifest_path, manifest)
        self.assertEqual(json.loads(manifest_path.read_text())["dataset_sha256"], manifest["dataset_sha256"])
        output.write_text(output.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        self.assertFalse(verify_dataset_manifest(output, manifest)["verified"])


if __name__ == "__main__":
    unittest.main()
