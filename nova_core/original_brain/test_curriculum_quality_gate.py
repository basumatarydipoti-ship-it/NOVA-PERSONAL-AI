"""Tests for the strict pending curriculum batch gate."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .curriculum_quality_gate import validate_pending_batch


BATCH = Path(__file__).with_name("pending_review") / "curriculum_seed_batch_001.jsonl"


class PendingCurriculumGateTests(unittest.TestCase):
    def test_seed_batch_is_structurally_valid_and_balanced(self):
        report = validate_pending_batch(BATCH)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["records"], 18)
        self.assertEqual(report["language_counts"], {"en": 9, "hi": 9})
        self.assertEqual(report["missing_domain_language_coverage"], [])
        self.assertFalse(report["training_started"])
        self.assertFalse(report["approval_changed"])
        self.assertFalse(report["production_changed"])

    def test_pending_record_cannot_be_marked_approved(self):
        rows = [json.loads(line) for line in BATCH.read_text(encoding="utf-8").splitlines()]
        rows[0]["approved_for_training"] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            report = validate_pending_batch(path)
        self.assertTrue(any("must remain unapproved" in error for error in report["errors"]))

    def test_pending_record_cannot_enter_a_training_split(self):
        rows = [json.loads(line) for line in BATCH.read_text(encoding="utf-8").splitlines()]
        rows[0]["split"] = "train"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            report = validate_pending_batch(path)
        self.assertTrue(any("cannot enter a data split" in error for error in report["errors"]))

    def test_punctuation_variants_are_detected_as_duplicate_prompts(self):
        rows = [json.loads(line) for line in BATCH.read_text(encoding="utf-8").splitlines()]
        rows[1]["messages"][0]["content"] = rows[0]["messages"][0]["content"].replace("?", "!!!")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            report = validate_pending_batch(path)
        self.assertTrue(any("duplicate normalized prompt" in error for error in report["errors"]))

    def test_malformed_difficulty_is_reported_without_crashing(self):
        rows = [json.loads(line) for line in BATCH.read_text(encoding="utf-8").splitlines()]
        rows[0]["difficulty"] = ["not", "a", "difficulty"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            report = validate_pending_batch(path)
        self.assertTrue(any("difficulty must be easy" in error for error in report["errors"]))

    def test_malformed_enum_fields_are_reported_without_crashing(self):
        rows = [json.loads(line) for line in BATCH.read_text(encoding="utf-8").splitlines()]
        rows[0]["domain"] = ["not", "a", "domain"]
        rows[0]["language"] = ["not", "a", "language"]
        rows[0]["difficulty"] = {"bad": "value"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad-enums.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            report = validate_pending_batch(path)
        self.assertTrue(any("unknown domain" in error for error in report["errors"]))
        self.assertTrue(any("language must be en or hi" in error for error in report["errors"]))
        self.assertTrue(any("difficulty must be easy" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
