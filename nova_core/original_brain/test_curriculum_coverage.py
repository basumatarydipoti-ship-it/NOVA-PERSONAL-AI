"""Tests for fail-closed stage coverage auditing."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .curriculum_coverage import audit_curriculum_coverage


class CurriculumCoverageTests(unittest.TestCase):
    def audit(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coverage.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            return audit_curriculum_coverage(path)

    def test_stage_requires_all_three_splits_and_supported_trainer(self):
        report = self.audit([
            {"approved_for_training": True, "training_stage": "conversation", "split": "train"},
            {"approved_for_training": True, "training_stage": "conversation", "split": "validation"},
            {"approved_for_training": True, "training_stage": "conversation", "split": "eval"},
            {"approved_for_training": True, "training_stage": "reasoning", "split": "train"},
            {"approved_for_training": True, "training_stage": "reasoning", "split": "validation"},
            {"approved_for_training": True, "training_stage": "reasoning", "split": "eval"},
        ])
        stages = {item["stage"]: item for item in report["stages"]}
        self.assertTrue(stages["conversation"]["trainable_now"])
        self.assertTrue(stages["reasoning"]["coverage_ready"])
        self.assertFalse(stages["reasoning"]["trainer_supported"])
        self.assertFalse(stages["reasoning"]["trainable_now"])

    def test_instruction_curriculum_name_maps_to_supported_trainer_stage(self):
        report = self.audit([
            {"approved_for_training": True, "training_stage": "instructions", "split": "train"},
            {"approved_for_training": True, "training_stage": "instructions", "split": "validation"},
            {"approved_for_training": True, "training_stage": "instructions", "split": "eval"},
        ])
        stages = {item["stage"]: item for item in report["stages"]}
        self.assertTrue(stages["instructions"]["trainer_supported"])
        self.assertEqual(stages["instructions"]["trainer_stage"], "instructions")
        self.assertTrue(stages["instructions"]["trainable_now"])
    def test_unapproved_and_unassigned_records_are_not_silently_used(self):
        report = self.audit([
            {"approved_for_training": False, "training_stage": "conversation", "split": "train"},
            {"approved_for_training": True, "split": "train"},
            {"approved_for_training": True, "training_stage": "unknown", "split": "train"},
        ])
        stages = {item["stage"]: item for item in report["stages"]}
        self.assertEqual(stages["conversation"]["train_records"], 0)
        self.assertEqual(report["unassigned_approved_records"]["train"], 1)
        self.assertEqual(report["invalid_stage_records"], 1)

    def test_real_seed_corpus_reports_only_conversation_coverage(self):
        source = Path(__file__).with_name("seed_conversations.jsonl")
        report = audit_curriculum_coverage(source)
        stages = {item["stage"]: item for item in report["stages"]}
        self.assertEqual(stages["conversation"]["train_records"], 278)
        self.assertEqual(stages["conversation"]["eval_records"], 70)
        self.assertEqual(stages["conversation"]["validation_records"], 0)
        self.assertFalse(stages["conversation"]["trainable_now"])
        self.assertTrue(all(stages[name]["train_records"] == 0 for name in (
            "language", "knowledge", "instructions", "reasoning"
        )))

    def test_invalid_minimum_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.jsonl"
            path.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                audit_curriculum_coverage(path, minimum_train=0)


if __name__ == "__main__":
    unittest.main()
