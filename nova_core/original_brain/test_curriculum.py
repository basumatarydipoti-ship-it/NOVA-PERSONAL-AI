"""Tests for NOVA's explicit, ordered learning curriculum."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .curriculum import analyze_curriculum, ordered_curriculum_records


def row(text: str, stage: str | None, split: str = "train", approved: bool = True) -> dict:
    value = {
        "text": text,
        "approved_for_training": approved,
        "source_title": "Reviewed material",
        "source_url": "https://example.org/" + text.replace(" ", "-"),
        "license": "CC0-1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "split": split,
    }
    if stage is not None:
        value["stage"] = stage
    return value


class CurriculumTests(unittest.TestCase):
    def write(self, root: Path, rows: list[dict]) -> Path:
        path = root / "curriculum.jsonl"
        path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows), encoding="utf-8")
        return path

    def test_report_counts_stages_and_keeps_unassigned_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(Path(directory), [
                row("reasoning train", "reasoning"),
                row("language train", "language"),
                row("conversation eval", "conversation", "eval"),
                row("needs review", None),
                row("not approved", "knowledge", approved=False),
                row("unknown stage", "misc"),
            ])
            report = analyze_curriculum(path)
            self.assertEqual(report["stage_order"][0]["stage"], "language")
            self.assertEqual(report["stage_order"][0]["train_records"], 1)
            self.assertEqual(report["stage_order"][-1]["train_records"], 1)
            self.assertEqual(report["stage_order"][1]["eval_records"], 1)
            self.assertEqual(report["unassigned"]["train_records"], 1)
            self.assertEqual(report["invalid_stage_records"], 1)

    def test_ordered_view_uses_stage_order_and_preserves_within_stage_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(Path(directory), [
                row("reasoning first in file", "reasoning"),
                row("language first", "language"),
                row("language second", "language"),
                row("eval only", "conversation", "eval"),
                row("unassigned", None),
                row("unapproved", "language", approved=False),
            ])
            records = list(ordered_curriculum_records(path))
            self.assertEqual(
                [item["text"] for item in records],
                ["language first", "language second", "reasoning first in file"],
            )
            self.assertEqual(
                [item["text"] for item in ordered_curriculum_records(path, split="eval")],
                ["eval only"],
            )


    def test_reads_training_stage_used_by_seed_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(Path(directory), [
                {**row("seed conversation", None), "training_stage": "conversation"},
                {**row("seed reasoning", None), "training_stage": "reasoning"},
            ])
            report = analyze_curriculum(path)
            counts = {item["stage"]: item["train_records"] for item in report["stage_order"]}
            self.assertEqual(counts["conversation"], 1)
            self.assertEqual(counts["reasoning"], 1)
            self.assertEqual(report["unassigned"]["train_records"], 0)
            self.assertEqual(
                [item["text"] for item in ordered_curriculum_records(path)],
                ["seed conversation", "seed reasoning"],
            )

    def test_invalid_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(Path(directory), [row("language", "language")])
            with self.assertRaisesRegex(ValueError, "split must be train or eval"):
                list(ordered_curriculum_records(path, split="test"))


if __name__ == "__main__":
    unittest.main()
