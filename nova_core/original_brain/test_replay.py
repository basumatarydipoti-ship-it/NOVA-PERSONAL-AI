"""Tests for deterministic, leakage-safe rehearsal replay."""
from __future__ import annotations

import unittest

from .replay import build_rehearsal_batch


def record(stage, text, split="train", approved=True):
    return {
        "text": text,
        "stage": stage,
        "split": split,
        "approved_for_training": approved,
        "source_title": f"{stage} source",
        "source_url": f"https://example.org/{stage}/{text}",
        "license": "CC0-1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    }


class RehearsalReplayTests(unittest.TestCase):
    stages = ("language", "conversation", "knowledge", "instructions")

    def setUp(self):
        self.rows = [
            record("language", f"language sample {i}") for i in range(8)
        ] + [
            record("conversation", f"conversation sample {i}") for i in range(2)
        ] + [
            record("instructions", f"instruction sample {i}") for i in range(4)
        ]

    def test_replays_prior_stages_and_keeps_current_records(self):
        result = build_rehearsal_batch(
            self.rows, current_stage="instructions",
            stage_order=self.stages, replay_ratio=1.0, seed=9,
        )
        self.assertEqual(result["current_records"], 4)
        self.assertEqual(result["replay_records"], 4)
        self.assertEqual(len(result["records"]), 8)
        self.assertEqual(result["replay_by_stage"], {"language": 2, "conversation": 2})
        self.assertTrue(all(row["stage"] == "instructions" for row in result["records"][:4]))

    def test_replay_is_deterministic_and_seed_sensitive(self):
        first = build_rehearsal_batch(
            self.rows, current_stage="instructions",
            stage_order=self.stages, replay_ratio=1.0, seed=9,
        )
        repeated = build_rehearsal_batch(
            self.rows, current_stage="instructions",
            stage_order=self.stages, replay_ratio=1.0, seed=9,
        )
        other = build_rehearsal_batch(
            self.rows, current_stage="instructions",
            stage_order=self.stages, replay_ratio=1.0, seed=10,
        )
        self.assertEqual(first, repeated)
        self.assertNotEqual(
            [row["text"] for row in first["records"]],
            [row["text"] for row in other["records"]],
        )

    def test_zero_ratio_uses_only_current_stage(self):
        result = build_rehearsal_batch(
            self.rows, current_stage="instructions",
            stage_order=self.stages, replay_ratio=0,
        )
        self.assertEqual(result["replay_records"], 0)
        self.assertEqual(len(result["records"]), 4)

    def test_replay_budget_is_capped_by_available_prior_records(self):
        result = build_rehearsal_batch(
            [record("language", "only prior"), record("instructions", "current")],
            current_stage="instructions", stage_order=self.stages, replay_ratio=5,
        )
        self.assertEqual(result["replay_records"], 1)

    def test_rejects_eval_or_unapproved_records(self):
        for row in (record("language", "eval", split="eval"),
                    record("language", "pending", approved=False)):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, "only approved training"):
                    build_rehearsal_batch(
                        [row, record("instructions", "current")],
                        current_stage="instructions", stage_order=self.stages,
                    )

    def test_excludes_future_stage_records_until_their_turn(self):
        result = build_rehearsal_batch(
            [record("knowledge", "future"), record("language", "current"),
             record("conversation", "this stage")],
            current_stage="conversation", stage_order=self.stages,
        )
        self.assertEqual(result["future_records_excluded"], 1)
        self.assertEqual([row["text"] for row in result["records"]], ["this stage", "current"])

    def test_rejects_invalid_ratio_and_stage(self):
        for ratio in (-0.1, 5.1, float("nan"), True):
            with self.subTest(ratio=ratio):
                with self.assertRaises(ValueError):
                    build_rehearsal_batch(
                        self.rows, current_stage="instructions",
                        stage_order=self.stages, replay_ratio=ratio,
                    )
        with self.assertRaises(ValueError):
            build_rehearsal_batch(
                self.rows, current_stage="unknown", stage_order=self.stages,
            )


if __name__ == "__main__":
    unittest.main()
