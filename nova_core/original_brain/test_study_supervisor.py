"""Tests for the isolated NOVA study supervisor."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .study_supervisor import run_supervisor


class StudySupervisorTests(unittest.TestCase):
    def test_one_cycle_ingests_approved_material_and_prepares_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            approved = root / "approved"
            approved.mkdir()
            material = {
                "material_id": "solar-001",
                "title": "Solar photovoltaic basics",
                "text": (
                    "Solar photovoltaic cells convert sunlight directly into electricity "
                    "through the photovoltaic effect. The generated direct current can "
                    "be converted into alternating current using an inverter."
                ),
                "source_url": "https://example.org/solar",
                "license": "CC-BY-4.0",
                "language": "en",
                "approved_for_study": True,
            }
            (approved / "solar.jsonl").write_text(
                json.dumps(material) + "\n", encoding="utf-8"
            )
            result = run_supervisor(
                database=root / "study.sqlite3", approved_dir=approved,
                report_dir=root / "reports", once=True,
            )
            self.assertEqual(result["practice"]["materials"], 1)
            self.assertGreaterEqual(result["practice"]["total_tasks"], 1)
            self.assertFalse(result["gates"]["neural_training_started"])
            self.assertFalse(result["gates"]["production_changed"])
            self.assertEqual(result["teacher_student"]["status"], "skipped")
            saved = json.loads((root / "reports" / "supervisor-latest.json").read_text())
            self.assertEqual(saved["service"], "nova-original-brain-study-supervisor")

    def test_gemini_teacher_requires_checkpoint_before_any_external_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaisesRegex(ValueError, "checkpoint"):
                    run_supervisor(
                        database=Path(tmp) / "study.sqlite3",
                        approved_dir=Path(tmp) / "approved",
                        report_dir=Path(tmp) / "reports",
                        once=True,
                        enable_gemini_teacher=True,
                    )

    def test_interval_and_material_limits_are_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_supervisor(
                    database=Path(tmp) / "db.sqlite3",
                    approved_dir=Path(tmp) / "approved",
                    report_dir=Path(tmp) / "reports",
                    interval=1,
                    once=True,
                )


if __name__ == "__main__":
    unittest.main()
