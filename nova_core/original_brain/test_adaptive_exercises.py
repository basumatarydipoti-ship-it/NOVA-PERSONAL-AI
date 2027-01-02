import json
import tempfile
import unittest
from pathlib import Path

from .learning_loop import ContinuousLearningLoop
from .adaptive_exercises import generate_adaptive_exercises


class AdaptiveExerciseTests(unittest.TestCase):
    def _setup(self, root: Path, score: int, status: str = "approved"):
        database = root / "study.sqlite3"
        loop = ContinuousLearningLoop(database)
        source = root / "source.jsonl"
        source.write_text(json.dumps({
            "approved_for_study": True, "material_id": "solar",
            "title": "Solar engineering",
            "text": (
                "Photovoltaic cells convert sunlight into electrical energy "
                "using semiconductor materials. The cells produce direct current "
                "electricity and system output depends on irradiance and temperature."
            ),
            "source_url": "https://example.org/pv", "license": "CC-BY-4.0",
            "language": "en",
        }), encoding="utf-8")
        loop.ingest_approved_jsonl(source)
        loop.build_practice()
        task = loop.next_tasks(limit=1)[0]
        with loop._connect() as db:
            db.execute("""CREATE TABLE generated_practice_review (
                task_id TEXT NOT NULL, checkpoint_sha256 TEXT NOT NULL,
                status TEXT NOT NULL, reviewer_score INTEGER, reviewer_notes TEXT,
                evaluation_json TEXT, PRIMARY KEY(task_id,checkpoint_sha256))""")
            db.execute("INSERT INTO generated_practice_review VALUES(?,?,?,?,?,?)",
                       (task["task_id"], "a" * 64, status, score, "review", "{}"))
        return database, loop, task

    def test_low_owner_score_generates_remedial_exercise(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, loop, task = self._setup(Path(tmp), 35)
            result = generate_adaptive_exercises(database=db)
            self.assertEqual(result["new_exercises"], 1)
            self.assertEqual(result["exercises"][0]["level"], "remedial")
            task_ids = {item["task_id"] for item in loop.next_tasks(limit=10)}
            self.assertTrue(any(item.startswith("adaptive:") for item in task_ids))
            self.assertIn(task["task_id"], task_ids)

    def test_middle_score_generates_application_exercise(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, _, _ = self._setup(Path(tmp), 70)
            result = generate_adaptive_exercises(database=db)
            self.assertEqual(result["exercises"][0]["level"], "application")

    def test_high_score_generates_transfer_exercise(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, _, _ = self._setup(Path(tmp), 95)
            result = generate_adaptive_exercises(database=db)
            self.assertEqual(result["exercises"][0]["level"], "transfer")

    def test_pending_teacher_score_does_not_generate_exercise(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, _, _ = self._setup(Path(tmp), 20, status="pending_owner_review")
            result = generate_adaptive_exercises(database=db)
            self.assertEqual(result["new_exercises"], 0)

    def test_empty_database_without_review_table_is_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "empty.sqlite3"
            result = generate_adaptive_exercises(database=db)
            self.assertEqual(result["new_exercises"], 0)
            self.assertIn("no practice review table", result["reason"])

    def test_generation_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, _, _ = self._setup(Path(tmp), 90)
            self.assertEqual(generate_adaptive_exercises(database=db)["new_exercises"], 1)
            self.assertEqual(generate_adaptive_exercises(database=db)["new_exercises"], 0)


if __name__ == "__main__":
    unittest.main()
