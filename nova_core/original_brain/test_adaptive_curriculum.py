import json
import tempfile
import unittest
from pathlib import Path

from .learning_loop import ContinuousLearningLoop
from .adaptive_curriculum import build_adaptive_plan


class AdaptiveCurriculumTests(unittest.TestCase):
    def _database(self, root):
        database = root / "study.sqlite3"
        loop = ContinuousLearningLoop(database)
        source = root / "source.jsonl"
        source.write_text(json.dumps({
            "approved_for_study": True, "material_id": "solar",
            "title": "Solar engineering",
            "text": "Photovoltaic cells convert sunlight into electrical energy using semiconductor materials. This produces direct current electricity.",
            "source_url": "https://example.org/pv", "license": "CC-BY-4.0",
            "language": "en",
        }), encoding="utf-8")
        loop.ingest_approved_jsonl(source)
        loop.build_practice()
        with loop._connect() as db:
            db.execute("""CREATE TABLE generated_practice_attempts (
                task_id TEXT NOT NULL, checkpoint_sha256 TEXT NOT NULL,
                answer TEXT NOT NULL, generated_tokens INTEGER NOT NULL,
                created_at TEXT NOT NULL, PRIMARY KEY(task_id, checkpoint_sha256))""")
            db.execute("""CREATE TABLE generated_practice_review (
                task_id TEXT NOT NULL, checkpoint_sha256 TEXT NOT NULL,
                status TEXT NOT NULL, reviewer_score INTEGER, reviewer_notes TEXT,
                evaluation_json TEXT, PRIMARY KEY(task_id, checkpoint_sha256))""")
        return database, loop

    def test_only_owner_approved_scores_drive_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            database, loop = self._database(Path(tmp))
            task = loop.next_tasks(limit=1)[0]
            with loop._connect() as db:
                db.execute("INSERT INTO generated_practice_review VALUES(?,?,?,?,?,?)",
                           (task["task_id"], "a" * 64, "pending_owner_review", 12,
                            "teacher score is not owner approval", "{}"))
            plan = build_adaptive_plan(database=database)
            item = next(x for x in plan["objectives"] if x["task_id"] == task["task_id"])
            self.assertEqual(item["priority"], "unreviewed")
            self.assertIsNone(item["owner_review_score"])

    def test_low_owner_score_prioritises_reinforcement(self):
        with tempfile.TemporaryDirectory() as tmp:
            database, loop = self._database(Path(tmp))
            task = loop.next_tasks(limit=1)[0]
            with loop._connect() as db:
                db.execute("INSERT INTO generated_practice_review VALUES(?,?,?,?,?,?)",
                           (task["task_id"], "b" * 64, "approved", 42,
                            "owner-reviewed correction", "{}"))
            plan = build_adaptive_plan(database=database)
            item = next(x for x in plan["objectives"] if x["task_id"] == task["task_id"])
            self.assertEqual(item["priority"], "high")
            self.assertEqual(item["owner_review_score"], 42)
            self.assertFalse(plan["training_started"])

    def test_high_owner_score_recommends_advanced_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            database, loop = self._database(Path(tmp))
            task = loop.next_tasks(limit=1)[0]
            with loop._connect() as db:
                db.execute("INSERT INTO generated_practice_review VALUES(?,?,?,?,?,?)",
                           (task["task_id"], "c" * 64, "approved", 91,
                            "strong answer", "{}"))
            plan = build_adaptive_plan(database=database)
            item = next(x for x in plan["objectives"] if x["task_id"] == task["task_id"])
            self.assertEqual(item["priority"], "advance")
            self.assertIn("harder transfer", item["recommended_next_step"])

    def test_rejects_invalid_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            database, _ = self._database(Path(tmp))
            with self.assertRaises(ValueError):
                build_adaptive_plan(database=database, limit=0)


if __name__ == "__main__":
    unittest.main()
