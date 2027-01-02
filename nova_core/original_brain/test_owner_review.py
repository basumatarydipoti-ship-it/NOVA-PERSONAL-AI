import json
import tempfile
import unittest
from pathlib import Path

from .learning_loop import ContinuousLearningLoop
from .owner_review import approve_attempt, list_pending


class OwnerReviewTests(unittest.TestCase):
    def _setup(self, root):
        database = root / "study.sqlite3"
        loop = ContinuousLearningLoop(database)
        source = root / "approved.jsonl"
        source.write_text(json.dumps({
            "approved_for_study": True, "material_id": "solar-1",
            "title": "Solar basics",
            "text": "Photovoltaic cells convert sunlight into electrical energy through semiconductor materials. This process produces direct current electricity.",
            "source_url": "https://example.org/solar", "license": "CC-BY-4.0",
            "language": "en",
        }), encoding="utf-8")
        loop.ingest_approved_jsonl(source)
        loop.build_practice()
        task = loop.next_tasks(limit=1)[0]
        digest = "a" * 64
        with loop._connect() as db:
            db.execute("""CREATE TABLE generated_practice_attempts (
                task_id TEXT NOT NULL, checkpoint_sha256 TEXT NOT NULL,
                answer TEXT NOT NULL, generated_tokens INTEGER NOT NULL,
                created_at TEXT NOT NULL, PRIMARY KEY(task_id, checkpoint_sha256))""")
            db.execute("""CREATE TABLE generated_practice_review (
                task_id TEXT NOT NULL, checkpoint_sha256 TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending_semantic_review',
                reviewer_score INTEGER, reviewer_notes TEXT, evaluation_json TEXT,
                PRIMARY KEY(task_id, checkpoint_sha256))""")
            db.execute("INSERT INTO generated_practice_attempts VALUES(?,?,?,?,?)",
                       (task["task_id"], digest, "Sunlight makes electricity.", 7, "now"))
            db.execute("INSERT INTO generated_practice_review VALUES(?,?,?,?,?,?)",
                       (task["task_id"], digest, "pending_owner_review", None, None, None))
        return database, task["task_id"], digest

    def test_lists_pending_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            database, task_id, _ = self._setup(Path(tmp))
            rows = list_pending(database=database)
            self.assertEqual(rows[0]["task_id"], task_id)
            self.assertEqual(rows[0]["status"], "pending_owner_review")

    def test_requires_explicit_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            database, task_id, digest = self._setup(root)
            with self.assertRaises(PermissionError):
                approve_attempt(database=database, task_id=task_id,
                    checkpoint_sha256=digest, corrected_answer="Corrected explanation.",
                    split="train", output_path=root / "review.jsonl")
            self.assertFalse((root / "review.jsonl").exists())

    def test_exports_only_owner_corrected_answer_as_pending_training_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            database, task_id, digest = self._setup(root)
            result = approve_attempt(database=database, task_id=task_id,
                checkpoint_sha256=digest,
                corrected_answer="A photovoltaic cell converts sunlight into electrical energy.",
                split="train", output_path=root / "review.jsonl", owner_score=42, owner_approved=True)
            record = json.loads((root / "review.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "approved_for_review_export_only")
            self.assertTrue(record["owner_approved"])
            self.assertFalse(record["approved_for_training"])\n            self.assertEqual(record["owner_score"], 42)
            self.assertEqual(record["corrected_answer"],
                "A photovoltaic cell converts sunlight into electrical energy.")
            self.assertEqual(list_pending(database=database), [])

    def test_prevents_approving_same_attempt_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            database, task_id, digest = self._setup(root)
            kwargs = dict(database=database, task_id=task_id, checkpoint_sha256=digest,
                corrected_answer="A corrected source-grounded answer.", split="train",
                output_path=root / "review.jsonl", owner_approved=True)
            approve_attempt(**kwargs)
            with self.assertRaisesRegex(ValueError, "not pending"):
                approve_attempt(**kwargs)
            self.assertEqual(len((root / "review.jsonl").read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
