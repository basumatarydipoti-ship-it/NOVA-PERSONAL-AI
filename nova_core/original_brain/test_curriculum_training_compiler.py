import json
import tempfile
import unittest
from pathlib import Path

from nova_core.original_brain.curriculum_training_compiler import compile_approved_lessons


class CurriculumTrainingCompilerTests(unittest.TestCase):
    def lesson(self, lesson_id, split, source):
        return {
            "lesson_id": lesson_id, "title": f"Lesson {lesson_id}", "domain": "math",
            "language": "en", "concept_explanation": "A concept explanation with enough detail.",
            "worked_example": "A worked example with a numerical result.",
            "practice_prompt": f"Solve a distinct problem for {lesson_id}.",
            "reference_answer": f"The worked answer for {lesson_id} is explained.",
            "owner_approved": True, "approved_for_training": True, "split": split,
            "source_url": source, "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
        }

    def write_rows(self, path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_requires_explicit_owner_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "lessons.jsonl"
            self.write_rows(source, [self.lesson("a", "train", "https://example.org/a")])
            with self.assertRaises(PermissionError):
                compile_approved_lessons([source], root / "out.jsonl", root / "manifest.json", owner_approved=False)

    def test_compiles_only_reviewed_records_and_writes_bound_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "lessons.jsonl"
            rows = [
                self.lesson("a", "train", "https://example.org/a"),
                self.lesson("b", "validation", "https://example.org/b"),
                self.lesson("c", "eval", "https://example.org/c"),
                {**self.lesson("pending", "train", "https://example.org/pending"), "owner_approved": False},
            ]
            self.write_rows(source, rows)
            with self.assertRaises(PermissionError):
                compile_approved_lessons([source], root / "out.jsonl", root / "manifest.json", owner_approved=True)
            self.write_rows(source, rows[:3])
            manifest = compile_approved_lessons([source], root / "out.jsonl", root / "manifest.json", owner_approved=True)
            self.assertEqual(manifest["records"], 3)
            self.assertEqual(manifest["splits"], {"train": 1, "validation": 1, "eval": 1})
            output = [json.loads(line) for line in (root / "out.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["training_stage"] == "instruction" for row in output))
            self.assertTrue(all(row["approved_for_training"] is True for row in output))
            self.assertEqual(manifest["dataset_sha256"], __import__("hashlib").sha256((root / "out.jsonl").read_bytes()).hexdigest())

    def test_rejects_shared_source_across_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "lessons.jsonl"
            rows = [
                self.lesson("a", "train", "https://example.org/shared"),
                self.lesson("b", "validation", "https://example.org/shared"),
                self.lesson("c", "eval", "https://example.org/eval"),
            ]
            self.write_rows(source, rows)
            with self.assertRaises(ValueError):
                compile_approved_lessons([source], root / "out.jsonl", root / "manifest.json", owner_approved=True)


if __name__ == "__main__":
    unittest.main()
