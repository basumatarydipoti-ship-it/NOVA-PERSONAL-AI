import json
import tempfile
import unittest
from pathlib import Path
from nova_core.original_brain.curriculum_validator import validate_files

class CurriculumValidatorTests(unittest.TestCase):
    def write(self, root, name, rows):
        path = root / name
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in rows), encoding="utf-8")
        return path

    def row(self, **changes):
        row = {
            "lesson_id": "hi-1", "batch": "test", "domain": "solar_engineering",
            "language": "hi", "concept_explanation": "सौर ऊर्जा का मूल सिद्धांत।",
            "worked_example": "एक उदाहरण।", "practice_prompt": "गणना करो।",
            "reference_answer": "उत्तर स्पष्ट है।", "split": "curriculum",
            "approved_for_training": False, "approved_for_evaluation": False,
            "owner_review_required": True,
        }
        row.update(changes)
        return row

    def test_accepts_genuine_hindi_pending_lesson(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(Path(tmp), "hi.jsonl", [self.row()])
            result = validate_files([path])
            self.assertTrue(result["valid"], result["errors"])
            self.assertEqual(result["languages"], {"hi": 1})

    def test_rejects_english_text_mislabeled_hindi(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = self.row(language="hi", concept_explanation="Solar power is useful.")
            path = self.write(Path(tmp), "bad.jsonl", [row])
            self.assertFalse(validate_files([path])["valid"])

    def test_rejects_training_approval_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = self.row(approved_for_training=True)
            second = self.row()
            path = self.write(Path(tmp), "bad.jsonl", [first, second])
            errors = validate_files([path])["errors"]
            self.assertTrue(any("approved_for_training" in e for e in errors))
            self.assertTrue(any("duplicate lesson_id" in e for e in errors))

if __name__ == "__main__":
    unittest.main()
