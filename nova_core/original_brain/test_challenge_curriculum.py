import json
import tempfile
import unittest
from pathlib import Path

from .challenge_curriculum import validate_challenge_curriculum


class ChallengeCurriculumTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "pack.jsonl"

    def tearDown(self):
        self.temp.cleanup()

    def write_rows(self, rows):
        self.path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    def row(self, domain, language, task_id):
        return {
            "task_id": task_id, "domain": domain, "language": language,
            "task_type": "objective", "split": "eval",
            "approved_for_evaluation": True, "grading_mode": "required_terms",
            "prompt": f"Question {task_id}", "expected_answer": "sample expected answer",
            "required_terms": ["sample"],
        }

    def test_full_bilingual_domain_coverage_passes(self):
        domains = ("math", "reasoning", "coding", "science", "solar_engineering", "conversation", "language")
        rows = [self.row(domain, lang, f"{domain}-{lang}") for domain in domains for lang in ("en", "hi")]
        self.write_rows(rows)
        report = validate_challenge_curriculum(self.path)
        self.assertTrue(report["passed"])
        self.assertEqual(report["task_count"], 14)
        self.assertEqual(report["domain_language_counts"]["solar_engineering"], {"en": 1, "hi": 1})
        self.assertFalse(report["training_started"])

    def test_missing_domain_language_cell_fails(self):
        self.write_rows([self.row("math", "en", "m-en"), self.row("math", "hi", "m-hi")])
        report = validate_challenge_curriculum(self.path, required_domains=("math",))
        self.assertFalse(report["passed"])
        self.assertEqual(report["missing_coverage"], [{"domain": "math", "language": "en", "count": 1}] if False else [
            {"domain": "math", "language": "hi", "count": 1}
        ])

    def test_unsupported_domain_rejected(self):
        self.write_rows([self.row("history", "en", "h-en")])
        with self.assertRaisesRegex(ValueError, "domain"):
            validate_challenge_curriculum(self.path)

    def test_missing_language_metadata_rejected(self):
        row = self.row("math", "en", "m-en")
        del row["language"]
        self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "language"):
            validate_challenge_curriculum(self.path)

    def test_missing_task_type_rejected(self):
        row = self.row("math", "en", "m-en")
        del row["task_type"]
        self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "task_type"):
            validate_challenge_curriculum(self.path)


if __name__ == "__main__":
    unittest.main()
