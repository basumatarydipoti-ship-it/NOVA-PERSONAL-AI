import json
import tempfile
import unittest
from pathlib import Path

from .remediation_practice import (
    build_numeric_practice_variants,
    write_numeric_practice_variants,
)


class RemediationPracticeTests(unittest.TestCase):
    def setUp(self):
        self.template = {
            "template_id": "arith-en-01",
            "practice_template_approved": True,
            "prompt_template": "Calculate {a} plus {b}.",
            "operation": "add",
            "language": "en",
            "domain": "mathematics",
        }

    def test_generates_fresh_practice_only_tasks_deterministically(self):
        first = build_numeric_practice_variants([self.template], variants_per_template=5, seed=9)
        second = build_numeric_practice_variants([self.template], variants_per_template=5, seed=9)
        self.assertEqual(first, second)
        self.assertEqual(first["task_count"], 5)
        self.assertEqual(first["split"], "practice")
        for task in first["tasks"]:
            self.assertEqual(task["split"], "practice")
            self.assertFalse(task["approved_for_evaluation"])
            self.assertFalse(task["approved_for_training"])
            self.assertEqual(task["expected_numeric"],
                             task["operands"]["a"] + task["operands"]["b"])
            self.assertNotIn("expected_numeric", task["prompt"])

    def test_supports_safe_integer_division(self):
        template = dict(self.template, operation="divide",
                        prompt_template="Divide {a} by {b}.")
        report = build_numeric_practice_variants([template], variants_per_template=3)
        for task in report["tasks"]:
            a, b = task["operands"]["a"], task["operands"]["b"]
            self.assertEqual(a % b, 0)
            self.assertEqual(task["expected_numeric"], a // b)

    def test_requires_explicit_approval_and_valid_schema(self):
        pending = dict(self.template, practice_template_approved=False)
        with self.assertRaises(ValueError):
            build_numeric_practice_variants([pending])
        with self.assertRaises(ValueError):
            build_numeric_practice_variants([dict(self.template, operation="power")])
        with self.assertRaises(ValueError):
            build_numeric_practice_variants([dict(self.template, language="xx")])

    def test_writes_jsonl_practice_file(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "templates.jsonl"
            target = Path(temp) / "practice.jsonl"
            source.write_text(json.dumps(self.template) + "\n", encoding="utf-8")
            report = write_numeric_practice_variants(source, target, variants_per_template=2)
            rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(report["task_count"], 2)
            self.assertTrue(all(row["split"] == "practice" for row in rows))


if __name__ == "__main__":
    unittest.main()
