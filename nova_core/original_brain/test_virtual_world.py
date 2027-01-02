import tempfile
import unittest
from pathlib import Path

from .virtual_world import build_world, export_reference_lessons, grade_answer, make_task, world_report


class VirtualWorldTests(unittest.TestCase):
    def test_world_is_deterministic_and_balanced(self):
        first = build_world(seed=17, tasks_per_cell=3)
        self.assertEqual(first, build_world(seed=17, tasks_per_cell=3))
        self.assertEqual(len(first), 18)
        report = world_report(first)
        self.assertEqual(report["domain_counts"], {
            "math": 6, "solar_engineering": 6, "reasoning": 6
        })
        self.assertEqual(report["language_counts"], {"en": 9, "hi": 9})

    def test_numeric_and_solar_answers_are_gradeable(self):
        for domain in ("math", "solar_engineering", "reasoning"):
            task = make_task(domain, seed=1, index=0)
            self.assertTrue(grade_answer(task, task.expected_answer)["passed"])
            self.assertFalse(grade_answer(task, "definitely wrong")["passed"])

    def test_export_is_not_self_approved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lessons.jsonl"
            result = export_reference_lessons(build_world(tasks_per_cell=1), path)
            self.assertEqual(result["records"], 6)
            self.assertFalse(result["approved_for_training"])
            self.assertTrue(all('"approved_for_training": false' in line
                                for line in path.read_text(encoding="utf-8").splitlines()))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            make_task("unknown", seed=1, index=0)
        with self.assertRaises(ValueError):
            build_world(tasks_per_cell=0)


if __name__ == "__main__":
    unittest.main()
