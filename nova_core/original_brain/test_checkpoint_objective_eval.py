import unittest

from .checkpoint_objective_eval import TASKS, evaluate_generators, validate_tasks


class FakeGenerator:
    def __init__(self, answers):
        self.answers = answers
        self.index = 0

    def generate(self, prompt, **kwargs):
        value = self.answers[self.index]
        self.index += 1
        return value


class CheckpointObjectiveEvalTests(unittest.TestCase):
    def test_task_set_is_bilingual_and_unique(self):
        validate_tasks(TASKS)
        self.assertEqual(len(TASKS), 20)
        self.assertEqual(sum(row["language"] == "en" for row in TASKS), 10)
        self.assertEqual(sum(row["language"] == "hi" for row in TASKS), 10)
        self.assertEqual(len({row["id"] for row in TASKS}), len(TASKS))

    def test_rejects_duplicate_ids_and_invalid_expected_values(self):
        with self.assertRaisesRegex(ValueError, "duplicate id"):
            validate_tasks([TASKS[0], dict(TASKS[0])])
        bad = dict(TASKS[0], expected=True)
        with self.assertRaisesRegex(ValueError, "invalid expected"):
            validate_tasks([bad])

    def test_evaluator_reports_baseline_and_candidate_separately(self):
        answers = [str(row["expected"]) for row in TASKS]
        baseline = FakeGenerator(answers.copy())
        candidate = FakeGenerator(answers.copy())
        report = evaluate_generators(baseline, candidate)
        self.assertEqual(report["task_count"], 20)
        self.assertEqual(report["summary"]["baseline_overall"]["accuracy"], 1.0)
        self.assertEqual(report["summary"]["candidate_overall"]["accuracy"], 1.0)
        self.assertEqual(report["summary"]["candidate_hi"]["total"], 10)
        self.assertFalse(report["training_data_used"])
        self.assertFalse(report["production_changed"])
        self.assertFalse(report["promotion_attempted"])

    def test_wrong_answers_are_counted_not_hidden(self):
        baseline = FakeGenerator(["0"] * len(TASKS))
        candidate = FakeGenerator([str(row["expected"]) for row in TASKS])
        report = evaluate_generators(baseline, candidate)
        self.assertEqual(report["summary"]["baseline_overall"]["passed"], 0)
        self.assertEqual(report["summary"]["candidate_overall"]["passed"], 20)


if __name__ == "__main__":
    unittest.main()
