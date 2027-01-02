import unittest

from .checkpoint_reasoning_eval import TASKS, evaluate_generators, validate_tasks


class FakeGenerator:
    def __init__(self, answers):
        self.answers = answers
        self.index = 0

    def generate(self, prompt, **kwargs):
        answer = self.answers[self.index]
        self.index += 1
        return answer


class CheckpointReasoningEvalTests(unittest.TestCase):
    def test_probe_set_is_bilingual_and_balanced(self):
        validate_tasks(TASKS)
        self.assertEqual(len(TASKS), 20)
        self.assertEqual(sum(t["language"] == "en" for t in TASKS), 10)
        self.assertEqual(sum(t["language"] == "hi" for t in TASKS), 10)

    def test_rejects_invalid_task(self):
        with self.assertRaisesRegex(ValueError, "four non-empty options"):
            validate_tasks([dict(TASKS[0], options=["only one"])])

    def test_scores_baseline_and_candidate_separately(self):
        correct = [t["expected"] for t in TASKS]
        report = evaluate_generators(FakeGenerator(correct.copy()), FakeGenerator(correct.copy()))
        self.assertEqual(report["summary"]["baseline_overall"]["passed"], 20)
        self.assertEqual(report["summary"]["candidate_overall"]["passed"], 20)
        self.assertEqual(report["summary"]["candidate_hi"]["total"], 10)
        self.assertFalse(report["training_data_used"])
        self.assertFalse(report["production_changed"])
        self.assertFalse(report["promotion_attempted"])

    def test_wrong_and_verbose_answers_are_not_accepted(self):
        answers = ["The answer is C"] * len(TASKS)
        report = evaluate_generators(FakeGenerator(answers.copy()), FakeGenerator(answers.copy()))
        self.assertEqual(report["summary"]["baseline_overall"]["passed"], 0)


if __name__ == "__main__":
    unittest.main()
