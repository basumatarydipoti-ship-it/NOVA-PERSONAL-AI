import json
import tempfile
import unittest
from pathlib import Path

from .heldout_challenge import load_challenge_set, run_heldout_challenge


class FakeEngine:
    model_info = {"model": "fake-test-model"}

    def __init__(self, answers):
        self.answers = iter(answers)
        self.prompts = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return {"text": next(self.answers)}


class HeldoutChallengeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dataset = self.root / "challenge.jsonl"
        rows = [
            {"task_id": "math-1", "domain": "math", "split": "eval",
             "approved_for_evaluation": True, "grading_mode": "exact_match",
             "prompt": "What is 6 times 7?", "expected_answer": "42"},
            {"task_id": "solar-1", "domain": "solar", "split": "eval",
             "approved_for_evaluation": True, "grading_mode": "required_terms",
             "prompt": "Name two photovoltaic conversion terms.",
             "expected_answer": "photovoltaic effect electrical energy",
             "required_terms": ["photovoltaic effect", "electrical energy"]},
        ]
        self.dataset.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_scores_heldout_tasks_without_leaking_answers_into_prompts(self):
        engine = FakeEngine(["42", "The photovoltaic effect converts sunlight into electrical energy."])
        report = run_heldout_challenge(engine=engine, dataset_path=self.dataset,
                                       report_path=self.root / "report.json")
        self.assertEqual(report["task_count"], 2)
        self.assertEqual(report["passed_tasks"], 2)
        self.assertEqual(report["pass_rate"], 1.0)
        self.assertNotIn("42", engine.prompts[0])
        self.assertFalse(report["semantic_correctness_verified"])
        self.assertFalse(report["checkpoint_changed"])
        self.assertFalse(report["isolation_audit_performed"])
        comparison = self.root / "train.jsonl"
        comparison.write_text(json.dumps({"prompt": "A completely different training prompt."}) + "\\n", encoding="utf-8")
        audited = run_heldout_challenge(
            engine=FakeEngine(["42", "The photovoltaic effect converts sunlight into electrical energy."]),
            dataset_path=self.dataset, report_path=self.root / "audited.json",
            comparison_dataset_paths=[comparison],
        )
        self.assertTrue(audited["isolation_audit"]["passed"])
        saved = json.loads((self.root / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["passed_tasks"], 2)

    def test_overlapping_challenge_dataset_is_rejected(self):
        comparison = self.root / "train.jsonl"
        comparison.write_text(json.dumps({"prompt": "What is 6 times 7?"}) + "\\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overlaps"):
            run_heldout_challenge(
                engine=FakeEngine(["42", "ok"]), dataset_path=self.dataset,
                report_path=self.root / "report.json", comparison_dataset_paths=[comparison],
            )

    def test_wrong_answer_is_scored_as_failure(self):
        engine = FakeEngine(["41", "Solar power is nice."])
        report = run_heldout_challenge(engine=engine, dataset_path=self.dataset,
                                       report_path=self.root / "report.json")
        self.assertEqual(report["passed_tasks"], 0)
        self.assertEqual(report["pass_rate"], 0.0)

    def test_unapproved_or_non_eval_rows_rejected(self):
        row = {"task_id": "x", "prompt": "Question", "expected_answer": "Answer",
               "grading_mode": "exact_match", "split": "train",
               "approved_for_evaluation": False}
        self.dataset.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "evaluation approval"):
            load_challenge_set(self.dataset)

    def test_duplicate_task_ids_rejected(self):
        row = {"task_id": "same", "prompt": "Question", "expected_answer": "Answer",
               "grading_mode": "exact_match", "split": "eval",
               "approved_for_evaluation": True}
        self.dataset.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate task_id"):
            load_challenge_set(self.dataset)

    def test_required_terms_must_be_nonempty(self):
        row = {"task_id": "x", "prompt": "Question", "expected_answer": "Answer",
               "grading_mode": "required_terms", "required_terms": [],
               "split": "eval", "approved_for_evaluation": True}
        self.dataset.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "required_terms"):
            load_challenge_set(self.dataset)


if __name__ == "__main__":
    unittest.main()
