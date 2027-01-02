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
        comparison.write_text(json.dumps({"prompt": "A completely different training prompt."}) + "\n", encoding="utf-8")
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
        comparison.write_text(json.dumps({"prompt": "What is 6 times 7?"}) + "\n", encoding="utf-8")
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



    def test_semantic_rubric_without_evaluator_is_ungraded_not_failed(self):
        row = {"task_id": "reason-1", "domain": "reasoning", "language": "en",
               "task_type": "short_answer", "split": "eval",
               "approved_for_evaluation": True, "grading_mode": "semantic_rubric",
               "prompt": "Explain the result.", "expected_answer": "A grounded explanation.",
               "rubric": "Check correctness, reasoning and evidence.",
               "reference_context": "The source says the result follows from the stated condition."}
        self.dataset.write_text(json.dumps(row) + "\n", encoding="utf-8")
        report = run_heldout_challenge(
            engine=FakeEngine(["It follows from the condition."]),
            dataset_path=self.dataset, report_path=self.root / "semantic.json",
        )
        self.assertEqual(report["ungraded_tasks"], 1)
        self.assertEqual(report["failed_tasks"], 0)
        self.assertEqual(report["semantic_reviewed_tasks"], 0)

    def test_semantic_evaluator_review_is_pending_owner_review(self):
        row = {"task_id": "reason-2", "domain": "reasoning", "language": "hi",
               "task_type": "short_answer", "split": "eval",
               "approved_for_evaluation": True, "grading_mode": "semantic_rubric",
               "prompt": "कारण समझाओ।", "expected_answer": "स्रोत पर आधारित उत्तर।",
               "rubric": "सही कारण और प्रमाण जांचें।",
               "reference_context": "दिया गया तथ्य परिणाम का कारण बताता है।"}
        self.dataset.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        calls = []
        def evaluator(*, row, generated_answer):
            calls.append((row["task_id"], generated_answer))
            return {"score": 82, "correctness": "partly_correct",
                    "feedback": "Some evidence is missing.",
                    "key_missing": ["one condition"],
                    "unsupported_claims": [], "evidence": ["The source states the condition."]}
        report = run_heldout_challenge(
            engine=FakeEngine(["दिया गया तथ्य परिणाम समझाता है।"]),
            dataset_path=self.dataset, report_path=self.root / "semantic-review.json",
            semantic_evaluator=evaluator,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(report["semantic_reviewed_tasks"], 1)
        self.assertEqual(report["semantic_reviews_pending_owner"], 1)
        review = report["results"][0]["semantic_review"]
        self.assertEqual(review["score"], 82)
        self.assertEqual(review["review_status"], "pending_owner_review")
        self.assertFalse(review["approved_for_training"])
        self.assertIsNone(report["results"][0]["passed"])

    def test_semantic_rubric_requires_context_and_rubric(self):
        row = {"task_id": "reason-3", "prompt": "Explain.", "expected_answer": "Because.",
               "grading_mode": "semantic_rubric", "split": "eval",
               "approved_for_evaluation": True, "rubric": "Check reasoning."}
        self.dataset.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reference_context"):
            load_challenge_set(self.dataset)


    def test_numeric_tolerance_mode_is_scored(self):
        row = {"task_id": "math-num", "domain": "math", "language": "en",
               "task_type": "objective", "split": "eval", "approved_for_evaluation": True,
               "grading_mode": "numeric_tolerance", "prompt": "Calculate 3.5 + 2.",
               "expected_answer": "5.5", "expected_numeric": 5.5,
               "absolute_tolerance": 0.0001}
        self.dataset.write_text(json.dumps(row) + "\n", encoding="utf-8")
        report = run_heldout_challenge(
            engine=FakeEngine(["5.50001"]), dataset_path=self.dataset,
            report_path=self.root / "numeric.json")
        self.assertTrue(report["results"][0]["passed"])
        self.assertEqual(report["pass_rate"], 1.0)

    def test_multiple_choice_mode_is_scored(self):
        row = {"task_id": "science-mc", "domain": "science", "language": "hi",
               "task_type": "objective", "split": "eval", "approved_for_evaluation": True,
               "grading_mode": "multiple_choice", "prompt": "सही विकल्प चुनें।",
               "expected_answer": "B", "options": ["A", "B", "C"], "expected_option": "B"}
        self.dataset.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        report = run_heldout_challenge(
            engine=FakeEngine(["Option B"]), dataset_path=self.dataset,
            report_path=self.root / "mc.json")
        self.assertTrue(report["results"][0]["passed"])

    def test_io_cases_grade_predicted_outputs_without_running_code(self):
        row = {"task_id": "coding-io", "domain": "coding", "language": "en",
               "task_type": "objective", "split": "eval", "approved_for_evaluation": True,
               "grading_mode": "io_cases", "prompt": "Predict the outputs for the cases.",
               "expected_answer": "2\nhello",
               "test_cases": [{"input": "1 1", "expected_output": "2"},
                              {"input": "hi", "expected_output": "hello"}]}
        self.dataset.write_text(json.dumps(row) + "\n", encoding="utf-8")
        report = run_heldout_challenge(
            engine=FakeEngine(["2\nhello"]), dataset_path=self.dataset,
            report_path=self.root / "io.json")
        metric = report["results"][0]["metrics"]
        self.assertTrue(metric["passed"])
        self.assertFalse(metric["execution_performed"])


    def test_python_execution_mode_routes_to_isolated_runner(self):
        from unittest.mock import patch
        row = {"task_id": "coding-run", "domain": "coding", "language": "en",
               "task_type": "objective", "split": "eval", "approved_for_evaluation": True,
               "grading_mode": "python_execution", "prompt": "Write a program that prints 42.",
               "expected_answer": "print(42)",
               "sandbox_image_digest": "python@sha256:" + "a" * 64,
               "test_cases": [{"input": "", "expected_output": "42"}]}
        self.dataset.write_text(json.dumps(row) + "\n", encoding="utf-8")
        fake_result = {"passed": True, "case_accuracy": 1.0, "execution_performed": True,
                       "sandbox": "docker-isolated-no-network-no-mounts", "results": []}
        with patch("nova_core.original_brain.heldout_challenge.run_python_io_cases",
                   return_value=fake_result) as execute:
            report = run_heldout_challenge(
                engine=FakeEngine(["print(42)"]), dataset_path=self.dataset,
                report_path=self.root / "sandbox.json")
        execute.assert_called_once()
        self.assertTrue(report["results"][0]["passed"])
        self.assertTrue(report["results"][0]["metrics"]["execution_performed"])

    def test_python_execution_requires_digest_and_cases(self):
        row = {"task_id": "coding-run-invalid", "prompt": "Write code.",
               "expected_answer": "print(1)", "grading_mode": "python_execution",
               "split": "eval", "approved_for_evaluation": True}
        self.dataset.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "sandbox_image_digest"):
            load_challenge_set(self.dataset)

if __name__ == "__main__":
    unittest.main()
