""""Tests for NOVA's reference-based benchmark harness."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from .benchmark import load_benchmark, run_benchmark
from .model import ModelConfig, NovaLanguageModel


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.checkpoint = self.root / "tiny.pt"
        config = ModelConfig(max_sequence_length=64, width=16, layers=1, heads=2, dropout=0.0)
        torch.manual_seed(7)
        torch.save(NovaLanguageModel(config).checkpoint_payload(), self.checkpoint)

    def tearDown(self):
        self.temp.cleanup()

    def write_cases(self, rows):
        path = self.root / "benchmark.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in rows), encoding="utf-8")
        return path

    def valid_case(self):
        return {
            "prompt": "What is two plus two?",
            "expected_answer": "Four",
            "category": "basic_reasoning",
            "language": "en",
            "required_terms": ["four"],
            "approved_for_evaluation": True,
            "split": "eval",
        }

    def test_loader_accepts_approved_held_out_case(self):
        cases = load_benchmark(self.write_cases([self.valid_case()]))
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["category"], "basic_reasoning")

    def test_loader_rejects_unapproved_or_non_eval_case(self):
        row = self.valid_case()
        row["approved_for_evaluation"] = False
        with self.assertRaisesRegex(ValueError, "not approved"):
            load_benchmark(self.write_cases([row]))

    def test_loader_rejects_duplicate_prompts(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_benchmark(self.write_cases([self.valid_case(), self.valid_case()]))

    def test_runner_returns_summary_and_per_case_review_data(self):
        report = run_benchmark(self.checkpoint, self.write_cases([self.valid_case()]), max_new_tokens=2)
        self.assertEqual(report["summary"]["cases"], 1)
        self.assertIn("exact_match_rate", report["summary"])
        self.assertIn("en", report["by_language"])
        self.assertEqual(len(report["results"]), 1)
        self.assertIn("Human review is required", report["interpretation"])


if __name__ == "__main__":
    unittest.main()
"