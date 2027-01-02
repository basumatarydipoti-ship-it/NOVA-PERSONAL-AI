import json
import tempfile
import unittest
from pathlib import Path

import torch

from .benchmark_suite import evaluate_benchmark_suite
from .candidate_validation import DEFAULT_BENCHMARKS
from .model_v2 import NovaLanguageModelV2, NovaV2Config
from .tokenizer import ByteTokenizer, tokenizer_to_dict


class BenchmarkSuiteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        tokenizer = ByteTokenizer()
        config = NovaV2Config(vocab_size=tokenizer.vocab_size, max_sequence_length=96,
                              width=32, layers=1, heads=4)
        model = NovaLanguageModelV2(config)
        self.checkpoint = self.root / "model.pt"
        payload = model.checkpoint_payload()
        payload["tokenizer"] = tokenizer_to_dict(tokenizer)
        torch.save(payload, self.checkpoint)
        self.datasets = {}
        for domain in DEFAULT_BENCHMARKS:
            path = self.root / f"{domain}.jsonl"
            rows = []
            for split in ("train", "validation", "eval"):
                rows.append({
                    "source_title": f"fixture-{domain}",
                    "source_url": f"https://example.org/{domain}/{split}",
                    "license": "CC-BY-4.0",
                    "license_url": "https://example.org/license",
                    "split": split,
                    "approved_for_training": True,
                    "training_stage": "instruction",
                    "prompt": f"Explain {domain}.",
                    "response": f"This is a held out {domain} example.",
                    "text": f"Explain {domain}. This is a held out {domain} example.",
                })
            path.write_text("".join(json.dumps(row) + "\\n" for row in rows), encoding="utf-8")
            self.datasets[domain] = path
        self.stages = {name: "instruction" for name in DEFAULT_BENCHMARKS}

    def tearDown(self):
        self.temp.cleanup()

    def test_all_five_domains_are_evaluated_and_reported(self):
        report = evaluate_benchmark_suite(
            baseline_checkpoint=self.checkpoint, candidate_checkpoint=self.checkpoint,
            benchmark_datasets=self.datasets, benchmark_stages=self.stages,
            tracker_db=self.root / "tracker.sqlite3", report_path=self.root / "report.json",
        )
        self.assertEqual(set(report["benchmarks"]), set(DEFAULT_BENCHMARKS))
        self.assertTrue(report["validation"]["passed"])
        self.assertFalse(report["production_changed"])
        self.assertEqual(report["promotion"], "not_attempted")

    def test_missing_domain_fails_closed(self):
        incomplete = dict(self.datasets)
        incomplete.pop("reasoning")
        with self.assertRaisesRegex(ValueError, "exactly the five"):
            evaluate_benchmark_suite(
                baseline_checkpoint=self.checkpoint, candidate_checkpoint=self.checkpoint,
                benchmark_datasets=incomplete, benchmark_stages=self.stages,
                tracker_db=self.root / "tracker.sqlite3", report_path=self.root / "report.json",
            )

    def test_duplicate_dataset_file_is_rejected(self):
        duplicated = dict(self.datasets)
        duplicated["reasoning"] = duplicated["language"]
        with self.assertRaisesRegex(ValueError, "separate dataset"):
            evaluate_benchmark_suite(
                baseline_checkpoint=self.checkpoint, candidate_checkpoint=self.checkpoint,
                benchmark_datasets=duplicated, benchmark_stages=self.stages,
                tracker_db=self.root / "tracker.sqlite3", report_path=self.root / "report.json",
            )


if __name__ == "__main__":
    unittest.main()
