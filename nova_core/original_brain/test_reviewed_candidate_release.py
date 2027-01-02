import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .reviewed_candidate_release import train_reviewed_candidate_and_benchmark
from .candidate_validation import DEFAULT_BENCHMARKS


class ReviewedCandidateReleaseTests(unittest.TestCase):
    def _files(self, root):
        dataset = root / "train.jsonl"
        dataset.write_text('{"approved_for_training":true}\\n', encoding="utf-8")
        manifest = root / "manifest.json"
        digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
        manifest.write_text(json.dumps({"owner_approved": True, "dataset_sha256": digest,
                                        "training_stage": "instruction"}), encoding="utf-8")
        benchmarks = {}
        stages = {}
        for index, name in enumerate(DEFAULT_BENCHMARKS):
            path = root / f"{name}.jsonl"
            path.write_text(f'{{"benchmark":"{name}","index":{index}}}\\n', encoding="utf-8")
            benchmarks[name] = path
            stages[name] = "instruction"
        return dataset, manifest, benchmarks, stages

    def _call(self, root, dataset, manifest, benchmarks, stages, owner_approved=True):
        return train_reviewed_candidate_and_benchmark(
            dataset=dataset, manifest=manifest, base_checkpoint=root / "base.pt",
            candidate_checkpoint=root / "candidate.pt", training_report=root / "training.json",
            benchmark_datasets=benchmarks, benchmark_stages=stages,
            tracker_db=root / "tracker.sqlite", report_path=root / "release.json",
            owner_approved=owner_approved,
        )

    def test_requires_explicit_owner_approval_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset, manifest, benchmarks, stages = self._files(root)
            with patch("nova_core.original_brain.reviewed_candidate_release.run_approved_candidate_training") as train:
                with self.assertRaises(PermissionError):
                    self._call(root, dataset, manifest, benchmarks, stages, owner_approved=False)
                train.assert_not_called()

    def test_rejects_training_data_reused_as_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset, manifest, benchmarks, stages = self._files(root)
            benchmarks[DEFAULT_BENCHMARKS[0]] = dataset
            with patch("nova_core.original_brain.reviewed_candidate_release.run_approved_candidate_training") as train:
                with self.assertRaisesRegex(ValueError, "training data"):
                    self._call(root, dataset, manifest, benchmarks, stages)
                train.assert_not_called()

    def test_trains_then_runs_all_five_domain_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset, manifest, benchmarks, stages = self._files(root)
            training = {"status": "candidate_trained", "production_changed": False}
            gate = {"eligible_for_human_review": True, "validation": {"passed": True},
                    "promotion": "not_attempted", "production_changed": False}
            with patch("nova_core.original_brain.reviewed_candidate_release.run_approved_candidate_training",
                       return_value=training) as train, patch(
                "nova_core.original_brain.reviewed_candidate_release.evaluate_benchmark_suite",
                return_value=gate,
            ) as evaluate:
                result = self._call(root, dataset, manifest, benchmarks, stages)
            train.assert_called_once()
            evaluate.assert_called_once()
            self.assertTrue(result["eligible_for_human_release_review"])
            self.assertEqual(result["promotion"], "not_attempted")
            self.assertFalse(result["production_changed"])
            self.assertTrue((root / "release.json").is_file())


if __name__ == "__main__":
    unittest.main()
