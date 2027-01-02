import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from .approved_training_runner import run_approved_candidate_training


class ApprovedTrainingRunnerTests(unittest.TestCase):
    def test_requires_explicit_owner_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "data.jsonl"
            dataset.write_text("{}\n", encoding="utf-8")
            manifest = root / "approval.json"
            (root / "base.pt").write_bytes(b"placeholder")
            manifest.write_text(json.dumps({"owner_approved": False,
                                            "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                                            "training_stage": "instruction"}), encoding="utf-8")
            with self.assertRaises(PermissionError):
                run_approved_candidate_training(
                    dataset=dataset, manifest=manifest, base_checkpoint=root / "missing.pt",
                    candidate_checkpoint=root / "candidate.pt", report_path=root / "report.json",
                )

    def test_rejects_modified_dataset_after_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "data.jsonl"
            dataset.write_text("{}\n", encoding="utf-8")
            manifest = root / "approval.json"
            manifest.write_text(json.dumps({"owner_approved": True, "dataset_sha256": "bad",
                                            "training_stage": "instruction"}), encoding="utf-8")
            base = root / "base.pt"
            base.write_bytes(b"placeholder")
            with self.assertRaisesRegex(PermissionError, "SHA-256"):
                run_approved_candidate_training(
                    dataset=dataset, manifest=manifest, base_checkpoint=base,
                    candidate_checkpoint=root / "candidate.pt", report_path=root / "report.json",
                )


if __name__ == "__main__":
    unittest.main()
