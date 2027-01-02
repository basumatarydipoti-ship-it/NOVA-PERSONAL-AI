import json
import tempfile
import unittest
from pathlib import Path

from .challenge_integrity import audit_heldout_isolation


class ChallengeIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.challenge = self.root / "challenge.jsonl"
        self.other = self.root / "train.jsonl"
        self.challenge.write_text(json.dumps({"prompt": "Explain photovoltaic cells."}) + "\n", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_clean_distinct_prompts_pass(self):
        self.other.write_text(json.dumps({"prompt": "Explain wind turbines."}) + "\n", encoding="utf-8")
        report = audit_heldout_isolation(challenge_path=self.challenge,
                                         comparison_dataset_paths=[self.other])
        self.assertTrue(report["passed"])
        self.assertEqual(report["comparisons"][0]["shared_prompt_count"], 0)

    def test_identical_prompt_fails(self):
        self.other.write_text(json.dumps({"instruction": "Explain photovoltaic cells."}) + "\n", encoding="utf-8")
        report = audit_heldout_isolation(challenge_path=self.challenge,
                                         comparison_dataset_paths=[self.other])
        self.assertFalse(report["passed"])
        self.assertEqual(report["overlaps"][0]["shared_prompt_count"], 1)

    def test_identical_file_fails(self):
        self.other.write_bytes(self.challenge.read_bytes())
        report = audit_heldout_isolation(challenge_path=self.challenge,
                                         comparison_dataset_paths=[self.other])
        self.assertFalse(report["passed"])
        self.assertTrue(report["overlaps"][0]["exact_file_match"])


if __name__ == "__main__":
    unittest.main()
