"""Tests for the evidence-based V1.0 release qualification gate."""
import unittest

from .release_readiness import (
    REQUIRED_EVIDENCE,
    ReleaseEvidence,
    evaluate_release_readiness,
)


def complete_evidence(**overrides):
    values = {
        "checkpoint_sha256": "a" * 64,
        "training_corpus_sha256": "b" * 64,
        "heldout_dataset_sha256": "c" * 64,
        "benchmark_results": {name: True for name in REQUIRED_EVIDENCE},
        "human_evaluation_passed": True,
        "security_review_passed": True,
        "rollback_test_passed": True,
    }
    values.update(overrides)
    return ReleaseEvidence(**values)


class ReleaseReadinessTests(unittest.TestCase):
    def test_complete_evidence_qualifies_only_for_owner_review(self):
        report = evaluate_release_readiness(complete_evidence())
        self.assertTrue(report.qualified_for_owner_review)
        self.assertEqual(report.status, "qualified_for_owner_review")
        self.assertFalse(report.production_switch_allowed)

    def test_missing_benchmark_blocks_gate(self):
        benchmarks = {name: True for name in REQUIRED_EVIDENCE if name != "coding"}
        report = evaluate_release_readiness(
            complete_evidence(benchmark_results=benchmarks)
        )
        self.assertFalse(report.qualified_for_owner_review)
        self.assertIn("benchmark:coding", report.missing_evidence)

    def test_failed_quality_or_safety_evidence_blocks_gate(self):
        benchmarks = {name: True for name in REQUIRED_EVIDENCE}
        benchmarks["reasoning"] = False
        report = evaluate_release_readiness(
            complete_evidence(
                benchmark_results=benchmarks,
                security_review_passed=False,
            )
        )
        self.assertFalse(report.qualified_for_owner_review)
        self.assertIn("benchmark:reasoning", report.failed_evidence)
        self.assertIn("security_review_passed", report.failed_evidence)

    def test_invalid_hash_is_rejected_as_failed_evidence(self):
        report = evaluate_release_readiness(
            complete_evidence(checkpoint_sha256="not-a-sha256")
        )
        self.assertFalse(report.qualified_for_owner_review)
        self.assertIn("checkpoint_sha256", report.failed_evidence)

    def test_evidence_fingerprint_is_deterministic(self):
        first = evaluate_release_readiness(complete_evidence())
        second = evaluate_release_readiness(complete_evidence())
        self.assertEqual(first.evidence_fingerprint, second.evidence_fingerprint)

    def test_fingerprint_changes_when_evidence_changes(self):
        first = evaluate_release_readiness(complete_evidence())
        second = evaluate_release_readiness(
            complete_evidence(human_evaluation_passed=False)
        )
        self.assertNotEqual(first.evidence_fingerprint, second.evidence_fingerprint)

    def test_gate_refuses_to_accept_owner_approval(self):
        with self.assertRaises(ValueError):
            evaluate_release_readiness(complete_evidence(owner_approval=True))

    def test_non_evidence_input_is_rejected(self):
        with self.assertRaises(TypeError):
            evaluate_release_readiness({})


if __name__ == "__main__":
    unittest.main()
