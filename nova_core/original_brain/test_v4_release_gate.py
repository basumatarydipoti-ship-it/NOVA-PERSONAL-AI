"""Tests for the evidence-only V4 release gate."""
import unittest

from .v4_release_gate import (
    REQUIRED_BENCHMARKS, REQUIRED_REVIEWS, V4ReleaseEvidence, evaluate_v4_release,
)

class V4ReleaseGateTests(unittest.TestCase):
    def evidence(self, **changes):
        values = dict(
            model_checkpoint_sha256="a" * 64, tokenizer_sha256="b" * 64,
            training_dataset_sha256="c" * 64, heldout_dataset_sha256="d" * 64,
            training_run_id="real-run-001",
            benchmark_passes={name: True for name in REQUIRED_BENCHMARKS},
            review_passes={name: True for name in REQUIRED_REVIEWS},
            independent_inference_verified=True,
            production_isolation_verified=True,
            fallback_and_rollback_verified=True, owner_approval=False,
        )
        values.update(changes)
        return V4ReleaseEvidence(**values)

    def test_complete_evidence_qualifies_only_for_owner_review(self):
        report = evaluate_v4_release(self.evidence())
        self.assertTrue(report.qualified_for_owner_review)
        self.assertEqual(report.status, "qualified_for_owner_review")
        self.assertFalse(report.production_switch_allowed)
        self.assertEqual(report.missing, ())
        self.assertEqual(report.failed, ())

    def test_missing_real_training_and_benchmarks_block(self):
        report = evaluate_v4_release(self.evidence(
            model_checkpoint_sha256="", training_run_id="",
            benchmark_passes={"hindi_quality": True},
        ))
        self.assertFalse(report.qualified_for_owner_review)
        self.assertIn("model_checkpoint_sha256", report.missing)
        self.assertIn("training_run_id", report.missing)
        self.assertIn("benchmark:english_quality", report.missing)

    def test_failed_security_or_language_benchmark_blocks(self):
        benchmarks = {name: True for name in REQUIRED_BENCHMARKS}
        benchmarks["hindi_quality"] = False
        reviews = {name: True for name in REQUIRED_REVIEWS}
        reviews["security"] = False
        report = evaluate_v4_release(self.evidence(
            benchmark_passes=benchmarks, review_passes=reviews,
        ))
        self.assertFalse(report.qualified_for_owner_review)
        self.assertIn("benchmark:hindi_quality", report.failed)
        self.assertIn("review:security", report.failed)

    def test_invalid_hash_and_unverified_rollback_block(self):
        report = evaluate_v4_release(self.evidence(
            tokenizer_sha256="not-a-hash", fallback_and_rollback_verified=False,
        ))
        self.assertIn("tokenizer_sha256", report.failed)
        self.assertIn("fallback_and_rollback_verified", report.failed)

    def test_owner_approval_cannot_be_asserted_by_gate(self):
        with self.assertRaises(ValueError):
            evaluate_v4_release(self.evidence(owner_approval=True))

    def test_evidence_fingerprint_is_deterministic(self):
        first = evaluate_v4_release(self.evidence())
        second = evaluate_v4_release(self.evidence())
        self.assertEqual(first.evidence_sha256, second.evidence_sha256)

if __name__ == "__main__":
    unittest.main()