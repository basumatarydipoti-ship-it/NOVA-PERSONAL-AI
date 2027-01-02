"""Tests for the V0.8 deterministic capability validation suite."""
import json
import unittest

from .capability_validation import run_capability_suite


class CapabilityValidationSuiteTests(unittest.TestCase):
    def test_full_suite_passes_all_declared_capability_probes(self):
        report = run_capability_suite()
        self.assertEqual(report.status, "passed")
        self.assertEqual(report.failed, 0)
        self.assertEqual(report.passed, report.total)
        self.assertEqual(report.total, 8)
        self.assertTrue(report.eligible_for_human_review)

    def test_report_contains_individual_auditable_results(self):
        report = run_capability_suite()
        names = {item.name for item in report.checks}
        self.assertIn("persistent_memory_restart", names)
        self.assertIn("knowledge_review_boundary", names)
        self.assertIn("structured_conflict_detection", names)
        self.assertIn("agent_confirmation_gate", names)
        self.assertTrue(all(item.details for item in report.checks))

    def test_report_is_json_serializable_and_declares_limitations(self):
        report = run_capability_suite()
        payload = report.to_dict()
        encoded = json.dumps(payload, sort_keys=True)
        self.assertIn("eligible_for_human_review", encoded)
        self.assertIn("generator contract stub", encoded)
        self.assertFalse(payload.get("production_approved", False))

    def test_suite_fingerprint_is_stable_across_runs(self):
        first = run_capability_suite()
        second = run_capability_suite()
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(first.checks, second.checks)


if __name__ == "__main__":
    unittest.main()
