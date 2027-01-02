"""End-to-end acceptance tests for the V2.5–V3.0 software foundations."""
import unittest

from .milestone_acceptance import run_v25_v30_acceptance


class V25V30AcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_v25_v30_acceptance()

    def test_all_six_software_milestones_pass(self):
        self.assertEqual(self.report.status, "passed")
        self.assertEqual(self.report.passed, 6)
        self.assertEqual(self.report.failed, 0)
        self.assertEqual(
            [item.version for item in self.report.checks],
            ["V2.5", "V2.6", "V2.7", "V2.8", "V2.9", "V3.0"],
        )

    def test_every_milestone_has_a_passing_integration_check(self):
        self.assertTrue(all(item.passed for item in self.report.checks), self.report.to_dict())

    def test_synthetic_acceptance_never_claims_model_release_readiness(self):
        self.assertFalse(self.report.trained_model_release_ready)
        self.assertFalse(self.report.production_switch_allowed)
        self.assertTrue(self.report.limitations)

    def test_acceptance_fingerprint_is_stable(self):
        repeated = run_v25_v30_acceptance()
        self.assertEqual(self.report.fingerprint, repeated.fingerprint)


if __name__ == "__main__":
    unittest.main()
