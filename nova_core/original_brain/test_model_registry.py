"""Tests for evaluation-gated local model version management."""
import tempfile
import unittest
from pathlib import Path

from .model_registry import ModelRegistry


class ModelRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.registry = ModelRegistry(self.root / "models.json")
        self.base = self.root / "base.pt"
        self.candidate = self.root / "candidate.pt"
        self.base.write_bytes(b"baseline checkpoint")
        self.candidate.write_bytes(b"candidate checkpoint")

    def tearDown(self):
        self.temp.cleanup()

    def register(self, path, loss, label):
        return self.registry.register(
            path,
            evaluation={"loss": loss, "perplexity": 2.0 + loss, "tokens": 100},
            label=label,
        )

    def test_first_model_requires_explicit_approval_and_becomes_active(self):
        model = self.register(self.base, 1.4, "baseline")
        with self.assertRaises(PermissionError):
            self.registry.promote(model["model_id"])
        promoted = self.registry.promote(model["model_id"], approved=True)
        self.assertEqual(promoted["model_id"], model["model_id"])
        self.assertIsNone(self.registry._load()["previous_model_id"])

    def test_only_lower_held_out_loss_can_be_promoted(self):
        baseline = self.register(self.base, 1.4, "baseline")
        candidate = self.register(self.candidate, 1.2, "candidate")
        self.registry.promote(baseline["model_id"], approved=True)
        comparison = self.registry.compare(candidate["model_id"])
        self.assertTrue(comparison["improved"])
        self.registry.promote(candidate["model_id"], approved=True)
        self.assertEqual(self.registry._load()["active_model_id"], candidate["model_id"])

    def test_worse_candidate_is_rejected(self):
        baseline = self.register(self.base, 1.1, "baseline")
        candidate = self.register(self.candidate, 1.5, "candidate")
        self.registry.promote(baseline["model_id"], approved=True)
        with self.assertRaises(ValueError):
            self.registry.promote(candidate["model_id"], approved=True)

    def test_checkpoint_change_after_evaluation_is_rejected(self):
        candidate = self.register(self.candidate, 1.2, "candidate")
        self.candidate.write_bytes(b"changed after evaluation")
        with self.assertRaises(ValueError):
            self.registry.promote(candidate["model_id"], approved=True)

    def test_rollback_restores_previous_registry_selection(self):
        baseline = self.register(self.base, 1.4, "baseline")
        candidate = self.register(self.candidate, 1.2, "candidate")
        self.registry.promote(baseline["model_id"], approved=True)
        self.registry.promote(candidate["model_id"], approved=True)
        with self.assertRaises(PermissionError):
            self.registry.rollback()
        restored = self.registry.rollback(approved=True)
        self.assertEqual(restored, baseline["model_id"])
        self.assertEqual(self.registry._load()["active_model_id"], baseline["model_id"])

    def test_registration_rejects_invalid_metrics(self):
        with self.assertRaises(ValueError):
            self.registry.register(
                self.base,
                evaluation={"loss": float("nan"), "perplexity": 2.0, "tokens": 10},
                label="invalid",
            )


if __name__ == "__main__":
    unittest.main()
