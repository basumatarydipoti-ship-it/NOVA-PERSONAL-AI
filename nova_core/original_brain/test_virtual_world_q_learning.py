import tempfile
import unittest
from pathlib import Path

from .virtual_world_q_learning import (
    TabularSolarQLearner, TrainingConfig, evaluate_difficulty_sweep, evaluate_policy, observation_key,
)


class SolarQLearningTests(unittest.TestCase):
    def test_state_key_uses_only_public_observation(self):
        observation = {
            "inverter_status": "unknown", "grid_status": "unknown",
            "visible_soiling_symptom": "possible", "inspected": False,
            "cleaned": False, "repaired": False, "remaining_actions": 5,
        }
        self.assertIn("unknown|unknown|possible", observation_key(observation))

    def test_training_is_reproducible(self):
        config = TrainingConfig(episodes=80, seed=42, difficulty=2)
        first = TabularSolarQLearner(seed=42)
        second = TabularSolarQLearner(seed=42)
        first.train(config)
        second.train(config)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_policy_action_is_supported(self):
        policy = TabularSolarQLearner(seed=1)
        observation = {
            "inverter_status": "unknown", "grid_status": "unknown",
            "visible_soiling_symptom": "not_obvious", "inspected": False,
            "cleaned": False, "repaired": False, "remaining_actions": 5,
        }
        self.assertIn(policy.choose(observation), {
            "inspect", "clean_panels", "repair_inverter", "export_energy", "wait"
        })

    def test_evaluation_is_reproducible_and_uses_given_seeds(self):
        policy = TabularSolarQLearner(seed=7)
        policy.train(TrainingConfig(episodes=100, seed=7))
        first = evaluate_policy(policy, seeds=[9001, 9002, 9003])
        second = evaluate_policy(policy, seeds=[9001, 9002, 9003])
        self.assertEqual(first, second)
        self.assertEqual(first["episodes"], 3)
        self.assertFalse(first["uses_hidden_state"])

    def test_difficulty_sweep_compares_matched_heldout_seeds(self):
        policy = TabularSolarQLearner(seed=11)
        policy.train(TrainingConfig(episodes=120, seed=11, difficulty=2))
        report = evaluate_difficulty_sweep(
            policy, seeds=[9101, 9102, 9103], difficulties=(1, 2, 3, 4, 5)
        )
        self.assertEqual(report["difficulties"], [1, 2, 3, 4, 5])
        self.assertTrue(report["policy_frozen_during_evaluation"])
        self.assertEqual(report["results"]["3"]["learned_policy"]["episodes"], 3)
        self.assertFalse(report["real_world_controller"])

    def test_checkpoint_round_trip(self):
        policy = TabularSolarQLearner(seed=8)
        policy.train(TrainingConfig(episodes=20, seed=8))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            policy.save(path)
            import json
            restored = TabularSolarQLearner.from_dict(json.loads(path.read_text()))
            self.assertEqual(policy.to_dict(), restored.to_dict())

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            TrainingConfig(episodes=0).validate()


if __name__ == "__main__":
    unittest.main()
