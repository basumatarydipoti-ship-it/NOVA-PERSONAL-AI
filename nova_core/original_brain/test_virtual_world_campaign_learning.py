import json
import tempfile
import unittest
from pathlib import Path

from .virtual_world_campaign_learning import (
    MultiDaySolarQLearner, campaign_state_key, evaluate_campaign,
)
from .virtual_world_multiday import MultiDaySolarWorld


class MultiDaySolarLearningTests(unittest.TestCase):
    def test_state_key_uses_public_observation(self):
        obs = MultiDaySolarWorld(seed=1).observe()
        self.assertIn("unknown", campaign_state_key(obs))

    def test_state_key_buckets_weather_for_generalization(self):
        obs = MultiDaySolarWorld(seed=1).observe()
        other = dict(obs)
        obs["weather_today"] = 0.501
        other["weather_today"] = 0.699
        self.assertEqual(campaign_state_key(obs), campaign_state_key(other))

    def test_training_is_reproducible(self):
        a = MultiDaySolarQLearner(seed=9)
        b = MultiDaySolarQLearner(seed=9)
        a.train(episodes=30, seed=9)
        b.train(episodes=30, seed=9)
        self.assertEqual(a.to_dict(), b.to_dict())

    def test_policy_selects_supported_action(self):
        policy = MultiDaySolarQLearner(seed=3)
        self.assertIn(policy.choose(MultiDaySolarWorld(seed=3).observe()), {
            "inspect", "clean_panels", "repair_inverter", "export_energy", "wait"
        })

    def test_evaluation_uses_given_heldout_seeds(self):
        policy = MultiDaySolarQLearner(seed=4)
        policy.train(episodes=50, seed=4)
        result = evaluate_campaign(policy, seeds=[8001, 8002, 8003])
        self.assertEqual(result["episodes"], 3)
        self.assertFalse(result["real_world_controller"])

    def test_checkpoint_round_trip(self):
        policy = MultiDaySolarQLearner(seed=5)
        policy.train(episodes=20, seed=5)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "q.json"
            policy.save(path)
            restored = MultiDaySolarQLearner.from_dict(json.loads(path.read_text()))
            self.assertEqual(policy.to_dict(), restored.to_dict())


if __name__ == "__main__":
    unittest.main()
