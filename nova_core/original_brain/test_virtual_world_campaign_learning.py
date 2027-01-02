import json
import tempfile
import unittest
from pathlib import Path

from .virtual_world_campaign_learning import (
    MultiDaySolarQLearner, campaign_state_key, evaluate_campaign,
    evaluate_campaign_difficulty_sweep, evaluate_campaign_stress_profiles,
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

    def test_difficulty_sweep_uses_frozen_policy_and_heldout_seeds(self):
        policy = MultiDaySolarQLearner(seed=11)
        policy.train(episodes=30, seed=11)
        result = evaluate_campaign_difficulty_sweep(policy, seeds=[9101, 9102, 9103])
        self.assertTrue(result["policy_frozen_across_difficulties"])
        self.assertFalse(result["training_per_difficulty"])
        self.assertEqual(result["heldout_seed_count_per_difficulty"], 3)
        self.assertEqual(set(result["difficulties"]), {"1", "2", "3", "4", "5"})
        for item in result["difficulties"].values():
            self.assertEqual(item["learned_policy"]["episodes"], 3)
            self.assertEqual(item["random_baseline"]["episodes"], 3)

    def test_checkpoint_round_trip(self):
        policy = MultiDaySolarQLearner(seed=5)
        policy.train(episodes=20, seed=5)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "q.json"
            policy.save(path)
            restored = MultiDaySolarQLearner.from_dict(json.loads(path.read_text()))
            self.assertEqual(policy.to_dict(), restored.to_dict())


    def test_evaluator_counts_export_attempts_during_grid_outage(self):
        policy = MultiDaySolarQLearner(seed=22)
        policy.choose = lambda obs: "export_energy"
        result = evaluate_campaign(
            policy,
            seeds=[9301],
            stress_profile="prolonged_grid_outage",
        )
        self.assertEqual(result["mean_exported_kwh"], 0.0)
        self.assertEqual(result["export_attempts_during_grid_outage"], 7)
        self.assertEqual(result["export_attempts_before_inspection"], 7)
        self.assertEqual(result["success_rate"], 0.0)

    def test_infeasible_outage_is_reported_separately_from_policy_success(self):
        policy = MultiDaySolarQLearner(seed=31)
        policy.choose = lambda obs: "inspect"
        result = evaluate_campaign(
            policy, seeds=[9401, 9402], stress_profile="prolonged_grid_outage"
        )
        self.assertEqual(result["export_feasible_campaigns"], 0)
        self.assertEqual(result["export_infeasible_campaigns"], 2)
        self.assertIsNone(result["success_rate_on_feasible_campaigns"])

    def test_feasible_baseline_campaigns_get_conditional_success_rate(self):
        policy = MultiDaySolarQLearner(seed=32)
        policy.train(episodes=20, seed=32)
        result = evaluate_campaign(policy, seeds=[9501, 9502, 9503])
        self.assertEqual(
            result["export_feasible_campaigns"] + result["export_infeasible_campaigns"], 3
        )
        self.assertIsNotNone(result["success_rate_on_feasible_campaigns"])

    def test_stress_profile_sweep_keeps_policy_frozen(self):
        policy = MultiDaySolarQLearner(seed=19)
        policy.train(episodes=40, seed=19)
        result = evaluate_campaign_stress_profiles(policy, seeds=[9201, 9202, 9203])
        self.assertTrue(result["policy_frozen_across_profiles"])
        self.assertFalse(result["training_per_profile"])
        self.assertEqual(result["heldout_seed_count_per_profile"], 3)
        self.assertEqual(
            set(result["profiles"]),
            {"severe_weather", "prolonged_grid_outage", "repeated_inverter_faults", "compound_stress"},
        )
        for item in result["profiles"].values():
            self.assertEqual(item["learned_policy"]["episodes"], 3)
            self.assertEqual(item["random_baseline"]["episodes"], 3)
            self.assertFalse(item["learned_policy"]["real_world_controller"])


if __name__ == "__main__":
    unittest.main()
