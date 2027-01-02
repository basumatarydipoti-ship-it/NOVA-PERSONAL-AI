import unittest

from .agent import AgentToolRegistry
from .virtual_world_agent import build_solar_world_registry, run_solar_world_episode
from .virtual_world_environment import ACTIONS, SolarSiteEnvironment
from .virtual_world_q_learning import TabularSolarQLearner, TrainingConfig


class VirtualWorldAgentTests(unittest.TestCase):
    def test_registry_contains_only_simulator_local_tools(self):
        registry = build_solar_world_registry(SolarSiteEnvironment(seed=10))
        self.assertEqual(
            registry.names(),
            ("solar_world_observe", "solar_world_report", "solar_world_step"),
        )

    def test_registry_rejects_wrong_environment(self):
        with self.assertRaises(TypeError):
            build_solar_world_registry(object())

    def test_agent_runs_policy_through_bounded_agent_loop(self):
        policy = TabularSolarQLearner(seed=3)
        policy.train(TrainingConfig(episodes=300, seed=3))
        result = run_solar_world_episode(policy, seed=90001, difficulty=2)
        self.assertIn(result.status, {"completed", "iteration_limit"})
        self.assertLessEqual(len(result.actions), 5)
        self.assertTrue(set(result.actions).issubset(set(ACTIONS)))
        self.assertTrue(result.report["complete"])

    def test_agent_result_is_deterministic_for_same_policy_and_seed(self):
        policy = TabularSolarQLearner(seed=4)
        policy.train(TrainingConfig(episodes=100, seed=4))
        first = run_solar_world_episode(policy, seed=90123)
        second = run_solar_world_episode(policy, seed=90123)
        self.assertEqual(first, second)

    def test_environment_is_not_exposed_as_external_tool(self):
        registry = build_solar_world_registry(SolarSiteEnvironment(seed=12))
        forbidden = {"http", "browser", "shell", "filesystem", "production"}
        self.assertTrue(forbidden.isdisjoint(set(registry.names())))


if __name__ == "__main__":
    unittest.main()
