import unittest

from .virtual_world_environment import ACTIONS, SolarSiteEnvironment


class SolarSiteEnvironmentTests(unittest.TestCase):
    def test_deterministic_episode(self):
        a = SolarSiteEnvironment(seed=91, difficulty=2)
        b = SolarSiteEnvironment(seed=91, difficulty=2)
        self.assertEqual(a.observe(), b.observe())

    def test_inspection_reveals_hidden_status(self):
        env = SolarSiteEnvironment(seed=17)
        before = env.observe()
        self.assertEqual(before["inverter_status"], "unknown")
        after = env.step("inspect")["observation"]
        self.assertIn(after["inverter_status"], {"available", "fault"})
        self.assertIn(after["grid_status"], {"available", "unavailable"})

    def test_unknown_action_rejected_without_consuming_step(self):
        env = SolarSiteEnvironment(seed=5)
        with self.assertRaises(ValueError):
            env.step("guess")
        self.assertEqual(env.observe()["remaining_actions"], 5)

    def test_repeated_inspection_penalised(self):
        env = SolarSiteEnvironment(seed=7)
        first = env.step("inspect")
        second = env.step("inspect")
        self.assertGreater(first["reward"], second["reward"])

    def test_export_requires_inspection_and_repair(self):
        # Find a deterministic seed with an inverter fault and available grid.
        env = next(
            candidate for seed in range(1000)
            if (candidate := SolarSiteEnvironment(seed=seed)).state.inverter_available is False
            and candidate.state.grid_available is True
        )
        early = env.step("export_energy")
        self.assertLess(early["reward"], 0)
        env.step("inspect")
        repaired = env.step("repair_inverter")
        self.assertTrue(repaired["observation"]["inverter_available"] if "inverter_available" in repaired["observation"] else repaired["observation"]["inverter_status"] == "available")
        result = env.step("export_energy")
        self.assertTrue(result["episode_complete"])
        self.assertGreater(result["observation"]["exported_kwh"], 0)

    def test_action_budget_ends_episode(self):
        env = SolarSiteEnvironment(seed=12)
        for action in ("wait", "wait", "wait", "wait", "wait"):
            result = env.step(action)
        self.assertTrue(result["episode_complete"])
        with self.assertRaises(RuntimeError):
            env.step("inspect")

    def test_supported_action_list(self):
        self.assertEqual(set(ACTIONS), {
            "inspect", "clean_panels", "repair_inverter", "export_energy", "wait"
        })


if __name__ == "__main__":
    unittest.main()
