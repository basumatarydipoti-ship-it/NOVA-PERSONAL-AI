import unittest

from .virtual_world_multiday import ACTIONS, MultiDaySolarWorld


class MultiDaySolarWorldTests(unittest.TestCase):
    def test_world_is_deterministic_for_same_seed(self):
        a = MultiDaySolarWorld(seed=2027, difficulty=3)
        b = MultiDaySolarWorld(seed=2027, difficulty=3)
        self.assertEqual(a.observe(), b.observe())
        self.assertEqual(a.state.weather, b.state.weather)

    def test_campaign_runs_seven_days(self):
        world = MultiDaySolarWorld(seed=11)
        for _ in range(7):
            result = world.step("wait")
        self.assertTrue(result["episode_complete"])
        self.assertEqual(world.report()["days"], 7)
        with self.assertRaises(RuntimeError):
            world.step("wait")

    def test_inspection_reveals_fault_and_grid(self):
        world = MultiDaySolarWorld(seed=17, difficulty=5)
        self.assertEqual(world.observe()["inverter_status"], "unknown")
        world.step("inspect")
        self.assertIn(world.observe()["inverter_status"], {"available", "fault"})
        self.assertIn(world.observe()["grid_status"], {"available", "unavailable"})

    def test_cleaning_cost_is_recorded(self):
        world = MultiDaySolarWorld(seed=1, difficulty=5)
        world.state.soiling_loss = 0.2
        result = world.step("clean_panels")
        self.assertGreater(world.report()["maintenance_cost"], 0)
        self.assertLess(result["reward"], 0.1)

    def test_repair_cost_is_recorded_and_clears_fault(self):
        world = MultiDaySolarWorld(seed=2, difficulty=3)
        world.state.inverter_fault = True
        world.step("repair_inverter")
        self.assertFalse(world.state.inverter_fault)
        self.assertGreater(world.report()["maintenance_cost"], 0)

    def test_export_requires_inspection(self):
        world = MultiDaySolarWorld(seed=4)
        result = world.step("export_energy")
        self.assertEqual(result["energy_exported_kwh"], 0)
        self.assertLess(result["reward"], 0)

    def test_unknown_action_rejected_without_advancing_day(self):
        world = MultiDaySolarWorld(seed=5)
        with self.assertRaises(ValueError):
            world.step("charge_battery")
        self.assertEqual(world.observe()["day"], 1)

    def test_weather_and_degradation_persist_across_days(self):
        world = MultiDaySolarWorld(seed=9, difficulty=4)
        health_before = world.state.inverter_health
        soiling_before = world.state.soiling_loss
        world.step("wait")
        self.assertLess(world.state.inverter_health, health_before)
        self.assertGreaterEqual(world.state.soiling_loss, soiling_before)
        self.assertEqual(world.observe()["day"], 2)
        self.assertGreaterEqual(world.observe()["weather_today"], 0.25)

    def test_supported_actions(self):
        self.assertEqual(set(ACTIONS), {
            "inspect", "clean_panels", "repair_inverter", "export_energy", "wait"
        })


if __name__ == "__main__":
    unittest.main()
