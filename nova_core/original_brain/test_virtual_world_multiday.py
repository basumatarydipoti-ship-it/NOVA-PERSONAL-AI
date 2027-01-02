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


    def test_severe_weather_profile_is_persistent_and_deterministic(self):
        a = MultiDaySolarWorld(seed=44, stress_profile="severe_weather")
        b = MultiDaySolarWorld(seed=44, stress_profile="severe_weather")
        self.assertEqual(a.state.weather, b.state.weather)
        self.assertTrue(all(level <= 0.30 for level in a.state.weather))

    def test_prolonged_grid_outage_stays_unavailable(self):
        world = MultiDaySolarWorld(seed=45, stress_profile="prolonged_grid_outage")
        for _ in range(7):
            world.step("inspect")
            self.assertFalse(world.state.grid_available)

    def test_repeated_fault_profile_reintroduces_fault_after_action(self):
        world = MultiDaySolarWorld(seed=46, stress_profile="repeated_inverter_faults")
        world.state.inverter_fault = True
        world.step("repair_inverter")
        self.assertTrue(world.state.inverter_fault)

    def test_compound_stress_combines_low_weather_outage_and_faults(self):
        world = MultiDaySolarWorld(seed=47, stress_profile="compound_stress")
        self.assertFalse(world.state.grid_available)
        self.assertTrue(world.state.inverter_fault)
        self.assertTrue(all(level <= 0.30 for level in world.state.weather))

    def test_unknown_stress_profile_is_rejected(self):
        with self.assertRaises(ValueError):
            MultiDaySolarWorld(seed=48, stress_profile="magic")


if __name__ == "__main__":
    unittest.main()
