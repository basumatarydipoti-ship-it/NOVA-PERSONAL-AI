import unittest

from .learning_from_mistakes import (
    MistakeMemory, ReflectiveSolarQLearner, mistake_reason,
)
from .virtual_world_multiday import MultiDaySolarWorld


class LearningFromMistakesTests(unittest.TestCase):
    def test_feedback_is_classified(self):
        self.assertEqual(
            mistake_reason("Inspection is required before export in this training world."),
            "inspection_required",
        )
        self.assertEqual(mistake_reason("Energy exported; simplified revenue proxy credited."), None)

    def test_repeated_mistake_penalty_transfers_across_days(self):
        world = MultiDaySolarWorld(seed=17)
        obs = world.observe()
        memory = MistakeMemory()
        self.assertEqual(memory.penalty(obs, "export_energy"), 0.0)
        memory.record(obs, "export_energy",
                      "Inspection is required before export in this training world.")
        later = dict(obs)
        later["day"] = 4
        self.assertEqual(memory.penalty(later, "export_energy"), 0.01)
        self.assertEqual(memory.penalty(later, "inspect"), 0.0)

    def test_reflective_training_records_and_serializes_mistakes(self):
        learner = ReflectiveSolarQLearner(seed=5)
        report = learner.train(episodes=80, seed=5)
        self.assertGreater(report["new_mistakes_reviewed"], 0)
        self.assertEqual(report["total_mistake_records"], report["new_mistakes_reviewed"])
        restored = ReflectiveSolarQLearner.from_dict(learner.to_dict())
        self.assertEqual(restored.to_dict(), learner.to_dict())

    def test_reflection_penalty_does_not_override_a_useful_repair_value(self):
        learner = ReflectiveSolarQLearner(seed=9)
        obs = MultiDaySolarWorld(seed=9).observe()
        state = __import__("nova_core.original_brain.virtual_world_campaign_learning", fromlist=["campaign_state_key"]).campaign_state_key(obs)
        values = learner.values(state)
        values["repair_inverter"] = 0.06
        values["inspect"] = 0.02
        for _ in range(20):
            learner.mistakes.record(obs, "repair_inverter",
                                   "Preventive repair was unnecessary at the current health.")
        self.assertEqual(learner.mistakes.penalty(obs, "repair_inverter"), 0.03)
        self.assertEqual(learner.choose(obs), "repair_inverter")

    def test_reflection_does_not_use_hidden_state(self):
        learner = ReflectiveSolarQLearner(seed=8)
        obs = MultiDaySolarWorld(seed=8).observe()
        self.assertIn(learner.choose(obs), {
            "inspect", "clean_panels", "repair_inverter", "export_energy", "wait"
        })

    def test_mistake_penalty_is_bounded(self):
        obs = MultiDaySolarWorld(seed=21).observe()
        memory = MistakeMemory()
        for _ in range(20):
            memory.record(obs, "export_energy",
                          "Inspection is required before export in this training world.")
        self.assertEqual(memory.penalty(obs, "export_energy"), 0.03)

    def test_recurring_fault_feedback_penalizes_repeated_repairs(self):
        world = MultiDaySolarWorld(seed=22, stress_profile="repeated_inverter_faults")
        obs = world.observe()
        inspected = world.step("inspect")
        obs = inspected["observation"]
        result = world.step("repair_inverter")
        self.assertIn("Recurring inverter fault returned after repair", result["feedback"])
        self.assertLessEqual(result["reward"], -0.06)
        self.assertEqual(world.report()["cumulative_reward"], inspected["reward"] + result["reward"])
        memory = MistakeMemory()
        self.assertEqual(memory.record(obs, "repair_inverter", result["feedback"]),
                         "recurring_inverter_fault")
        # Reuse the same public condition on a later day: the memory is designed
        # to transfer across days when the visible context and action match.
        later = dict(obs)
        later["day"] = 4
        self.assertGreater(memory.penalty(later, "repair_inverter"), 0.0)

    def test_training_can_learn_from_repeated_fault_scenario(self):
        learner = ReflectiveSolarQLearner(seed=23)
        report = learner.train(
            episodes=30, seed=23, stress_profiles=("repeated_inverter_faults",)
        )
        self.assertGreater(report["mistake_reasons"].get("recurring_inverter_fault", 0), 0)
        self.assertEqual(report["training_profile_counts"]["repeated_inverter_faults"], 30)


if __name__ == "__main__":
    unittest.main()
