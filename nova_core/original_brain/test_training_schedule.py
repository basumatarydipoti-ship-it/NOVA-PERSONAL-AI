"""Learning-rate schedule tests for NOVA's offline trainer."""
import unittest

from .training import TrainingConfig, learning_rate_multiplier


class LearningRateScheduleTests(unittest.TestCase):
    def test_constant_schedule_preserves_base_learning_rate(self):
        self.assertEqual(
            learning_rate_multiplier(0, 10, schedule="constant"), 1.0
        )
        self.assertEqual(
            learning_rate_multiplier(9, 10, schedule="constant"), 1.0
        )

    def test_cosine_schedule_warms_up_then_decays_to_floor(self):
        multiplier = lambda step: learning_rate_multiplier(
            step, 6, schedule="cosine", warmup_steps=2, min_ratio=0.1
        )
        self.assertAlmostEqual(multiplier(0), 0.5)
        self.assertAlmostEqual(multiplier(1), 1.0)
        self.assertAlmostEqual(multiplier(2), 1.0)
        self.assertAlmostEqual(multiplier(6), 0.1)

    def test_schedule_validation_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            TrainingConfig(lr_schedule="linear")
        with self.assertRaises(ValueError):
            TrainingConfig(warmup_steps=-1)
        with self.assertRaises(ValueError):
            TrainingConfig(min_learning_rate_ratio=1.1)
        with self.assertRaises(ValueError):
            TrainingConfig(learning_rate=float("nan"))
        with self.assertRaises(ValueError):
            TrainingConfig(weight_decay=float("inf"))
        with self.assertRaises(ValueError):
            TrainingConfig(max_grad_norm=float("nan"))

    def test_schedule_rejects_invalid_step_inputs(self):
        with self.assertRaises(ValueError):
            learning_rate_multiplier(-1, 5, schedule="cosine")
        with self.assertRaises(ValueError):
            learning_rate_multiplier(0, 0, schedule="cosine")


if __name__ == "__main__":
    unittest.main()
