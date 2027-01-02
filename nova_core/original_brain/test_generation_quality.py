"""Tests for generation-collapse diagnostics."""
import unittest

from .generation_quality import assess_generation_quality


class GenerationQualityTests(unittest.TestCase):
    def test_flags_empty_and_tiny_output(self):
        self.assertIn("too_short_or_empty", assess_generation_quality("")["warnings"])
        self.assertIn("too_short_or_empty", assess_generation_quality("नमस्ते")["warnings"])

    def test_flags_repeated_token_loop(self):
        result = assess_generation_quality("hello hello hello hello hello hello hello hello")
        self.assertIn("high_token_repetition", result["warnings"])
        self.assertIn("tail_loop_or_repetition", result["warnings"])

    def test_varied_output_has_no_obvious_collapse(self):
        result = assess_generation_quality(
            "Solar panels convert sunlight into direct current electricity."
        )
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["diagnostic_status"], "no_obvious_collapse_detected")

    def test_diagnostic_does_not_claim_correctness(self):
        result = assess_generation_quality("The moon is made of cheese and shines brightly.")
        self.assertIn("cannot verify factual correctness", result["limitations"])

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(TypeError):
            assess_generation_quality(None)
        with self.assertRaises(ValueError):
            assess_generation_quality("hello", min_tokens=0)
        with self.assertRaises(ValueError):
            assess_generation_quality("hello", max_repeat_ratio=1.5)


if __name__ == "__main__":
    unittest.main()
