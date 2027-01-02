import unittest

from .objective_grading import (
    extract_number, grade_io_cases, grade_multiple_choice, grade_numeric,
)


class ObjectiveGradingTests(unittest.TestCase):
    def test_numeric_tolerance(self):
        result = grade_numeric("Answer: 3.14159", 3.1416, absolute_tolerance=0.0001)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["absolute_error"], 0.00001, places=5)

    def test_numeric_rejects_missing_or_nonfinite(self):
        with self.assertRaisesRegex(ValueError, "no parseable"):
            extract_number("not a number")
        with self.assertRaises(ValueError):
            grade_numeric("1e9999", 1.0)

    def test_multiple_choice(self):
        self.assertTrue(grade_multiple_choice("Option C", "C", ["one", "two", "three"])["passed"])
        self.assertFalse(grade_multiple_choice("B", "A", ["one", "two"])["passed"])
        self.assertFalse(grade_multiple_choice("The answer is C", "C", ["one", "two", "three"])["passed"])

    def test_io_cases_are_output_comparison_only(self):
        result = grade_io_cases("2\nhello", [
            {"input": "1 1", "expected_output": "2"},
            {"input": "hi", "expected_output": "hello"},
        ])
        self.assertTrue(result["passed"])
        self.assertFalse(result["execution_performed"])

    def test_io_case_mismatch(self):
        result = grade_io_cases("2\nwrong", [
            {"input": "1 1", "expected_output": "2"},
            {"input": "hi", "expected_output": "hello"},
        ])
        self.assertFalse(result["passed"])
        self.assertEqual(result["case_accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
