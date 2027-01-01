"""Tests for verified experience-based performance evaluation."""
import tempfile
import unittest
from pathlib import Path

from .performance import PerformanceEvaluator, PerformanceObservation


class PerformanceEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.evaluator = PerformanceEvaluator(Path(self.temp.name) / "performance.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def add(self, rating, weakness="", category="reasoning"):
        return self.evaluator.record(PerformanceObservation(
            category=category, rating=rating, verified=True, weakness=weakness
        ))

    def test_unverified_outcome_is_not_recorded(self):
        item = PerformanceObservation(category="reasoning", rating=2, verified=False)
        with self.assertRaises(ValueError):
            self.evaluator.record(item)
        self.assertEqual(self.evaluator.list(), [])

    def test_report_identifies_trend_and_repeated_weaknesses(self):
        self.add(2, "missing evidence")
        self.add(3, "unclear explanation")
        self.add(5, "missing evidence")
        report = self.evaluator.report("reasoning")
        self.assertEqual(report.observation_count, 3)
        self.assertEqual(report.earlier_average, 2.5)
        self.assertEqual(report.recent_average, 5.0)
        self.assertEqual(report.trend, "improving")
        self.assertEqual(report.weakness_counts["missing evidence"], 2)

    def test_categories_are_reported_separately(self):
        self.add(5, category="language")
        report = self.evaluator.report("reasoning")
        self.assertEqual(report.observation_count, 0)
        self.assertEqual(report.trend, "insufficient_data")

    def test_rating_and_category_validation(self):
        with self.assertRaises(ValueError):
            PerformanceObservation(category="", rating=3, verified=True)
        with self.assertRaises(ValueError):
            PerformanceObservation(category="reasoning", rating=6, verified=True)
        with self.assertRaises(ValueError):
            self.evaluator.report("")


if __name__ == "__main__":
    unittest.main()
