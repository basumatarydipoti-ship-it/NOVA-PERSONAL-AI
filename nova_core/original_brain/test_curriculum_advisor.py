"""Tests for advisory curriculum recommendations."""
import tempfile
import unittest
from pathlib import Path

from .curriculum_advisor import recommend_curriculum_focus
from .performance import PerformanceEvaluator, PerformanceObservation


class CurriculumAdvisorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.evaluator = PerformanceEvaluator(Path(self.temp.name) / "performance.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def add(self, category, rating, weakness=""):
        self.evaluator.record(PerformanceObservation(
            category=category, rating=rating, verified=True, weakness=weakness
        ))

    def test_low_ratings_recommend_matching_stage(self):
        self.add("reasoning", 2)
        self.add("reasoning", 3)
        result = recommend_curriculum_focus(self.evaluator)
        self.assertEqual([item.stage for item in result], ["reasoning"])
        self.assertEqual(result[0].priority, "medium")
        self.assertIn("evidence", result[0].recommended_focus)

    def test_recurring_weakness_recommends_stage_even_with_good_average(self):
        self.add("general", 5, "missing source citation")
        self.add("general", 5, "missing source citation")
        result = recommend_curriculum_focus(self.evaluator)
        self.assertEqual([item.stage for item in result], ["knowledge"])
        self.assertIn("Recurring weaknesses", result[0].reasons[0])

    def test_unknown_feedback_is_not_guessed_into_a_stage(self):
        self.add("general", 1, "something unusual")
        self.add("general", 1, "something unusual")
        self.assertEqual(recommend_curriculum_focus(self.evaluator), ())

    def test_insufficient_low_rating_data_does_not_trigger(self):
        self.add("language", 1)
        self.assertEqual(recommend_curriculum_focus(self.evaluator), ())

    def test_recommendations_are_advisory_and_do_not_change_observations(self):
        self.add("conversation", 2)
        self.add("conversation", 2)
        before = self.evaluator.list()
        recommend_curriculum_focus(self.evaluator)
        self.assertEqual(self.evaluator.list(), before)

    def test_invalid_thresholds_are_rejected(self):
        with self.assertRaises(ValueError):
            recommend_curriculum_focus(self.evaluator, minimum_observations=0)
        with self.assertRaises(ValueError):
            recommend_curriculum_focus(self.evaluator, rating_threshold=0)
        with self.assertRaises(ValueError):
            recommend_curriculum_focus(self.evaluator, repeated_weakness_threshold=0)


if __name__ == "__main__":
    unittest.main()
