import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from nova_core.original_brain.self_study import (
    AutonomousStudyPlanner,
    SkillGap,
)


class FakeDiscovery:
    def __init__(self):
        self.calls = []

    def search(self, query, *, language=None, limit=10):
        self.calls.append((query, language, limit))
        return [
            SimpleNamespace(
                title=f"{language} resource for {query}",
                resource_url="https://oersi.org/resource/shared",
                description="Open learning resource metadata.",
                language=language,
                license_name="CC BY 4.0",
                license_url="https://creativecommons.org/licenses/by/4.0/",
                provider="Test provider",
                record_id=f"{language}-1",
            )
        ]


class AutonomousStudyPlannerTests(unittest.TestCase):
    def test_prioritises_largest_gap_and_discovers_both_languages(self):
        discovery = FakeDiscovery()
        planner = AutonomousStudyPlanner(discovery)
        plan = planner.build_plan([
            SkillGap("basic algebra", "reasoning", 0.7, 0.8),
            SkillGap("debugging", "instructions", 0.2, 0.9),
        ])
        self.assertEqual(plan["objectives"][0]["skill"], "debugging")
        self.assertEqual({call[1] for call in discovery.calls}, {"hi", "en"})
        self.assertEqual(len(plan["resource_candidates"]), 1)
        self.assertFalse(plan["training_started"])
        self.assertFalse(plan["model_promoted"])
        self.assertFalse(plan["production_changed"])

    def test_invalid_stage_and_empty_gaps_are_rejected(self):
        with self.assertRaises(ValueError):
            SkillGap("reasoning", "unknown", 0.2)
        with self.assertRaises(ValueError):
            AutonomousStudyPlanner(FakeDiscovery()).build_plan([])

    def test_plan_can_be_saved(self):
        planner = AutonomousStudyPlanner(FakeDiscovery())
        plan = planner.build_plan([SkillGap("fractions", "knowledge", 0.3)])
        with tempfile.TemporaryDirectory() as directory:
            target = planner.save_plan(plan, Path(directory) / "study-plan.json")
            self.assertTrue(target.is_file())
            self.assertIn('"autonomous_study_planning"', target.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
