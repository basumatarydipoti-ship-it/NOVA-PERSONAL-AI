"""Connect verified performance feedback to NOVA's autonomous study planner.

This creates a reviewable study plan from real, user-verified weaknesses. It
does not treat unverified model self-ratings as evidence and does not approve
resources, add training data, train weights, or promote/deploy a checkpoint.
"""
from __future__ import annotations

from pathlib import Path

from .curriculum_advisor import recommend_curriculum_focus
from .discovery import OERSIDiscovery
from .performance import PerformanceEvaluator
from .self_study import AutonomousStudyPlanner, SkillGap


def build_study_cycle(
    evaluator: PerformanceEvaluator,
    *,
    discovery=None,
    destination: str | Path | None = None,
    minimum_observations: int = 2,
    rating_threshold: float = 3.5,
    repeated_weakness_threshold: int = 2,
    resources_per_language: int = 3,
) -> dict:
    """Diagnose verified outcomes, discover resources, and optionally save plan."""
    if not isinstance(evaluator, PerformanceEvaluator):
        raise TypeError("evaluator must be a PerformanceEvaluator")
    recommendations = recommend_curriculum_focus(
        evaluator,
        minimum_observations=minimum_observations,
        rating_threshold=rating_threshold,
        repeated_weakness_threshold=repeated_weakness_threshold,
    )
    if not recommendations:
        return {
            "mode": "autonomous_study_cycle",
            "status": "insufficient_evidence",
            "message": (
                "No mapped weakness met the verified-observation threshold. "
                "Collect more user-verified outcomes before choosing what to study."
            ),
            "recommendations": [],
            "objectives": [],
            "resource_candidates": [],
            "training_started": False,
            "model_promoted": False,
            "production_changed": False,
        }

    gaps = []
    for item in recommendations:
        score = min(1.0, max(0.0, item.average_rating / 5.0))
        if score >= 0.8 and any("Recurring weaknesses" in reason for reason in item.reasons):
            score = 0.79
        gaps.append(SkillGap(
            skill=item.recommended_focus,
            stage=item.stage,
            score=score,
            target_score=0.8,
            evidence=" ".join(item.reasons),
        ))

    planner = AutonomousStudyPlanner(discovery or OERSIDiscovery())
    plan = planner.build_plan(gaps, resources_per_language=resources_per_language)
    plan["mode"] = "autonomous_study_cycle"
    plan["status"] = "plan_created"
    plan["diagnosis"] = [
        {
            "stage": item.stage,
            "priority": item.priority,
            "observation_count": item.observation_count,
            "average_rating": item.average_rating,
            "reasons": list(item.reasons),
            "recommended_focus": item.recommended_focus,
        }
        for item in recommendations
    ]
    if destination is not None:
        plan["saved_to"] = str(planner.save_plan(plan, destination))
    return plan


__all__ = ["build_study_cycle"]
