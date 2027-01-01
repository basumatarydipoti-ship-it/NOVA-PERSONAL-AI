"""Advisory controller for choosing NOVA's next model-improvement experiment.

The controller produces a reviewable recommendation only. It never curates,
trains, evaluates, promotes, or deploys a model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from .curriculum_plan import CurriculumTrainingPlan


@dataclass(frozen=True)
class ImprovementRecommendation:
    action: str
    priority: str
    reason: str
    target_stage: str | None = None
    next_step: str = ""
    requires_human_approval: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def recommend_next_improvement(
    plan: CurriculumTrainingPlan,
    comparisons: Iterable[dict] = (),
) -> ImprovementRecommendation:
    """Recommend one next step from a curriculum plan and experiment history.

    A regression takes precedence and prompts investigation before more training.
    Otherwise, the first curriculum proposal is selected in curriculum order.
    """
    if not isinstance(plan, CurriculumTrainingPlan):
        raise TypeError("plan must be a CurriculumTrainingPlan")
    records = list(comparisons)
    if records:
        latest = records[-1]
        if not isinstance(latest, dict):
            raise TypeError("each comparison must be a dictionary")
        outcome = latest.get("outcome")
        if outcome not in {"improved", "regressed", "unchanged"}:
            raise ValueError("comparison outcome must be improved, regressed or unchanged")
        if outcome == "regressed":
            return ImprovementRecommendation(
                action="investigate_regression",
                priority="high",
                reason="The latest candidate had worse held-out loss than its baseline.",
                next_step=(
                    "Inspect the training data, stage, hyperparameters and evaluation "
                    "coverage; do not repeat or promote the candidate until the cause is understood."
                ),
            )
        if outcome == "unchanged":
            return ImprovementRecommendation(
                action="refine_experiment",
                priority="medium",
                reason="The latest candidate did not improve held-out loss.",
                next_step=(
                    "Review whether the approved examples target the measured weakness, "
                    "then design one controlled change for a new candidate."
                ),
            )
        return ImprovementRecommendation(
            action="validate_improvement",
            priority="medium",
            reason="The latest candidate improved held-out loss on its recorded evaluation set.",
            next_step=(
                "Check the candidate against separate approved benchmarks for language, "
                "conversation, knowledge, instructions and reasoning before considering promotion."
            ),
        )

    if plan.proposals:
        proposal = plan.proposals[0]
        return ImprovementRecommendation(
            action="collect_approved_data",
            priority=proposal.priority,
            reason=(
                f"The curriculum plan identifies {proposal.stage} as the first stage "
                "requiring improvement."
            ),
            target_stage=proposal.stage,
            next_step=proposal.data_collection_task + " " + proposal.evaluation_task,
        )

    return ImprovementRecommendation(
        action="collect_verified_feedback",
        priority="low",
        reason="There is no curriculum proposal or experiment result to act on yet.",
        next_step=(
            "Record verified outcomes and concrete weaknesses from representative "
            "NOVA tasks before selecting a training stage."
        ),
    )


__all__ = ["ImprovementRecommendation", "recommend_next_improvement"]
