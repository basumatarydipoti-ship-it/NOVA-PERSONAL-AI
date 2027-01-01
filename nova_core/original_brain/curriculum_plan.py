"""Create human-reviewable training plans from performance recommendations.

A plan is a proposal only. Building it does not edit the corpus, change stage
weights, approve records, train a model, register a checkpoint, or deploy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .curriculum import CURRICULUM_STAGES
from .curriculum_advisor import CurriculumRecommendation, recommend_curriculum_focus
from .performance import PerformanceEvaluator


_STAGE_TASKS = {
    "language": (
        "Collect reviewed Hindi and English examples for the reported language weakness.",
        "Check spelling, grammar, vocabulary and response fluency on a separate held-out set.",
    ),
    "conversation": (
        "Curate reviewed multi-turn conversations that demonstrate the reported continuity or tone issue.",
        "Evaluate context retention, turn-taking and tone on held-out conversations.",
    ),
    "knowledge": (
        "Curate source-attributed factual examples and examples that correctly express uncertainty.",
        "Evaluate factual correctness, source use and unsupported-claim rate on held-out examples.",
    ),
    "instructions": (
        "Curate examples covering the exact constraints, formats or multi-part requests that failed.",
        "Evaluate constraint satisfaction and output-format correctness on held-out examples.",
    ),
    "reasoning": (
        "Curate worked examples showing evidence selection and the relevant multi-step reasoning skill.",
        "Evaluate correctness and evidence support on held-out problems.",
    ),
}


@dataclass(frozen=True)
class CurriculumStageProposal:
    stage: str
    priority: str
    observation_count: int
    average_rating: float
    reasons: tuple[str, ...]
    data_collection_task: str
    evaluation_task: str
    requires_approved_training_and_eval_records: bool = True


@dataclass(frozen=True)
class CurriculumTrainingPlan:
    proposals: tuple[CurriculumStageProposal, ...]
    approval_required: bool = True
    execution_started: bool = False
    corpus_modified: bool = False
    training_started: bool = False
    deployment_started: bool = False

    def to_dict(self) -> dict:
        """Return a JSON-serializable review document."""
        return {
            "proposals": [asdict(proposal) for proposal in self.proposals],
            "approval_required": self.approval_required,
            "execution_started": self.execution_started,
            "corpus_modified": self.corpus_modified,
            "training_started": self.training_started,
            "deployment_started": self.deployment_started,
            "note": (
                "Proposal only. Review and curate examples separately; each trained "
                "stage must have its own approved held-out evaluation records. "
                "No data or model state was changed."
            ),
        }


def build_curriculum_training_plan(
    evaluator: PerformanceEvaluator,
    *,
    minimum_observations: int = 2,
    rating_threshold: float = 3.5,
    repeated_weakness_threshold: int = 2,
) -> CurriculumTrainingPlan:
    """Turn verified performance patterns into an ordered, approval-gated plan."""
    recommendations = recommend_curriculum_focus(
        evaluator,
        minimum_observations=minimum_observations,
        rating_threshold=rating_threshold,
        repeated_weakness_threshold=repeated_weakness_threshold,
    )
    order = {stage: index for index, (stage, _) in enumerate(CURRICULUM_STAGES)}
    proposals = tuple(
        CurriculumStageProposal(
            stage=item.stage,
            priority=item.priority,
            observation_count=item.observation_count,
            average_rating=item.average_rating,
            reasons=item.reasons,
            data_collection_task=_STAGE_TASKS[item.stage][0],
            evaluation_task=_STAGE_TASKS[item.stage][1],
        )
        for item in sorted(recommendations, key=lambda value: order[value.stage])
    )
    return CurriculumTrainingPlan(proposals=proposals)


__all__ = [
    "CurriculumStageProposal",
    "CurriculumTrainingPlan",
    "build_curriculum_training_plan",
]
