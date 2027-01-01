"""Recommend curriculum focus from verified performance reports.

Recommendations are advisory only: this module never edits curriculum data,
approves examples, starts training, or promotes checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass

from .curriculum import CURRICULUM_STAGES
from .performance import PerformanceEvaluator


_STAGE_DESCRIPTIONS = dict(CURRICULUM_STAGES)
_WEAKNESS_STAGE_TERMS = {
    "language": ("language", "grammar", "vocabulary", "spelling", "translation"),
    "conversation": ("conversation", "dialogue", "turn-taking", "tone", "context", "continuity"),
    "knowledge": ("knowledge", "factual", "fact", "source", "accuracy", "unsupported"),
    "instructions": ("instruction", "format", "constraint", "follow", "requested format"),
    "reasoning": ("reasoning", "evidence", "logic", "comparison", "multi-step", "calculation"),
}
_STAGE_FOCUS = {
    "language": "Review Hindi and English vocabulary, grammar, and sentence-pattern examples.",
    "conversation": "Add reviewed dialogue examples covering context continuity, tone, and turn-taking.",
    "knowledge": "Strengthen source-grounded factual examples and explicit uncertainty handling.",
    "instructions": "Add examples for constraint tracking, exact formats, and multi-part requests.",
    "reasoning": "Add worked examples for evidence use, comparisons, and multi-step problem solving.",
}


@dataclass(frozen=True)
class CurriculumRecommendation:
    stage: str
    priority: str
    observation_count: int
    average_rating: float
    reasons: tuple[str, ...]
    recommended_focus: str


def _stage_for(category: str, weakness: str) -> str | None:
    normalized_category = category.strip().casefold()
    if normalized_category in _STAGE_DESCRIPTIONS:
        return normalized_category
    normalized_weakness = weakness.casefold()
    for stage, terms in _WEAKNESS_STAGE_TERMS.items():
        if any(term in normalized_weakness for term in terms):
            return stage
    return None


def recommend_curriculum_focus(
    evaluator: PerformanceEvaluator,
    *,
    minimum_observations: int = 2,
    rating_threshold: float = 3.5,
    repeated_weakness_threshold: int = 2,
) -> tuple[CurriculumRecommendation, ...]:
    """Return deterministic advisory recommendations from verified outcomes.

    A stage is recommended when its category has enough observations and a
    low average rating, or when a mapped weakness recurs often enough.
    Unmapped categories/weaknesses are deliberately left unassigned.
    """
    if not isinstance(evaluator, PerformanceEvaluator):
        raise TypeError("evaluator must be a PerformanceEvaluator")
    if (not isinstance(minimum_observations, int) or isinstance(minimum_observations, bool)
            or minimum_observations < 1):
        raise ValueError("minimum_observations must be a positive integer")
    if (not isinstance(rating_threshold, (int, float)) or isinstance(rating_threshold, bool)
            or not 1 <= rating_threshold <= 5):
        raise ValueError("rating_threshold must be between 1 and 5")
    if (not isinstance(repeated_weakness_threshold, int) or isinstance(repeated_weakness_threshold, bool)
            or repeated_weakness_threshold < 1):
        raise ValueError("repeated_weakness_threshold must be a positive integer")

    grouped: dict[str, list[tuple[str, int]]] = {}
    category_reports = {}
    for item in evaluator.list():
        stage = _stage_for(item.category, item.weakness)
        if stage is None:
            continue
        grouped.setdefault(stage, []).append((item.category, item.rating))
        category_reports.setdefault(stage, []).append(item)

    recommendations = []
    for stage, observations in grouped.items():
        items = category_reports[stage]
        count = len(observations)
        average = round(sum(rating for _, rating in observations) / count, 3)
        weakness_counts: dict[str, int] = {}
        for item in items:
            label = item.weakness.strip().casefold()
            if label:
                weakness_counts[label] = weakness_counts.get(label, 0) + 1
        repeated = sorted(
            (label for label, total in weakness_counts.items()
             if total >= repeated_weakness_threshold)
        )
        low_rating = count >= minimum_observations and average <= rating_threshold
        if not low_rating and not repeated:
            continue
        reasons = []
        if low_rating:
            reasons.append(
                f"Average verified rating is {average:.3f} across {count} observations."
            )
        if repeated:
            reasons.append("Recurring weaknesses: " + ", ".join(repeated) + ".")
        recommendations.append(CurriculumRecommendation(
            stage=stage,
            priority="high" if low_rating and repeated else "medium",
            observation_count=count,
            average_rating=average,
            reasons=tuple(reasons),
            recommended_focus=_STAGE_FOCUS[stage],
        ))

    recommendations.sort(
        key=lambda item: (
            0 if item.priority == "high" else 1,
            item.average_rating,
            -item.observation_count,
            item.stage,
        )
    )
    return tuple(recommendations)


__all__ = ["CurriculumRecommendation", "recommend_curriculum_focus"]
