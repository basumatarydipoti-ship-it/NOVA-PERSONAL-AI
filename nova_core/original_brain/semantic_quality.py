"""Auditable ranking, diversification and calibration utilities for semantic retrieval.

These utilities do not train models or claim calibrated probabilities. They
make retrieval decisions measurable and reproducible for offline experiments.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
import re
import unicodedata
from typing import Iterable, Sequence


def _finite(value: object, name: str, low: float, high: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return result


def _normalise(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", _normalise(text), flags=re.UNICODE))


@dataclass(frozen=True)
class RetrievalCandidate:
    memory_id: str
    text: str
    semantic_score: float
    lexical_score: float = 0.0
    group: str = "default"
    active: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.memory_id, str) or not self.memory_id.strip():
            raise ValueError("memory_id is required")
        _normalise(self.text)
        _finite(self.semantic_score, "semantic_score", -1.0, 1.0)
        _finite(self.lexical_score, "lexical_score", 0.0, 1.0)
        if not isinstance(self.group, str) or not self.group.strip():
            raise ValueError("group is required")
        if not isinstance(self.active, bool):
            raise ValueError("active must be a boolean")


@dataclass(frozen=True)
class RetrievalPolicy:
    semantic_weight: float = 0.7
    lexical_weight: float = 0.3
    minimum_score: float = 0.0
    minimum_margin: float = 0.0
    max_results: int = 5
    max_per_group: int | None = None
    diversity_lambda: float = 0.85

    def __post_init__(self) -> None:
        sw = _finite(self.semantic_weight, "semantic_weight", 0.0, 1.0)
        lw = _finite(self.lexical_weight, "lexical_weight", 0.0, 1.0)
        if not math.isclose(sw + lw, 1.0, abs_tol=1e-9):
            raise ValueError("semantic_weight and lexical_weight must sum to one")
        _finite(self.minimum_score, "minimum_score", 0.0, 1.0)
        _finite(self.minimum_margin, "minimum_margin", 0.0, 1.0)
        _finite(self.diversity_lambda, "diversity_lambda", 0.0, 1.0)
        if not isinstance(self.max_results, int) or isinstance(self.max_results, bool) or self.max_results < 1:
            raise ValueError("max_results must be a positive integer")
        if self.max_per_group is not None and (
            not isinstance(self.max_per_group, int) or isinstance(self.max_per_group, bool) or self.max_per_group < 1
        ):
            raise ValueError("max_per_group must be a positive integer or None")


@dataclass(frozen=True)
class RankedCandidate:
    candidate: RetrievalCandidate
    relevance_score: float
    selection_score: float
    rank: int


@dataclass(frozen=True)
class RetrievalDecision:
    query: str
    results: tuple[RankedCandidate, ...]
    accepted: bool
    reason: str
    top_score: float
    top_margin: float
    candidate_count: int
    duplicate_count: int
    inactive_count: int
    trace: tuple[str, ...]


def _overlap(left: str, right: str) -> float:
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def rank_retrieval_candidates(
    query: str,
    candidates: Sequence[RetrievalCandidate],
    policy: RetrievalPolicy | None = None,
) -> RetrievalDecision:
    """Blend scores, deduplicate, diversify and optionally abstain with an audit trace."""
    _normalise(query)
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise TypeError("candidates must be a sequence")
    if any(not isinstance(item, RetrievalCandidate) for item in candidates):
        raise TypeError("candidates must contain RetrievalCandidate records")
    chosen_policy = policy or RetrievalPolicy()
    inactive = sum(not item.active for item in candidates)
    by_text: dict[str, RetrievalCandidate] = {}
    for item in candidates:
        if not item.active:
            continue
        key = _normalise(item.text)
        previous = by_text.get(key)
        score = chosen_policy.semantic_weight * ((item.semantic_score + 1.0) / 2.0) + chosen_policy.lexical_weight * item.lexical_score
        if previous is None:
            by_text[key] = item
        else:
            old = chosen_policy.semantic_weight * ((previous.semantic_score + 1.0) / 2.0) + chosen_policy.lexical_weight * previous.lexical_score
            if score > old or (score == old and item.memory_id < previous.memory_id):
                by_text[key] = item
    unique = list(by_text.values())
    duplicate_count = len(candidates) - inactive - len(unique)

    def relevance(item: RetrievalCandidate) -> float:
        return chosen_policy.semantic_weight * ((item.semantic_score + 1.0) / 2.0) + chosen_policy.lexical_weight * item.lexical_score

    ordered = sorted(unique, key=lambda item: (-relevance(item), item.memory_id))
    top_score = relevance(ordered[0]) if ordered else 0.0
    second_score = relevance(ordered[1]) if len(ordered) > 1 else 0.0
    margin = top_score - second_score
    trace = [
        f"received={len(candidates)}",
        f"active={len(candidates) - inactive}",
        f"deduplicated={duplicate_count}",
        f"unique_active={len(unique)}",
        f"weights=semantic:{chosen_policy.semantic_weight:.3f},lexical:{chosen_policy.lexical_weight:.3f}",
    ]
    if not ordered:
        trace.append("abstain:no_active_candidates")
        return RetrievalDecision(query, (), False, "no_active_candidates", 0.0, 0.0,
                                 len(candidates), duplicate_count, inactive, tuple(trace))
    if top_score < chosen_policy.minimum_score:
        trace.append("abstain:below_minimum_score")
        return RetrievalDecision(query, (), False, "below_minimum_score", top_score, margin,
                                 len(candidates), duplicate_count, inactive, tuple(trace))
    if margin < chosen_policy.minimum_margin:
        trace.append("abstain:ambiguous_top_rank")
        return RetrievalDecision(query, (), False, "ambiguous_top_rank", top_score, margin,
                                 len(candidates), duplicate_count, inactive, tuple(trace))

    selected: list[RetrievalCandidate] = []
    remaining = ordered[:]
    group_counts: dict[str, int] = {}
    while remaining and len(selected) < chosen_policy.max_results:
        eligible = [item for item in remaining if chosen_policy.max_per_group is None
                    or group_counts.get(item.group, 0) < chosen_policy.max_per_group]
        if not eligible:
            break
        def mmr(item: RetrievalCandidate) -> float:
            diversity = max((_overlap(item.text, prior.text) for prior in selected), default=0.0)
            return chosen_policy.diversity_lambda * relevance(item) - (1.0 - chosen_policy.diversity_lambda) * diversity
        best = min(eligible, key=lambda item: (-mmr(item), -relevance(item), item.memory_id))
        selected.append(best)
        group_counts[best.group] = group_counts.get(best.group, 0) + 1
        remaining.remove(best)
    ranked = tuple(RankedCandidate(item, relevance(item), chosen_policy.diversity_lambda * relevance(item) -
                    (1.0 - chosen_policy.diversity_lambda) * max((_overlap(item.text, prior.text)
                    for prior in selected[:index]), default=0.0), index + 1)
                    for index, item in enumerate(selected))
    trace.extend((f"top_score={top_score:.6f}", f"top_margin={margin:.6f}",
                  f"returned={len(ranked)}", f"diversity_lambda={chosen_policy.diversity_lambda:.3f}"))
    return RetrievalDecision(query, ranked, True, "accepted", top_score, margin,
                             len(candidates), duplicate_count, inactive, tuple(trace))


def calibration_report(probabilities: Sequence[float], labels: Sequence[bool], *, bins: int = 10) -> dict[str, object]:
    """Return Brier score and expected calibration error for supplied probabilities."""
    if isinstance(probabilities, (str, bytes)) or not isinstance(probabilities, Sequence) or not probabilities:
        raise ValueError("probabilities must be a non-empty sequence")
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence) or len(labels) != len(probabilities):
        raise ValueError("labels must match probabilities")
    if any(not isinstance(label, bool) for label in labels):
        raise ValueError("labels must contain booleans")
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1 or bins > 100:
        raise ValueError("bins must be an integer from 1 to 100")
    probs = [_finite(value, "probability", 0.0, 1.0) for value in probabilities]
    targets = [1.0 if label else 0.0 for label in labels]
    brier = sum((p - y) ** 2 for p, y in zip(probs, targets)) / len(probs)
    rows = []
    ece = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        members = [(p, y) for p, y in zip(probs, targets)
                   if lower <= p < upper or (index == bins - 1 and p == 1.0)]
        if not members:
            continue
        confidence = sum(p for p, _ in members) / len(members)
        accuracy = sum(y for _, y in members) / len(members)
        ece += len(members) / len(probs) * abs(confidence - accuracy)
        rows.append({"lower": lower, "upper": upper, "count": len(members),
                     "mean_confidence": confidence, "positive_rate": accuracy})
    return {"count": len(probs), "brier_score": brier, "expected_calibration_error": ece,
            "bins": rows, "probabilities_are_model_supplied": True}


def bootstrap_mean_interval(
    values: Sequence[float], *, samples: int = 2000, confidence: float = 0.95, seed: int = 17,
) -> dict[str, float | int]:
    """Deterministic percentile bootstrap interval for a sample mean."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise ValueError("values must be a non-empty sequence")
    data = [_finite(value, "value", -1e300, 1e300) for value in values]
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 100:
        raise ValueError("samples must be an integer of at least 100")
    confidence = _finite(confidence, "confidence", 0.5, 0.999)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(data) for _ in data) / len(data) for _ in range(samples))
    tail = (1.0 - confidence) / 2.0
    lower = means[max(0, min(samples - 1, math.floor(tail * samples)))]
    upper = means[max(0, min(samples - 1, math.ceil((1.0 - tail) * samples) - 1))]
    return {"count": len(data), "samples": samples, "confidence": confidence,
            "mean": sum(data) / len(data), "lower": lower, "upper": upper, "seed": seed}


__all__ = [
    "RetrievalCandidate", "RetrievalPolicy", "RankedCandidate", "RetrievalDecision",
    "rank_retrieval_candidates", "calibration_report", "bootstrap_mean_interval",
]
