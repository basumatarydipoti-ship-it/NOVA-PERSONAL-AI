"""Human-review-only hard-negative mining for semantic memory training."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Sequence
from .semantic_memory import SemanticMemoryEncoder, SemanticPair
from .semantic_features import normalize_text

@dataclass(frozen=True)
class HardNegativeCandidate:
    anchor: str
    candidate: str
    similarity: float
    source: str
    approved: bool = False
    review_required: bool = True

    def __post_init__(self):
        if not isinstance(self.anchor, str) or not self.anchor.strip():
            raise ValueError("anchor must be non-empty")
        if not isinstance(self.candidate, str) or not self.candidate.strip():
            raise ValueError("candidate must be non-empty")
        if not isinstance(self.similarity, (int, float)) or isinstance(self.similarity, bool) or not math.isfinite(self.similarity) or not -1.0 <= self.similarity <= 1.0:
            raise ValueError("similarity must be finite and between -1 and one")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must be non-empty")
        if self.approved is not False or self.review_required is not True:
            raise ValueError("mined candidates must remain unapproved and require review")

def mine_hard_negatives(
    encoder: SemanticMemoryEncoder,
    anchors: Sequence[str],
    candidate_texts: Sequence[str],
    *,
    known_positive_pairs: Sequence[tuple[str, str]] = (),
    limit_per_anchor: int = 3,
    minimum_similarity: float = -1.0,
    source: str = "semantic hard-negative suggestion",
) -> list[HardNegativeCandidate]:
    """Suggest confusing candidates while never approving or training them."""
    if not isinstance(encoder, SemanticMemoryEncoder) or not encoder.is_trained:
        raise ValueError("a trained semantic encoder is required")
    if isinstance(anchors, (str, bytes)) or not isinstance(anchors, Sequence):
        raise TypeError("anchors must be a sequence")
    if isinstance(candidate_texts, (str, bytes)) or not isinstance(candidate_texts, Sequence):
        raise TypeError("candidate_texts must be a sequence")
    if not anchors or not candidate_texts:
        raise ValueError("anchors and candidate_texts must be non-empty")
    if not isinstance(limit_per_anchor, int) or isinstance(limit_per_anchor, bool) or limit_per_anchor < 1:
        raise ValueError("limit_per_anchor must be a positive integer")
    if not isinstance(minimum_similarity, (int, float)) or isinstance(minimum_similarity, bool) or not math.isfinite(minimum_similarity) or not -1 <= minimum_similarity <= 1:
        raise ValueError("minimum_similarity must be finite and between -1 and 1")
    if isinstance(known_positive_pairs, (str, bytes)) or not isinstance(known_positive_pairs, Sequence):
        raise TypeError("known_positive_pairs must be a sequence")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be non-empty")
    if any(not isinstance(x, str) or not x.strip() for x in (*anchors, *candidate_texts)):
        raise ValueError("all texts must be non-empty strings")
    known = set()
    for pair in known_positive_pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2 or any(not isinstance(x, str) or not x.strip() for x in pair):
            raise ValueError("known_positive_pairs must contain two non-empty texts")
        known.add(tuple(sorted((normalize_text(pair[0]), normalize_text(pair[1])))))
    unique_candidates = list(dict.fromkeys(candidate_texts))
    candidate_vectors = encoder.encode_many(unique_candidates)
    results = []
    seen_anchors = set()
    for anchor in anchors:
        anchor_norm = normalize_text(anchor)
        if anchor_norm in seen_anchors:
            continue
        seen_anchors.add(anchor_norm)
        anchor_vector = encoder.encode(anchor)
        scores = []
        for index, candidate in enumerate(unique_candidates):
            candidate_norm = normalize_text(candidate)
            if candidate_norm == anchor_norm:
                continue
            if tuple(sorted((anchor_norm, candidate_norm))) in known:
                continue
            score = float((anchor_vector * candidate_vectors[index]).sum())
            if score >= minimum_similarity:
                scores.append((score, candidate))
        scores.sort(key=lambda item: (-item[0], item[1].casefold()))
        for score, candidate in scores[:limit_per_anchor]:
            results.append(HardNegativeCandidate(anchor, candidate, score, source))
    return results

def to_unapproved_pairs(candidates: Sequence[HardNegativeCandidate]) -> list[SemanticPair]:
    """Convert suggestions into pending records; approval remains a separate human action."""
    if any(not isinstance(item, HardNegativeCandidate) for item in candidates):
        raise TypeError("candidates must contain HardNegativeCandidate records")
    return [SemanticPair(item.anchor, item.candidate, False, False, item.source) for item in candidates]

__all__ = ["HardNegativeCandidate", "mine_hard_negatives", "to_unapproved_pairs"]
