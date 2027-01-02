"""Approved, grouped retrieval benchmarks for NOVA's semantic encoder."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Sequence
from .semantic_memory import SemanticMemoryEncoder
from .semantic_features import normalize_text

@dataclass(frozen=True)
class SemanticBenchmarkCase:
    query: str
    candidates: tuple[str, ...]
    relevant_indices: frozenset[int]
    group: str
    approved: bool
    source: str

    def __post_init__(self):
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("benchmark query must be non-empty")
        if not isinstance(self.candidates, tuple) or not self.candidates:
            raise ValueError("candidates must be a non-empty tuple")
        if any(not isinstance(value, str) or not value.strip() for value in self.candidates):
            raise ValueError("benchmark candidates must be non-empty strings")
        normalized = [normalize_text(value) for value in self.candidates]
        if len(set(normalized)) != len(normalized):
            raise ValueError("benchmark candidates must be unique after normalization")
        if not isinstance(self.relevant_indices, frozenset) or not self.relevant_indices:
            raise ValueError("relevant_indices must be a non-empty frozenset")
        if any(not isinstance(index, int) or isinstance(index, bool) or index < 0 or index >= len(self.candidates) for index in self.relevant_indices):
            raise ValueError("relevant candidate index is out of range")
        if not isinstance(self.group, str) or not self.group.strip():
            raise ValueError("benchmark group is required")
        if self.approved is not True:
            raise ValueError("only approved benchmark cases may be evaluated")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("benchmark provenance source is required")

def semantic_benchmark_digest(cases: Sequence[SemanticBenchmarkCase]) -> str:
    if isinstance(cases, (str, bytes)) or not isinstance(cases, Sequence) or not cases:
        raise ValueError("cases must be a non-empty sequence")
    if any(not isinstance(case, SemanticBenchmarkCase) for case in cases):
        raise TypeError("cases must contain SemanticBenchmarkCase records")
    rows = [{
        "query": normalize_text(case.query),
        "candidates": [normalize_text(value) for value in case.candidates],
        "relevant_indices": sorted(case.relevant_indices),
        "group": case.group,
        "source": case.source,
    } for case in cases]
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def evaluate_semantic_benchmark(
    encoder: SemanticMemoryEncoder,
    cases: Sequence[SemanticBenchmarkCase],
    *,
    k: int = 5,
) -> dict[str, object]:
    """Evaluate retrieval overall and per group without training or changing the encoder."""
    if not isinstance(encoder, SemanticMemoryEncoder) or not encoder.is_trained:
        raise ValueError("a trained semantic encoder is required")
    if isinstance(cases, (str, bytes)) or not isinstance(cases, Sequence) or not cases:
        raise ValueError("cases must be a non-empty sequence")
    if any(not isinstance(case, SemanticBenchmarkCase) for case in cases):
        raise TypeError("cases must contain SemanticBenchmarkCase records")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    buckets: dict[str, list[dict[str, float]]] = {}
    all_rows: list[dict[str, float]] = []
    for case in cases:
        metrics = encoder.evaluate_ranking(
            [case.query], case.candidates, [set(case.relevant_indices)],
            k=min(k, len(case.candidates)),
        )
        row = {key: float(value) for key, value in metrics.items() if key != "queries_evaluated"}
        all_rows.append(row)
        buckets.setdefault(case.group, []).append(row)
    def aggregate(rows: list[dict[str, float]]) -> dict[str, float | int]:
        keys = ("recall_at_k", "precision_at_k", "mrr", "ndcg_at_k", "map_at_k")
        return {**{key: sum(row[key] for row in rows) / len(rows) for key in keys},
                "cases": len(rows), "queries_evaluated": len(rows)}
    return {
        "benchmark_sha256": semantic_benchmark_digest(cases),
        "k": k,
        "overall": aggregate(all_rows),
        "groups": {name: aggregate(rows) for name, rows in sorted(buckets.items())},
        "cases": len(cases),
        "approved_only": True,
        "training_performed": False,
    }

__all__ = ["SemanticBenchmarkCase", "semantic_benchmark_digest", "evaluate_semantic_benchmark"]
