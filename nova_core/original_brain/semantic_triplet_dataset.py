"""Leakage-aware dataset utilities for approved semantic triplets."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, json, random
from typing import Iterable
from .semantic_memory import SemanticTriplet

@dataclass(frozen=True)
class SemanticTripletDataset:
    train: tuple[SemanticTriplet, ...]
    evaluation: tuple[SemanticTriplet, ...]
    dataset_sha256: str

def semantic_triplet_digest(rows: Iterable[SemanticTriplet]) -> str:
    items = list(rows)
    if any(not isinstance(row, SemanticTriplet) for row in items):
        raise TypeError("rows must contain SemanticTriplet records")
    canonical = [{
        "anchor": " ".join(row.anchor.casefold().split()),
        "positive": " ".join(row.positive.casefold().split()),
        "negative": " ".join(row.negative.casefold().split()),
        "source": row.source,
    } for row in sorted(items, key=lambda item: (
        item.anchor.casefold(), item.positive.casefold(), item.negative.casefold(), item.source
    ))]
    return hashlib.sha256(json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def validate_semantic_triplet_dataset(dataset: SemanticTripletDataset) -> None:
    if not isinstance(dataset, SemanticTripletDataset):
        raise TypeError("dataset must be a SemanticTripletDataset")
    if not dataset.train or not dataset.evaluation:
        raise ValueError("training and evaluation triplet partitions must be non-empty")
    rows = dataset.train + dataset.evaluation
    if any(not isinstance(row, SemanticTriplet) or not row.approved for row in rows):
        raise ValueError("all triplets must be approved SemanticTriplet records")
    train_texts = {" ".join(text.casefold().split()) for row in dataset.train for text in (row.anchor, row.positive, row.negative)}
    eval_texts = {" ".join(text.casefold().split()) for row in dataset.evaluation for text in (row.anchor, row.positive, row.negative)}
    if train_texts & eval_texts:
        raise ValueError("training and evaluation triplet text overlap")
    if dataset.dataset_sha256 != semantic_triplet_digest(rows):
        raise ValueError("semantic triplet dataset checksum mismatch")

def build_semantic_triplet_dataset(rows: Iterable[SemanticTriplet], *, evaluation_fraction: float = 0.2, seed: int = 17) -> SemanticTripletDataset:
    items = list(rows)
    if any(not isinstance(row, SemanticTriplet) for row in items):
        raise TypeError("rows must contain SemanticTriplet records")
    if any(not row.approved for row in items):
        raise ValueError("unapproved semantic triplets cannot enter a dataset")
    if not isinstance(evaluation_fraction, (int, float)) or isinstance(evaluation_fraction, bool) or not 0 < evaluation_fraction < 1:
        raise ValueError("evaluation_fraction must be between zero and one")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    unique = {}
    for row in items:
        key = tuple(" ".join(value.casefold().split()) for value in (row.anchor, row.positive, row.negative))
        unique.setdefault(key, row)
    if len(unique) < 2:
        raise ValueError("at least two unique triplets are required")
    parent = {}
    def find(value):
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value
    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[max(left, right)] = min(left, right)
    for row in unique.values():
        texts = [" ".join(value.casefold().split()) for value in (row.anchor, row.positive, row.negative)]
        for value in texts[1:]:
            union(texts[0], value)
    components = {}
    for row in unique.values():
        root = find(" ".join(row.anchor.casefold().split()))
        components.setdefault(root, []).append(row)
    groups = list(components.values())
    if len(groups) < 2:
        raise ValueError("at least two disjoint text components are required")
    random.Random(seed).shuffle(groups)
    count = max(1, min(len(groups) - 1, round(len(groups) * evaluation_fraction)))
    evaluation = tuple(sorted((row for group in groups[:count] for row in group), key=lambda row: (row.anchor.casefold(), row.positive.casefold(), row.negative.casefold())))
    train = tuple(sorted((row for group in groups[count:] for row in group), key=lambda row: (row.anchor.casefold(), row.positive.casefold(), row.negative.casefold())))
    dataset = SemanticTripletDataset(train, evaluation, semantic_triplet_digest(unique.values()))
    validate_semantic_triplet_dataset(dataset)
    return dataset

__all__ = ["SemanticTripletDataset", "semantic_triplet_digest", "validate_semantic_triplet_dataset", "build_semantic_triplet_dataset"]
