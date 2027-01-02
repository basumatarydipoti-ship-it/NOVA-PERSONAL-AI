"""Leakage-aware train/validation/test datasets for approved semantic triplets."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, json, os, random, tempfile
from pathlib import Path
from typing import Iterable
from .semantic_memory import SemanticTriplet

@dataclass(frozen=True)
class SemanticTripletDataset:
    train: tuple[SemanticTriplet, ...]
    evaluation: tuple[SemanticTriplet, ...]
    dataset_sha256: str
    validation: tuple[SemanticTriplet, ...] = ()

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
    if not isinstance(dataset.train, tuple) or not isinstance(dataset.evaluation, tuple) or not isinstance(dataset.validation, tuple):
        raise TypeError("train, validation and evaluation partitions must be tuples")
    if not dataset.train or not dataset.evaluation:
        raise ValueError("training and evaluation triplet partitions must be non-empty")
    if not isinstance(dataset.dataset_sha256, str) or len(dataset.dataset_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in dataset.dataset_sha256):
        raise ValueError("dataset_sha256 must be a lowercase SHA-256 hex digest")
    rows = dataset.train + dataset.validation + dataset.evaluation
    if any(not isinstance(row, SemanticTriplet) or not row.approved for row in rows):
        raise ValueError("all triplets must be approved SemanticTriplet records")
    if len({(row.anchor.casefold(), row.positive.casefold(), row.negative.casefold(), row.source) for row in rows}) != len(rows):
        raise ValueError("duplicate triplet records are not allowed")
    partitions = [dataset.train, dataset.validation, dataset.evaluation]
    normalized = [
        {" ".join(text.casefold().split()) for row in part for text in (row.anchor, row.positive, row.negative)}
        for part in partitions
    ]
    if normalized[0] & normalized[1] or normalized[0] & normalized[2] or normalized[1] & normalized[2]:
        raise ValueError("training, validation and evaluation triplet text overlap")
    if dataset.dataset_sha256 != semantic_triplet_digest(rows):
        raise ValueError("semantic triplet dataset checksum mismatch")

def build_semantic_triplet_dataset(
    rows: Iterable[SemanticTriplet], *,
    evaluation_fraction: float = 0.2,
    validation_fraction: float = 0.15,
    seed: int = 17,
) -> SemanticTripletDataset:
    items = list(rows)
    if any(not isinstance(row, SemanticTriplet) for row in items):
        raise TypeError("rows must contain SemanticTriplet records")
    if any(not row.approved for row in items):
        raise ValueError("unapproved semantic triplets cannot enter a dataset")
    for name, fraction in (("evaluation_fraction", evaluation_fraction), ("validation_fraction", validation_fraction)):
        if not isinstance(fraction, (int, float)) or isinstance(fraction, bool) or not 0 < fraction < 1:
            raise ValueError(f"{name} must be between zero and one")
    if evaluation_fraction + validation_fraction >= 1:
        raise ValueError("evaluation and validation fractions must sum to less than one")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    unique = {}
    for row in items:
        key = tuple(" ".join(value.casefold().split()) for value in (row.anchor, row.positive, row.negative))
        unique.setdefault(key, row)
    if len(unique) < 3:
        raise ValueError("at least three unique triplets are required for train/validation/evaluation")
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
    if len(groups) < 3:
        raise ValueError("at least three disjoint text components are required for three-way splitting")
    random.Random(seed).shuffle(groups)
    evaluation_count = max(1, round(len(groups) * evaluation_fraction))
    validation_count = max(1, round(len(groups) * validation_fraction))
    if evaluation_count + validation_count >= len(groups):
        evaluation_count = 1
        validation_count = 1
    evaluation_groups = groups[:evaluation_count]
    validation_groups = groups[evaluation_count:evaluation_count + validation_count]
    train_groups = groups[evaluation_count + validation_count:]
    def flatten(selected):
        return tuple(sorted((row for group in selected for row in group), key=lambda row: (
            row.anchor.casefold(), row.positive.casefold(), row.negative.casefold(), row.source
        )))
    train, validation, evaluation = flatten(train_groups), flatten(validation_groups), flatten(evaluation_groups)
    dataset = SemanticTripletDataset(train, evaluation, semantic_triplet_digest(unique.values()), validation)
    validate_semantic_triplet_dataset(dataset)
    return dataset

def write_semantic_triplets(rows: Iterable[SemanticTriplet], path: str | Path) -> int:
    items = list(rows)
    if any(not isinstance(row, SemanticTriplet) for row in items):
        raise TypeError("rows must contain SemanticTriplet records")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\\n") as handle:
            for row in items:
                handle.write(json.dumps({
                    "anchor": row.anchor, "positive": row.positive, "negative": row.negative,
                    "approved": row.approved, "source": row.source,
                }, ensure_ascii=False, sort_keys=True) + "\\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return len(items)

def load_semantic_triplets(path: str | Path) -> list[SemanticTriplet]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict) or set(value) != {"anchor", "positive", "negative", "approved", "source"}:
                    raise ValueError("record must contain exactly anchor, positive, negative, approved and source")
                rows.append(SemanticTriplet(**value))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid semantic triplet at line {line_number}: {exc}") from exc
    if not rows:
        raise ValueError("semantic triplet file contains no records")
    return rows

__all__ = [
    "SemanticTripletDataset", "semantic_triplet_digest", "validate_semantic_triplet_dataset",
    "build_semantic_triplet_dataset", "write_semantic_triplets", "load_semantic_triplets",
]
