"""Approval-gated triplet training and held-out ranking evaluation."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
from pathlib import Path
from .semantic_memory import SemanticMemoryEncoder, SemanticTrainingConfig
from .semantic_triplet_dataset import SemanticTripletDataset, validate_semantic_triplet_dataset

@dataclass(frozen=True)
class SemanticTripletTrainingReport:
    checkpoint_path: str
    checkpoint_sha256: str
    dataset_sha256: str
    training_losses: tuple[float, ...]
    evaluation_metrics: dict[str, float | int]
    train_triplets: int
    evaluation_triplets: int

def train_semantic_triplet_candidate(
    dataset: SemanticTripletDataset,
    checkpoint_path: str | Path,
    *,
    approved: bool = False,
    config: SemanticTrainingConfig | None = None,
) -> SemanticTripletTrainingReport:
    if approved is not True:
        raise PermissionError("explicit approval is required for semantic triplet training")
    validate_semantic_triplet_dataset(dataset)
    target = Path(checkpoint_path)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite semantic checkpoint: {target}")
    encoder = SemanticMemoryEncoder(config)
    losses = encoder.fit_triplets(dataset.train)
    metrics = encoder.evaluate_triplets(dataset.evaluation)
    encoder.save(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    return SemanticTripletTrainingReport(
        str(target), digest, dataset.dataset_sha256, tuple(losses), metrics,
        len(dataset.train), len(dataset.evaluation),
    )

__all__ = ["SemanticTripletTrainingReport", "train_semantic_triplet_candidate"]
