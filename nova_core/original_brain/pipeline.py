"""Validated train -> held-out evaluate -> register workflow."""
from __future__ import annotations

from pathlib import Path

from .corpus import validate_corpus
from .evaluation import evaluate_checkpoint
from .model import ModelConfig
from .model_registry import ModelRegistry
from .tokenizer import ByteTokenizer, BPETokenizer
from .training import TrainingConfig, train_model


def run_training_pipeline(
    corpus_path: str | Path,
    checkpoint_path: str | Path,
    registry_path: str | Path,
    *,
    model_config: ModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    tokenizer: ByteTokenizer | BPETokenizer | None = None,
    label: str = "candidate",
    device: str | None = None,
) -> dict:
    """Validate, train, evaluate and register; never auto-promote or deploy."""
    corpus = validate_corpus(corpus_path)
    if corpus["errors"]:
        raise ValueError("corpus validation failed: " + "; ".join(corpus["errors"]))
    cfg = training_config or TrainingConfig()
    selected_device = device or cfg.device
    training = train_model(
        corpus_path,
        checkpoint_path,
        model_config=model_config,
        training_config=cfg,
        tokenizer=tokenizer,
    )
    evaluation = evaluate_checkpoint(
        corpus_path, checkpoint_path, batch_size=cfg.batch_size, device=selected_device
    )
    registry = ModelRegistry(registry_path)
    registered = registry.register(
        checkpoint_path,
        evaluation=evaluation,
        label=label,
    )
    return {
        "corpus": corpus,
        "training": training,
        "evaluation": evaluation,
        "registered_model": registered,
        "promoted": False,
    }


__all__ = ["run_training_pipeline"]
