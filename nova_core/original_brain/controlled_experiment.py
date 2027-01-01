"""Explicit, approval-gated baseline-to-candidate training experiments."""
from __future__ import annotations

from pathlib import Path

import torch

from .corpus import validate_corpus
from .evaluation import evaluate_checkpoint
from .experiment_tracker import ExperimentTracker
from .model import ModelConfig
from .tokenizer import tokenizer_from_dict
from .training import TrainingConfig, train_model


def run_controlled_experiment(
    dataset_path: str | Path,
    baseline_checkpoint_path: str | Path,
    candidate_checkpoint_path: str | Path,
    tracker_path: str | Path,
    *,
    label: str,
    approved: bool = False,
    training_config: TrainingConfig | None = None,
    evaluation_batch_size: int = 8,
    device: str | None = None,
) -> dict:
    """Train from a baseline and compare both checkpoints on the same held-out corpus.

    Execution is opt-in via approved=True. Existing candidate files are never
    overwritten. This records measurements only; it never registers, promotes,
    deploys, or changes a production model.
    """
    if approved is not True:
        raise PermissionError("explicit approval is required to run a training experiment")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("experiment label is required")
    dataset = Path(dataset_path)
    baseline = Path(baseline_checkpoint_path)
    candidate = Path(candidate_checkpoint_path)
    if not dataset.is_file() or not baseline.is_file():
        raise FileNotFoundError("dataset and baseline checkpoint must exist")
    if candidate.exists():
        raise FileExistsError("candidate checkpoint already exists; choose a new path")
    if candidate.resolve() == baseline.resolve():
        raise ValueError("candidate and baseline checkpoint paths must differ")
    if evaluation_batch_size < 1:
        raise ValueError("evaluation_batch_size must be positive")

    corpus_report = validate_corpus(dataset)
    if corpus_report["errors"]:
        raise ValueError("corpus validation failed: " + "; ".join(corpus_report["errors"]))

    # Continue from the exact baseline architecture and tokenizer.
    payload = torch.load(baseline, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
        raise ValueError("baseline checkpoint is invalid")
    model_config = ModelConfig(**payload["config"])
    tokenizer = tokenizer_from_dict(payload.get("tokenizer"))
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError("baseline tokenizer and model vocabulary sizes do not match")

    cfg = training_config or TrainingConfig()
    selected_device = device or cfg.device
    baseline_metrics = evaluate_checkpoint(
        dataset, baseline, batch_size=evaluation_batch_size, device=selected_device
    )
    training_metrics = train_model(
        dataset,
        candidate,
        model_config=model_config,
        training_config=cfg,
        tokenizer=tokenizer,
        initial_checkpoint_path=baseline,
    )
    candidate_metrics = evaluate_checkpoint(
        dataset, candidate, batch_size=evaluation_batch_size, device=selected_device
    )

    tracker = ExperimentTracker(tracker_path)
    baseline_record = tracker.record_evaluation(
        label=f"{label.strip()} — baseline",
        checkpoint_path=baseline,
        dataset_path=dataset,
        metrics=baseline_metrics,
    )
    candidate_record = tracker.record_evaluation(
        label=f"{label.strip()} — candidate",
        checkpoint_path=candidate,
        dataset_path=dataset,
        metrics=candidate_metrics,
    )
    comparison = tracker.compare(
        baseline_record["evaluation_id"], candidate_record["evaluation_id"]
    )
    return {
        "corpus": corpus_report,
        "training": training_metrics,
        "baseline_evaluation": baseline_metrics,
        "candidate_evaluation": candidate_metrics,
        "comparison": comparison,
        "promoted": False,
        "deployed": False,
    }


__all__ = ["run_controlled_experiment"]
