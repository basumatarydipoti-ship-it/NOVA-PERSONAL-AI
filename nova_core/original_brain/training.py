"""Explicit offline training and checkpoint evaluation utilities.

Nothing in this module starts automatically. Training requires a curated
consent-approved JSONL dataset and an explicit caller action.
"""
from __future__ import annotations

import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import TokenWindowDataset
from .model import ModelConfig, NovaLanguageModel
from .tokenizer import ByteTokenizer


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 1
    batch_size: int = 8
    learning_rate: float = 3e-4
    seed: int = 17
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")


def train_model(
    dataset_path: str | Path,
    checkpoint_path: str | Path,
    *,
    model_config: ModelConfig | None = None,
    training_config: TrainingConfig | None = None,
) -> dict:
    """Train a fresh small model and atomically save its checkpoint."""
    cfg = training_config or TrainingConfig()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(cfg.device)
    tokenizer = ByteTokenizer()
    model_cfg = model_config or ModelConfig()
    dataset = TokenWindowDataset(
        dataset_path, tokenizer, sequence_length=model_cfg.max_sequence_length
    )
    if not len(dataset):
        raise ValueError("no approved training windows found")
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)
    model = NovaLanguageModel(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    model.train()
    losses: list[float] = []
    for _ in range(cfg.epochs):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(inputs, targets)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("training produced a non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = model.checkpoint_payload()
    payload["training"] = {
        "epochs": cfg.epochs, "steps": len(losses),
        "final_loss": losses[-1], "seed": cfg.seed,
    }
    fd, temporary_name = tempfile.mkstemp(
        prefix=destination.name, suffix=".tmp", dir=str(destination.parent)
    )
    os.close(fd)
    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return payload["training"]
