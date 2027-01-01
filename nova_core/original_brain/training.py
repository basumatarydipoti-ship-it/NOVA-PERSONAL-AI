"""Explicit offline training and atomic checkpoint utilities for NOVA."""
from __future__ import annotations

import math
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import TokenWindowDataset
from .model import ModelConfig, NovaLanguageModel
from .tokenizer import ByteTokenizer, BPETokenizer, tokenizer_from_dict, tokenizer_to_dict


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 1
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    learning_rate: float = 3e-4
    lr_schedule: str = "constant"
    warmup_steps: int = 0
    min_learning_rate_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seed: int = 17
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be positive")
        numeric_values = (
            self.learning_rate, self.weight_decay, self.max_grad_norm,
            self.min_learning_rate_ratio,
        )
        if not all(math.isfinite(value) for value in numeric_values):
            raise ValueError("training numeric settings must be finite")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning rate must be positive and weight decay non-negative")
        if self.lr_schedule not in {"constant", "cosine"}:
            raise ValueError("lr_schedule must be 'constant' or 'cosine'")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if not 0.0 <= self.min_learning_rate_ratio <= 1.0:
            raise ValueError("min_learning_rate_ratio must be between 0 and 1")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")


def learning_rate_multiplier(
    step: int, total_steps: int, *, schedule: str = "constant",
    warmup_steps: int = 0, min_ratio: float = 0.1,
) -> float:
    """Return the LR multiplier for an optimizer update, indexed from zero."""
    if step < 0 or total_steps < 1 or warmup_steps < 0:
        raise ValueError("step and warmup_steps must be non-negative; total_steps must be positive")
    if schedule not in {"constant", "cosine"}:
        raise ValueError("unsupported learning-rate schedule")
    if not 0.0 <= min_ratio <= 1.0:
        raise ValueError("min_ratio must be between 0 and 1")
    if schedule == "constant":
        return 1.0
    if warmup_steps and step < warmup_steps:
        return min(1.0, (step + 1) / warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def train_model(
    dataset_path: str | Path,
    checkpoint_path: str | Path,
    *,
    model_config: ModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    tokenizer: ByteTokenizer | BPETokenizer | None = None,
    initial_checkpoint_path: str | Path | None = None,
) -> dict:
    """Train a fresh model on approved train records and atomically save it."""
    cfg = training_config or TrainingConfig()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(cfg.device)
    selected_tokenizer = tokenizer or ByteTokenizer()
    model_cfg = model_config or ModelConfig(vocab_size=selected_tokenizer.vocab_size)
    if model_cfg.vocab_size != selected_tokenizer.vocab_size:
        raise ValueError("model vocabulary size must match tokenizer vocabulary size")
    dataset = TokenWindowDataset(
        dataset_path, selected_tokenizer, sequence_length=model_cfg.max_sequence_length, split="train"
    )
    if not len(dataset):
        raise ValueError("no approved training windows found")
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, generator=generator)
    model = NovaLanguageModel(model_cfg).to(device)
    if initial_checkpoint_path is not None:
        previous = torch.load(initial_checkpoint_path, map_location=device, weights_only=True)
        if not isinstance(previous, dict) or previous.get("config") != asdict(model_cfg):
            raise ValueError("initial checkpoint model configuration does not match")
        previous_tokenizer = tokenizer_from_dict(previous.get("tokenizer"))
        if tokenizer_to_dict(previous_tokenizer) != tokenizer_to_dict(selected_tokenizer):
            raise ValueError("initial checkpoint tokenizer does not match")
        model.load_state_dict(previous["state_dict"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    updates_per_epoch = (len(loader) + cfg.gradient_accumulation_steps - 1) // cfg.gradient_accumulation_steps
    planned_steps = updates_per_epoch * cfg.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: learning_rate_multiplier(
            step, planned_steps, schedule=cfg.lr_schedule,
            warmup_steps=cfg.warmup_steps, min_ratio=cfg.min_learning_rate_ratio,
        ),
    )
    epoch_losses: list[float] = []
    total_steps = 0
    total_micro_batches = 0
    total_supervised_tokens = 0
    model.train()
    for _ in range(cfg.epochs):
        epoch_loss_sum = 0.0
        epoch_token_count = 0
        batches = iter(loader)
        while True:
            group = []
            for _ in range(cfg.gradient_accumulation_steps):
                try:
                    group.append(next(batches))
                except StopIteration:
                    break
            if not group:
                break

            group_token_counts = [
                int((targets != -100).sum().item()) for _, targets in group
            ]
            group_tokens = sum(group_token_counts)
            if group_tokens == 0:
                continue

            optimizer.zero_grad(set_to_none=True)
            for (inputs, targets), token_count in zip(group, group_token_counts):
                if token_count == 0:
                    continue
                inputs, targets = inputs.to(device), targets.to(device)
                _, loss = model(inputs, targets)
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError("training produced a non-finite loss")
                # Weight each micro-batch by its share of supervised tokens so
                # accumulated gradients match a single combined token-mean batch.
                weighted_loss = loss * (token_count / group_tokens)
                weighted_loss.backward()
                epoch_loss_sum += float(loss.detach().cpu()) * token_count
                epoch_token_count += token_count
                total_supervised_tokens += token_count
                total_micro_batches += 1

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            if not torch.isfinite(grad_norm):
                raise RuntimeError("training produced non-finite gradients")
            optimizer.step()
            if any(
                not torch.isfinite(parameter).all()
                for parameter in model.parameters()
            ):
                raise RuntimeError("optimizer produced non-finite model parameters")
            scheduler.step()
            total_steps += 1

        if epoch_token_count == 0:
            raise RuntimeError("training epoch contained no supervised target tokens")
        epoch_losses.append(epoch_loss_sum / epoch_token_count)

    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = model.checkpoint_payload()
    payload["tokenizer"] = tokenizer_to_dict(selected_tokenizer)
    payload["training"] = {
        "epochs": cfg.epochs,
        "steps": total_steps,
        "micro_batches": total_micro_batches,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "final_loss": epoch_losses[-1],
        "epoch_losses": epoch_losses,
        "seed": cfg.seed,
        "examples": len(dataset),
        "supervised_tokens": total_supervised_tokens,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "device": str(device),
        "optimizer": "AdamW",
        "learning_rate": cfg.learning_rate,
        "lr_schedule": cfg.lr_schedule,
        "warmup_steps": cfg.warmup_steps,
        "min_learning_rate_ratio": cfg.min_learning_rate_ratio,
        "final_learning_rate": optimizer.param_groups[0]["lr"],
        "planned_steps": planned_steps,
        "weight_decay": cfg.weight_decay,
        "tokenizer_format": payload["tokenizer"]["format"],
    }
    fd, temporary_name = tempfile.mkstemp(
        prefix=destination.name, suffix=".tmp", dir=str(destination.parent)
    )
    os.close(fd)
    try:
        torch.save(payload, temporary_name)
        # Verify the serialized checkpoint before replacing the last good file.
        verified = torch.load(temporary_name, map_location="cpu", weights_only=True)
        if not isinstance(verified, dict):
            raise RuntimeError("checkpoint verification failed: payload is not a mapping")
        if verified.get("config") != asdict(model_cfg):
            raise RuntimeError("checkpoint verification failed: model config mismatch")
        if verified.get("tokenizer") != tokenizer_to_dict(selected_tokenizer):
            raise RuntimeError("checkpoint verification failed: tokenizer mismatch")
        if not isinstance(verified.get("state_dict"), dict):
            raise RuntimeError("checkpoint verification failed: missing model weights")
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return payload["training"]
