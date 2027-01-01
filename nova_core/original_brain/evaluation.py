"""Held-out evaluation helpers for NOVA neural checkpoints."""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import TokenWindowDataset
from .model import ModelConfig, NovaLanguageModel
from .tokenizer import tokenizer_from_dict


def evaluate_checkpoint(
    dataset_path: str | Path,
    checkpoint_path: str | Path,
    *,
    batch_size: int = 8,
    device: str = "cpu",
) -> dict[str, float | int]:
    """Measure next-token loss on an explicitly approved held-out JSONL file."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or "config" not in payload or "state_dict" not in payload:
        raise ValueError("invalid NOVA checkpoint")
    config = ModelConfig(**payload["config"])
    tokenizer = tokenizer_from_dict(payload.get("tokenizer"))
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer and model vocabulary sizes do not match")
    model = NovaLanguageModel(config).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    dataset = TokenWindowDataset(
        dataset_path, tokenizer, sequence_length=config.max_sequence_length, split="eval"
    )
    if not len(dataset):
        raise ValueError("no approved evaluation windows found")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits, _ = model(inputs)
            losses = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            count = int((targets != -100).sum().item())
            total_loss += float(losses.item())
            total_tokens += count

    if total_tokens == 0:
        raise ValueError("evaluation dataset contains no target tokens")
    mean_loss = total_loss / total_tokens
    return {
        "examples": len(dataset),
        "tokens": total_tokens,
        "loss": mean_loss,
        "perplexity": float(torch.exp(torch.tensor(mean_loss)).item()),
    }
