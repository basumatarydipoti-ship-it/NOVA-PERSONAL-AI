"""Document-isolated packed causal pretraining for NOVA V2."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import torch
from torch.utils.data import DataLoader, Dataset

from .model_v2 import NovaLanguageModelV2, NovaV2Config
from .corpus import validate_corpus
from .tokenizer import BPETokenizer, ByteTokenizer, tokenizer_to_dict


class Tokenizer(Protocol):
    vocab_size: int
    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]: ...


class PackedPretrainingDataset(Dataset):
    """Pack each approved document independently; never join unrelated sources."""
    def __init__(
        self, path: str | Path, tokenizer: Tokenizer, *,
        sequence_length: int, split: str,
    ) -> None:
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2")
        if split not in {"train", "eval"}:
            raise ValueError("split must be train or eval")
        self.examples: list[list[int]] = []
        self.document_count = 0
        self.token_count = 0
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON on line {line_no}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"record on line {line_no} must be an object")
                if record.get("approved_for_training") is not True or record.get("split", "train") != split:
                    continue
                text = record.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                tokens = tokenizer.encode(text.strip(), add_special_tokens=True)
                if len(tokens) < 3:
                    continue
                self.document_count += 1
                self.token_count += len(tokens)
                # Each chunk has its own document boundary; no cross-document context.
                for start in range(0, len(tokens) - 1, sequence_length):
                    chunk = tokens[start:start + sequence_length + 1]
                    if len(chunk) >= 3:
                        self.examples.append(chunk)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.examples[index]
        inputs = tokens[:-1]
        targets = tokens[1:]
        if len(inputs) < max(len(item) - 1 for item in self.examples):
            # Batch collation below pads dynamically; return variable-length tensors.
            pass
        return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


def _collate(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    length = max(inputs.numel() for inputs, _ in batch)
    inputs = torch.zeros((len(batch), length), dtype=torch.long)
    targets = torch.full((len(batch), length), -100, dtype=torch.long)
    for index, (source, target) in enumerate(batch):
        inputs[index, :source.numel()] = source
        targets[index, :target.numel()] = target
    return inputs, targets


@dataclass(frozen=True)
class PretrainingConfig:
    epochs: int = 1
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    seed: int = 17
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if not all(math.isfinite(x) for x in (self.learning_rate, self.weight_decay, self.max_grad_norm)):
            raise ValueError("training settings must be finite")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.max_grad_norm <= 0:
            raise ValueError("invalid optimiser settings")


def _evaluate(model: NovaLanguageModelV2, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    weighted_loss = 0.0
    tokens = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, loss = model(inputs, targets)
            count = int((targets != -100).sum().item())
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("evaluation produced non-finite loss")
            weighted_loss += float(loss) * count
            tokens += count
    if tokens == 0:
        raise ValueError("held-out evaluation split contains no target tokens")
    mean_loss = weighted_loss / tokens
    return {"loss": mean_loss, "perplexity": math.exp(min(mean_loss, 80.0)), "tokens": tokens}


def train_v2_pretraining(
    dataset_path: str | Path,
    checkpoint_path: str | Path,
    *,
    model_config: NovaV2Config,
    tokenizer: ByteTokenizer | BPETokenizer,
    training_config: PretrainingConfig | None = None,
) -> dict:
    """Train V2 from scratch, evaluate held-out documents, and atomically save."""
    cfg = training_config or PretrainingConfig()
    validation = validate_corpus(dataset_path)
    if validation["errors"]:
        raise ValueError("corpus validation failed: " + "; ".join(validation["errors"][:8]))
    if model_config.vocab_size != tokenizer.vocab_size:
        raise ValueError("model vocabulary size must match tokenizer vocabulary size")
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if cfg.device != "cpu" and not cfg.device.startswith("cuda"):
        raise ValueError("device must be cpu or a CUDA device")
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    train_data = PackedPretrainingDataset(
        dataset_path, tokenizer, sequence_length=model_config.max_sequence_length, split="train"
    )
    eval_data = PackedPretrainingDataset(
        dataset_path, tokenizer, sequence_length=model_config.max_sequence_length, split="eval"
    )
    if not len(train_data) or not len(eval_data):
        raise ValueError("both approved train and held-out evaluation windows are required")
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_data, batch_size=cfg.batch_size, shuffle=True, generator=generator,
        collate_fn=_collate,
    )
    eval_loader = DataLoader(
        eval_data, batch_size=cfg.batch_size, shuffle=False, collate_fn=_collate,
    )
    model = NovaLanguageModelV2(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    epoch_losses: list[float] = []
    steps = 0
    for _ in range(cfg.epochs):
        model.train()
        total_loss = 0.0
        total_tokens = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            count = int((targets != -100).sum().item())
            if not count:
                continue
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(inputs, targets)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("pretraining produced non-finite loss")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            if not torch.isfinite(grad_norm):
                raise RuntimeError("pretraining produced non-finite gradients")
            optimizer.step()
            if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
                raise RuntimeError("pretraining produced non-finite parameters")
            total_loss += float(loss.detach()) * count
            total_tokens += count
            steps += 1
        if not total_tokens:
            raise RuntimeError("training epoch had no target tokens")
        epoch_losses.append(total_loss / total_tokens)
    heldout = _evaluate(model, eval_loader, device)
    payload = model.checkpoint_payload()
    payload["tokenizer"] = tokenizer_to_dict(tokenizer)
    payload["training"] = {
        **asdict(cfg),
        "epochs": cfg.epochs,
        "steps": steps,
        "epoch_losses": epoch_losses,
        "train_documents": train_data.document_count,
        "train_tokens": train_data.token_count,
        "train_windows": len(train_data),
        "eval_documents": eval_data.document_count,
        "eval_tokens": eval_data.token_count,
        "eval_windows": len(eval_data),
        "heldout": heldout,
        "corpus_sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
        "trained_from_scratch": True,
        "production_changed": False,
    }
    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        verified = torch.load(temporary, map_location="cpu", weights_only=True)
        if verified.get("architecture") != "nova_v2_rope_rmsnorm_swiglu":
            raise RuntimeError("checkpoint architecture verification failed")
        if verified.get("config") != asdict(model_config):
            raise RuntimeError("checkpoint config verification failed")
        if verified.get("tokenizer") != tokenizer_to_dict(tokenizer):
            raise RuntimeError("checkpoint tokenizer verification failed")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return payload["training"]


__all__ = ["PackedPretrainingDataset", "PretrainingConfig", "train_v2_pretraining"]
