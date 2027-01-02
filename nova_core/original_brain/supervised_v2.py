"""Response-only supervised fine-tuning for conversation and instruction stages."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .dataset import conversation_pairs
from .corpus import validate_corpus
from .model_v2 import NovaLanguageModelV2, NovaV2Config
from .tokenizer import BPETokenizer, ByteTokenizer, tokenizer_to_dict


class SupervisedTurnDataset(Dataset):
    """Build assistant-only loss windows from approved, stage-labelled records."""
    def __init__(
        self, path: str | Path, tokenizer: ByteTokenizer | BPETokenizer, *,
        sequence_length: int, split: str, stage: str, stride: int | None = None,
    ) -> None:
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2")
        if split not in {"train", "validation", "eval"}:
            raise ValueError("split must be train, validation, or eval")
        if stage not in {"conversation", "instruction", "instructions"}:
            raise ValueError("stage must be conversation or instructions")
        stage_labels = {stage}
        if stage == "instruction":
            stage_labels.add("instructions")
        elif stage == "instructions":
            stage_labels.add("instruction")
        self.sequence_length = sequence_length
        self.stride = sequence_length if stride is None else stride
        if self.stride < 1:
            raise ValueError("stride must be positive")
        self.windows: list[list[int]] = []
        self.masks: list[list[bool]] = []
        self.turn_count = 0
        self.supervised_tokens = 0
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
                if record.get("approved_for_training") is not True:
                    continue
                if record.get("split", "train") != split:
                    continue
                record_stage = record.get("stage") or record.get("training_stage")
                if record_stage not in stage_labels:
                    continue
                if stage == "conversation":
                    examples = conversation_pairs(record)
                else:
                    prompt, response = record.get("prompt"), record.get("response")
                    examples = [(prompt, response)] if (
                        isinstance(prompt, str) and prompt.strip()
                        and isinstance(response, str) and response.strip()
                    ) else []
                for prompt, response in examples:
                    # Keep training and inference on the same role-marked prompt format.
                    formatted_prompt = f"<user>\n{prompt.strip()}\n<assistant>\n"
                    prefix = tokenizer.encode(formatted_prompt, add_special_tokens=False)
                    answer = tokenizer.encode(response, add_special_tokens=False)
                    tokens = [1, *prefix, *answer, 2]
                    response_start = 1 + len(prefix)
                    self.turn_count += 1
                    for start in range(0, len(tokens) - 1, self.stride):
                        window = tokens[start:start + sequence_length + 1]
                        if len(window) < 3:
                            continue
                        mask = [
                            start + offset + 1 >= response_start
                            for offset in range(len(window) - 1)
                        ]
                        if any(mask):
                            self.windows.append(window)
                            self.masks.append(mask)
                            self.supervised_tokens += sum(mask)
        if not self.windows:
            raise ValueError(f"no approved {stage} supervised windows in {split} split")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        window = self.windows[index]
        inputs, targets = window[:-1], window[1:]
        targets = [token if enabled else -100 for token, enabled in zip(targets, self.masks[index])]
        if len(inputs) < self.sequence_length:
            padding = self.sequence_length - len(inputs)
            inputs += [0] * padding
            targets += [-100] * padding
        return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


@dataclass(frozen=True)
class SupervisedTrainingConfig:
    epochs: int = 1
    batch_size: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seed: int = 23
    device: str = "cpu"
    early_stopping_patience: int = 8
    min_delta: float = 0.001

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive")
        if not all(math.isfinite(x) for x in (self.learning_rate, self.weight_decay, self.max_grad_norm, self.min_delta)):
            raise ValueError("training settings must be finite")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.max_grad_norm <= 0 or self.min_delta < 0:
            raise ValueError("invalid optimiser settings")


def _evaluate(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, loss = model(inputs, targets)
            tokens = int((targets != -100).sum())
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("supervised evaluation produced non-finite loss")
            total += float(loss) * tokens
            count += tokens
    if not count:
        raise ValueError("supervised evaluation contains no response tokens")
    mean = total / count
    return {"response_loss": mean, "response_perplexity": math.exp(min(mean, 80.0)), "response_tokens": count}


def train_v2_supervised(
    dataset_path: str | Path,
    checkpoint_path: str | Path,
    *,
    model_config: NovaV2Config,
    tokenizer: ByteTokenizer | BPETokenizer,
    stage: str,
    training_config: SupervisedTrainingConfig | None = None,
    initial_checkpoint_path: str | Path | None = None,
) -> dict:
    """Fine-tune a V2 checkpoint on approved conversation or instruction turns."""
    cfg = training_config or SupervisedTrainingConfig()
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
    train_data = SupervisedTurnDataset(
        dataset_path, tokenizer, sequence_length=model_config.max_sequence_length,
        split="train", stage=stage,
    )
    validation_data = SupervisedTurnDataset(
        dataset_path, tokenizer, sequence_length=model_config.max_sequence_length,
        split="validation", stage=stage,
    )
    heldout_data = SupervisedTurnDataset(
        dataset_path, tokenizer, sequence_length=model_config.max_sequence_length,
        split="eval", stage=stage,
    )
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True, generator=generator)
    validation_loader = DataLoader(validation_data, batch_size=cfg.batch_size, shuffle=False)
    heldout_loader = DataLoader(heldout_data, batch_size=cfg.batch_size, shuffle=False)
    model = NovaLanguageModelV2(model_config).to(device)
    if initial_checkpoint_path is not None:
        previous = torch.load(initial_checkpoint_path, map_location=device, weights_only=True)
        if not isinstance(previous, dict) or previous.get("architecture") != "nova_v2_rope_rmsnorm_swiglu":
            raise ValueError("initial checkpoint is not a NOVA V2 checkpoint")
        if previous.get("config") != asdict(model_config):
            raise ValueError("initial checkpoint model config does not match")
        if previous.get("tokenizer") != tokenizer_to_dict(tokenizer):
            raise ValueError("initial checkpoint tokenizer does not match")
        model.load_state_dict(previous["state_dict"], strict=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    epoch_losses: list[float] = []
    epoch_eval_losses: list[float] = []
    best_eval_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    stopped_early = False
    steps = 0
    for epoch in range(cfg.epochs):
        model.train()
        total, count = 0.0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            token_count = int((targets != -100).sum())
            if not token_count:
                continue
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(inputs, targets)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("supervised training produced non-finite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            if not torch.isfinite(norm):
                raise RuntimeError("supervised training produced non-finite gradients")
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise RuntimeError("supervised training produced non-finite parameters")
            total += float(loss.detach()) * token_count
            count += token_count
            steps += 1
        if not count:
            raise RuntimeError("supervised epoch contained no response targets")
        epoch_losses.append(total / count)
        validation_metrics = _evaluate(model, validation_loader, device)
        validation_loss = validation_metrics["response_loss"]
        epoch_eval_losses.append(validation_loss)
        if validation_loss < best_eval_loss - cfg.min_delta:
            best_eval_loss = validation_loss
            best_epoch = epoch + 1
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stopping_patience:
                stopped_early = True
                break
    if best_state is None:
        raise RuntimeError("training did not produce a valid checkpoint")
    model.load_state_dict(best_state, strict=True)
    heldout = _evaluate(model, heldout_loader, device)
    payload = model.checkpoint_payload()
    payload["tokenizer"] = tokenizer_to_dict(tokenizer)
    payload["training"] = {
        **asdict(cfg),
        "stage": stage,
        "epochs": cfg.epochs,
        "steps": steps,
        "epoch_response_losses": epoch_losses,
        "epoch_validation_response_losses": epoch_eval_losses,
        "best_epoch": best_epoch,
        "stopped_early": stopped_early,
        "early_stopping_patience": cfg.early_stopping_patience,
        "train_turns": train_data.turn_count,
        "train_response_tokens": train_data.supervised_tokens,
        "train_windows": len(train_data),
        "validation_turns": validation_data.turn_count,
        "validation_response_tokens": validation_data.supervised_tokens,
        "validation_windows": len(validation_data),
        "eval_turns": heldout_data.turn_count,
        "eval_response_tokens": heldout_data.supervised_tokens,
        "eval_windows": len(heldout_data),
        "heldout": heldout,
        "heldout_used_for_early_stopping": False,
        "corpus_sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
        "response_only_loss": True,
        "production_changed": False,
    }
    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        verified = torch.load(temporary, map_location="cpu", weights_only=True)
        if verified.get("config") != asdict(model_config) or verified.get("tokenizer") != tokenizer_to_dict(tokenizer):
            raise RuntimeError("supervised checkpoint verification failed")
        if verified.get("architecture") != "nova_v2_rope_rmsnorm_swiglu":
            raise RuntimeError("supervised checkpoint architecture verification failed")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return payload["training"]


__all__ = ["SupervisedTurnDataset", "SupervisedTrainingConfig", "train_v2_supervised"]
