"""V2.1 Direct Preference Optimisation (DPO) candidate trainer for NOVA V2."""
from __future__ import annotations

import hashlib
import math
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .model_v2 import NovaLanguageModelV2, NovaV2Config
from .preference_dataset import load_preference_pairs, preference_dataset_manifest
from .tokenizer import ByteTokenizer, BPETokenizer, tokenizer_to_dict


class PreferenceTurnDataset(Dataset):
    def __init__(self, path, tokenizer, *, split: str, sequence_length: int):
        if split not in {"train", "eval"}:
            raise ValueError("split must be train or eval")
        self.rows = []
        for pair in load_preference_pairs(path, split=split):
            self.rows.append((
                self._encode(pair.prompt, pair.chosen, tokenizer, sequence_length),
                self._encode(pair.prompt, pair.rejected, tokenizer, sequence_length),
            ))
        if not self.rows:
            raise ValueError(f"preference {split} split is empty")

    @staticmethod
    def _encode(prompt, response, tokenizer, limit):
        prefix = tokenizer.encode(prompt.rstrip() + "\n", add_special_tokens=False)
        answer = tokenizer.encode(response.strip(), add_special_tokens=False) + [2]
        if not answer:
            raise ValueError("preference response is empty")
        answer = answer[:limit - 1]
        prefix = prefix[-max(0, limit - len(answer) - 1):]
        tokens = [1, *prefix, *answer]
        prompt_length = 1 + len(prefix)
        inputs = tokens[:-1]
        targets = tokens[1:]
        mask = [index >= prompt_length - 1 for index in range(len(targets))]
        if not any(mask):
            raise ValueError("preference response produced no target tokens")
        return inputs, targets, mask

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        chosen, rejected = self.rows[index]
        return chosen, rejected


def _collate(rows):
    batch = {}
    for side, position in (("chosen", 0), ("rejected", 1)):
        sequences = [row[position] for row in rows]
        length = max(len(item[0]) for item in sequences)
        inputs = torch.zeros((len(rows), length), dtype=torch.long)
        targets = torch.full((len(rows), length), -100, dtype=torch.long)
        for index, (source, target, mask) in enumerate(sequences):
            inputs[index, :len(source)] = torch.tensor(source)
            targets[index, :len(target)] = torch.tensor([t if keep else -100 for t, keep in zip(target, mask)])
        batch[side] = (inputs, targets)
    return batch


def _response_logps(model, inputs, targets):
    logits, _ = model(inputs)
    logps = F.log_softmax(logits.float(), dim=-1)
    valid = targets != -100
    safe_targets = targets.masked_fill(~valid, 0)
    selected = logps.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    return (selected * valid).sum(dim=-1)


@dataclass(frozen=True)
class DPOConfig:
    epochs: int = 1
    batch_size: int = 2
    learning_rate: float = 5e-6
    beta: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seed: int = 31
    device: str = "cpu"

    def __post_init__(self):
        values = (self.learning_rate, self.beta, self.weight_decay, self.max_grad_norm)
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if not all(math.isfinite(v) for v in values):
            raise ValueError("DPO settings must be finite")
        if self.learning_rate <= 0 or self.beta <= 0 or self.weight_decay < 0 or self.max_grad_norm <= 0:
            raise ValueError("invalid DPO optimiser settings")
        if self.device != "cpu" and not self.device.startswith("cuda"):
            raise ValueError("device must be cpu or CUDA")


def train_v2_preference_candidate(
    dataset_path: str | Path,
    initial_checkpoint_path: str | Path,
    candidate_checkpoint_path: str | Path,
    *,
    config: DPOConfig | None = None,
) -> dict:
    """Train a separate DPO candidate; never register, promote or deploy it."""
    cfg = config or DPOConfig()
    manifest = preference_dataset_manifest(dataset_path)
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    destination = Path(candidate_checkpoint_path)
    if destination.exists():
        raise FileExistsError("candidate checkpoint already exists; refusing overwrite")
    base = torch.load(initial_checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(base, dict) or base.get("architecture") != "nova_v2_rope_rmsnorm_swiglu":
        raise ValueError("initial checkpoint is not a NOVA V2 checkpoint")
    model_config = NovaV2Config(**base["config"])
    tokenizer_data = base.get("tokenizer")
    if not isinstance(tokenizer_data, dict):
        raise ValueError("initial checkpoint tokenizer is missing")
    from .tokenizer import tokenizer_from_dict
    tokenizer = tokenizer_from_dict(tokenizer_data)
    if model_config.vocab_size != tokenizer.vocab_size:
        raise ValueError("checkpoint tokenizer vocabulary does not match model")
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    policy = NovaLanguageModelV2(model_config).to(device)
    policy.load_state_dict(base["state_dict"], strict=True)
    reference = NovaLanguageModelV2(model_config).to(device)
    reference.load_state_dict(base["state_dict"], strict=True)
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    train_data = PreferenceTurnDataset(dataset_path, tokenizer, split="train",
                                       sequence_length=model_config.max_sequence_length)
    eval_data = PreferenceTurnDataset(dataset_path, tokenizer, split="eval",
                                      sequence_length=model_config.max_sequence_length)
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True,
                              generator=generator, collate_fn=_collate)
    eval_loader = DataLoader(eval_data, batch_size=cfg.batch_size, shuffle=False,
                             collate_fn=_collate)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)

    def evaluate():
        policy.eval()
        correct = total = 0
        losses = []
        with torch.no_grad():
            for batch in eval_loader:
                ci, ct = (x.to(device) for x in batch["chosen"])
                ri, rt = (x.to(device) for x in batch["rejected"])
                pi_c = _response_logps(policy, ci, ct)
                pi_r = _response_logps(policy, ri, rt)
                ref_c = _response_logps(reference, ci, ct)
                ref_r = _response_logps(reference, ri, rt)
                margin = (pi_c - pi_r) - (ref_c - ref_r)
                losses.append(F.softplus(-cfg.beta * margin).mean().item())
                correct += int((margin > 0).sum())
                total += margin.numel()
        if not total:
            raise ValueError("held-out preference split has no pairs")
        return {"loss": sum(losses) / len(losses), "accuracy": correct / total, "pairs": total}

    epoch_losses, steps = [], 0
    for _ in range(cfg.epochs):
        policy.train()
        total_loss = count = 0
        for batch in train_loader:
            ci, ct = (x.to(device) for x in batch["chosen"])
            ri, rt = (x.to(device) for x in batch["rejected"])
            with torch.no_grad():
                ref_c = _response_logps(reference, ci, ct)
                ref_r = _response_logps(reference, ri, rt)
            pi_c = _response_logps(policy, ci, ct)
            pi_r = _response_logps(policy, ri, rt)
            margin = (pi_c - pi_r) - (ref_c - ref_r)
            loss = F.softplus(-cfg.beta * margin).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("DPO produced non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            if not torch.isfinite(norm):
                raise RuntimeError("DPO produced non-finite gradients")
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in policy.parameters()):
                raise RuntimeError("DPO produced non-finite parameters")
            total_loss += float(loss.detach())
            count += 1
            steps += 1
        if not count:
            raise RuntimeError("DPO epoch contained no batches")
        epoch_losses.append(total_loss / count)
    heldout = evaluate()
    payload = policy.checkpoint_payload()
    payload["tokenizer"] = tokenizer_data
    payload["training"] = {
        **asdict(cfg), "stage": "preference_dpo", "steps": steps,
        "epoch_losses": epoch_losses, "heldout_preference": heldout,
        "preference_dataset_sha256": manifest["dataset_sha256"],
        "initial_checkpoint_sha256": hashlib.sha256(Path(initial_checkpoint_path).read_bytes()).hexdigest(),
        "reference_frozen": True, "production_changed": False,
        "promotion_performed": False,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        verified = torch.load(temporary, map_location="cpu", weights_only=True)
        if verified.get("architecture") != "nova_v2_rope_rmsnorm_swiglu" or verified.get("config") != base["config"]:
            raise RuntimeError("DPO checkpoint verification failed")
        if verified.get("tokenizer") != tokenizer_data:
            raise RuntimeError("DPO tokenizer verification failed")
        if any(not torch.isfinite(t).all() for t in verified["state_dict"].values()):
            raise RuntimeError("DPO checkpoint contains non-finite weights")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return payload["training"]


__all__ = ["PreferenceTurnDataset", "DPOConfig", "train_v2_preference_candidate"]
