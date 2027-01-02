"""Reproducible preflight audit for real NOVA neural training runs.

This module measures the supplied approved corpus and requested model profile.
It does not download data, approve records, train weights, or claim model quality.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from .corpus import validate_corpus
from .dataset import TokenWindowDataset, approved_text_records
from .model import ModelConfig, NovaLanguageModel
from .tokenizer import BPETokenizer, ByteTokenizer, tokenizer_to_dict


SUPPORTED_LANGUAGES = {"hi", "en", "mixed", "other", "unknown"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tokenizer_digest(tokenizer: ByteTokenizer | BPETokenizer) -> str:
    payload = json.dumps(
        tokenizer_to_dict(tokenizer), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _record_profile(path: Path) -> dict[str, Any]:
    splits: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    records = 0
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"record on line {line_no} must be an object")
            if row.get("approved_for_training") is not True:
                continue
            records += 1
            split = row.get("split", "train")
            splits[str(split)] += 1
            language = row.get("language", "unknown")
            if not isinstance(language, str):
                language = "unknown"
            language = language.strip().lower() or "unknown"
            languages[language if language in SUPPORTED_LANGUAGES else "other"] += 1
    return {
        "approved_records": records,
        "records_by_split": dict(sorted(splits.items())),
        "declared_language_records": dict(sorted(languages.items())),
        "language_labels_are_user_supplied": True,
    }


def run_training_preflight(
    dataset_path: str | Path,
    *,
    model_config: ModelConfig | None = None,
    tokenizer: ByteTokenizer | BPETokenizer | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Audit data, token coverage, model size and available hardware before training."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"dataset does not exist: {path}")
    if device != "cpu" and not device.startswith("cuda"):
        raise ValueError("device must be 'cpu' or a CUDA device")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    selected_tokenizer = tokenizer or ByteTokenizer()
    config = model_config or ModelConfig(vocab_size=selected_tokenizer.vocab_size)
    if config.vocab_size != selected_tokenizer.vocab_size:
        raise ValueError("model vocabulary size must match tokenizer vocabulary size")

    validation = validate_corpus(path)
    if validation["errors"]:
        raise ValueError("corpus validation failed: " + "; ".join(validation["errors"][:8]))

    train_texts = list(approved_text_records(path, split="train"))
    eval_texts = list(approved_text_records(path, split="eval"))
    train_tokens = sum(len(selected_tokenizer.encode(text)) for text in train_texts)
    eval_tokens = sum(len(selected_tokenizer.encode(text)) for text in eval_texts)
    train_windows = TokenWindowDataset(
        path, selected_tokenizer, sequence_length=config.max_sequence_length, split="train"
    )
    eval_windows = TokenWindowDataset(
        path, selected_tokenizer, sequence_length=config.max_sequence_length, split="eval"
    )
    if not train_windows or not eval_windows:
        raise ValueError("both train and held-out evaluation splits must produce supervised windows")

    model = NovaLanguageModel(config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    del model

    hardware: dict[str, Any] = {
        "requested_device": device,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        hardware["cuda_device_count"] = torch.cuda.device_count()
        hardware["cuda_devices"] = [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "total_memory_bytes": int(torch.cuda.get_device_properties(index).total_memory),
            }
            for index in range(torch.cuda.device_count())
        ]

    profile = _record_profile(path)
    blockers: list[str] = []
    declared = profile["declared_language_records"]
    if declared.get("hi", 0) == 0:
        blockers.append("no explicitly labelled Hindi records")
    if declared.get("en", 0) == 0:
        blockers.append("no explicitly labelled English records")

    return {
        "status": "ready_for_owner_review" if not blockers else "data_incomplete",
        "training_started": False,
        "checkpoint_created": False,
        "corpus_sha256": _sha256(path),
        "tokenizer_sha256": _tokenizer_digest(selected_tokenizer),
        "model_config": {
            "vocab_size": config.vocab_size,
            "context_length": config.max_sequence_length,
            "width": config.width,
            "layers": config.layers,
            "heads": config.heads,
            "dropout": config.dropout,
        },
        "model_parameters": parameter_count,
        "parameter_storage_bytes_fp32": parameter_count * 4,
        "optimizer_state_estimate_bytes_adamw_fp32": parameter_count * 8,
        "dataset": {
            **profile,
            "train_encoded_tokens": train_tokens,
            "eval_encoded_tokens": eval_tokens,
            "train_supervised_windows": len(train_windows),
            "eval_supervised_windows": len(eval_windows),
            "validation": validation,
        },
        "hardware": hardware,
        "blockers": blockers,
        "limitations": [
            "Token and window counts are corpus measurements, not evidence of data quality.",
            "Language labels are trusted metadata and are not independently verified.",
            "Memory estimates exclude activations, allocator overhead and runtime workspaces.",
            "This preflight does not estimate training time or guarantee that the model will fit.",
            "Passing does not mean the model is trained, intelligent, or ready to replace Gemini.",
        ],
    }


__all__ = ["run_training_preflight", "SUPPORTED_LANGUAGES"]
