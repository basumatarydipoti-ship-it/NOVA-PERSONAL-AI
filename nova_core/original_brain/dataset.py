"""Consent-gated JSONL dataset loader for neural experiments."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import Dataset

from .tokenizer import ByteTokenizer


def approved_text_records(
    path: str | Path, *, split: str | None = None
) -> Iterator[str]:
    """Yield explicitly approved text, optionally restricted to a data split."""
    with Path(path).open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"record on line {line_number} must be a JSON object")
            if record.get("approved_for_training") is not True:
                continue
            if split is not None and record.get("split", split) != split:
                continue
            text = record.get("text")
            if isinstance(text, str) and text.strip():
                yield text


class TokenWindowDataset(Dataset):
    """Create next-token windows from approved records in one split."""

    def __init__(
        self,
        path: str | Path,
        tokenizer: ByteTokenizer,
        sequence_length: int = 128,
        stride: int | None = None,
        split: str = "train",
    ) -> None:
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2")
        if split not in ("train", "eval"):
            raise ValueError("split must be train or eval")
        self.sequence_length = sequence_length
        self.stride = stride or sequence_length
        if self.stride < 1:
            raise ValueError("stride must be positive")
        tokens: list[int] = []
        for text in approved_text_records(path, split=split):
            tokens.extend(tokenizer.encode(text))
        self.windows = [
            tokens[start:start + sequence_length + 1]
            for start in range(0, max(0, len(tokens) - 1), self.stride)
            if len(tokens[start:start + sequence_length + 1]) >= 3
        ]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        window = self.windows[index]
        inputs = window[:-1]
        targets = window[1:]
        if len(inputs) < self.sequence_length:
            padding = self.sequence_length - len(inputs)
            inputs = inputs + [0] * padding
            targets = targets + [-100] * padding
        return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)
