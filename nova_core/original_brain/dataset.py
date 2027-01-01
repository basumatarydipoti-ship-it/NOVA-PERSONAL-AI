"""Consent-gated language-model datasets with response-only supervision."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Protocol

import torch
from torch.utils.data import Dataset


class Tokenizer(Protocol):
    vocab_size: int

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]: ...


def approved_text_records(
    path: str | Path, *, split: str | None = None
) -> Iterator[str]:
    """Yield explicitly approved plain-text records (also used to train BPE)."""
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
            if split is not None and record.get("split", "train") != split:
                continue
            text = record.get("text")
            if isinstance(text, str) and text.strip():
                yield text
                continue
            prompt, response = record.get("prompt"), record.get("response")
            if isinstance(prompt, str) and prompt.strip() and isinstance(response, str) and response.strip():
                yield prompt.rstrip() + "\\n" + response


class TokenWindowDataset(Dataset):
    """Create isolated next-token windows.

    Plain-text records train on every token. Conversation records use
    {"prompt": ..., "response": ...} and train loss only on response tokens,
    so the model learns to answer a prompt rather than reproduce it.
    """

    def __init__(
        self,
        path: str | Path,
        tokenizer: Tokenizer,
        sequence_length: int = 128,
        stride: int | None = None,
        split: str = "train",
    ) -> None:
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2")
        if split not in ("train", "eval"):
            raise ValueError("split must be train or eval")
        self.sequence_length = sequence_length
        self.stride = sequence_length if stride is None else stride
        if self.stride < 1:
            raise ValueError("stride must be positive")
        self.windows: list[list[int]] = []
        self.target_masks: list[list[bool]] = []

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
                if record.get("split", "train") != split:
                    continue

                prompt = record.get("prompt")
                response = record.get("response")
                if isinstance(prompt, str) and prompt.strip() and isinstance(response, str) and response.strip():
                    prefix = prompt.rstrip() + "\n"
                    # Encode the two sides separately so BPE merges cannot
                    # cross the supervision boundary and shift the response mask.
                    prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
                    response_tokens = tokenizer.encode(response, add_special_tokens=False)
                    tokens = [1, *prefix_tokens, *response_tokens, 2]
                    response_start = 1 + len(prefix_tokens)
                else:
                    text = record.get("text")
                    if not isinstance(text, str) or not text.strip():
                        continue
                    tokens = tokenizer.encode(text)
                    response_start = 1

                for start in range(0, max(0, len(tokens) - 1), self.stride):
                    window = tokens[start:start + sequence_length + 1]
                    if len(window) < 3:
                        continue
                    # Each target corresponds to the next token in the source.
                    mask = [start + offset + 1 >= response_start for offset in range(len(window) - 1)]
                    if not any(mask):
                        continue
                    self.windows.append(window)
                    self.target_masks.append(mask)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        window = self.windows[index]
        inputs = window[:-1]
        targets = window[1:]
        mask = self.target_masks[index]
        targets = [token if enabled else -100 for token, enabled in zip(targets, mask)]
        if len(inputs) < self.sequence_length:
            padding = self.sequence_length - len(inputs)
            inputs = inputs + [0] * padding
            targets = targets + [-100] * padding
        return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)
