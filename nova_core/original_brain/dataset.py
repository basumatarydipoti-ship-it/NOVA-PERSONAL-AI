"""Consent-gated datasets with response-only and multi-turn supervision."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Protocol

import torch
from torch.utils.data import Dataset


class Tokenizer(Protocol):
    vocab_size: int
    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]: ...


def conversation_prompt(record: dict) -> tuple[str, str] | None:
    """Format prior turns as context and return the final assistant target."""
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    turns: list[tuple[str, str]] = []
    for item in messages:
        if not isinstance(item, dict):
            return None
        role, text = item.get("role"), item.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(text, str) or not text.strip():
            return None
        turns.append((role, text.strip()))
    if turns[-1][0] != "assistant":
        return None
    prefix = "".join(f"<{role}>\n{text}\n" for role, text in turns[:-1])
    return prefix + "<assistant>\n", turns[-1][1]


def approved_text_records(path: str | Path, *, split: str | None = None) -> Iterator[str]:
    """Yield explicitly approved text and conversation records for tokenizer training."""
    with Path(path).open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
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
            conversation = conversation_prompt(record)
            if conversation:
                yield conversation[0] + conversation[1]
                continue
            text = record.get("text")
            if isinstance(text, str) and text.strip():
                yield text
                continue
            prompt, response = record.get("prompt"), record.get("response")
            if isinstance(prompt, str) and prompt.strip() and isinstance(response, str) and response.strip():
                yield prompt.rstrip() + "\n" + response


class TokenWindowDataset(Dataset):
    """Create isolated next-token windows; mask all prompt/context targets."""
    def __init__(self, path: str | Path, tokenizer: Tokenizer,
                 sequence_length: int = 128, stride: int | None = None,
                 split: str = "train") -> None:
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
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON on line {line_number}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"record on line {line_number} must be a JSON object")
                if record.get("approved_for_training") is not True or record.get("split", "train") != split:
                    continue

                conversation = conversation_prompt(record)
                prompt, response = conversation if conversation else (record.get("prompt"), record.get("response"))
                if isinstance(prompt, str) and prompt.strip() and isinstance(response, str) and response.strip():
                    # Encode separately: BPE merges must not cross the loss-mask boundary.
                    prefix_tokens = tokenizer.encode(prompt.rstrip() + "\n", add_special_tokens=False)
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
                    mask = [start + offset + 1 >= response_start for offset in range(len(window) - 1)]
                    if any(mask):
                        self.windows.append(window)
                        self.target_masks.append(mask)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        window = self.windows[index]
        inputs, targets = window[:-1], window[1:]
        targets = [token if enabled else -100
                   for token, enabled in zip(targets, self.target_masks[index])]
        if len(inputs) < self.sequence_length:
            padding = self.sequence_length - len(inputs)
            inputs += [0] * padding
            targets += [-100] * padding
        return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)
