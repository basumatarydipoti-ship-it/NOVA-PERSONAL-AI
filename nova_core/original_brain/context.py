"""Bounded context assembly for NOVA's cognitive runtime.

This module ranks supplied memory notes by lexical overlap and preserves the
current user request plus the most recent conversation turns. It does not
invent memories or access storage.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


_WORDS = re.compile(r"[\w']+", re.UNICODE)


@dataclass(frozen=True)
class ContextMessage:
    role: str
    content: str
    source: str = "conversation"


@dataclass(frozen=True)
class AssembledContext:
    messages: tuple[ContextMessage, ...]
    used_characters: int
    omitted_history: int
    omitted_memories: int


def _terms(text: str) -> set[str]:
    return {word.casefold() for word in _WORDS.findall(text) if len(word) > 1}


def assemble_context(
    user_message: str,
    *,
    history: Iterable[ContextMessage] = (),
    memories: Iterable[str] = (),
    max_characters: int = 6000,
) -> AssembledContext:
    """Build a deterministic context within a character budget."""
    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("user_message must be a non-empty string")
    if max_characters < len(user_message):
        raise ValueError("max_characters must fit the current user message")

    current = ContextMessage("user", user_message.strip(), "current_request")
    remaining = max_characters - len(current.content)
    selected: list[ContextMessage] = [current]

    history_items = list(history)
    for item in reversed(history_items):
        if not isinstance(item, ContextMessage):
            raise TypeError("history items must be ContextMessage instances")
        if not item.content.strip() or item.role not in {"user", "assistant", "system"}:
            continue
        cost = len(item.content)
        if cost <= remaining:
            selected.insert(0, item)
            remaining -= cost

    query_terms = _terms(user_message)
    memory_items = [memory.strip() for memory in memories if isinstance(memory, str) and memory.strip()]
    ranked = sorted(
        enumerate(memory_items),
        key=lambda pair: (
            len(query_terms & _terms(pair[1])),
            -pair[0],
        ),
        reverse=True,
    )
    chosen_memories: list[ContextMessage] = []
    for _, memory in ranked:
        cost = len(memory)
        if cost <= remaining:
            chosen_memories.append(ContextMessage("memory", memory, "supplied_memory"))
            remaining -= cost

    selected = selected[:-1] + chosen_memories + [current]
    return AssembledContext(
        messages=tuple(selected),
        used_characters=max_characters - remaining,
        omitted_history=max(0, len(history_items) - sum(1 for m in selected if m.source == "conversation")),
        omitted_memories=len(memory_items) - len(chosen_memories),
    )
