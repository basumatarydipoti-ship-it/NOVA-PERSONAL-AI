"""Bounded context assembly with contiguous recent-history preservation."""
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


def _cost(message: ContextMessage) -> int:
    """Estimate rendered prompt cost, including role/source labels."""
    return len(message.role) + len(message.source) + len(message.content) + 5


def assemble_context(
    user_message: str,
    *,
    history: Iterable[ContextMessage] = (),
    memories: Iterable[str] = (),
    max_characters: int = 6000,
) -> AssembledContext:
    """Build a deterministic context, keeping only a contiguous recent history suffix.

    If the newest history message cannot fit, older messages are not pulled in
    around it. This prevents broken conversational chronology and orphaned
    references caused by selectively retaining older turns.
    """
    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("user_message must be a non-empty string")
    current = ContextMessage("user", user_message.strip(), "current_request")
    current_cost = _cost(current)
    if max_characters < current_cost:
        raise ValueError("max_characters must fit the current user message and its labels")

    history_items = list(history)
    for item in history_items:
        if not isinstance(item, ContextMessage):
            raise TypeError("history items must be ContextMessage instances")

    remaining = max_characters - current_cost
    recent_reversed: list[ContextMessage] = []
    valid_history = [
        item for item in history_items
        if item.role in {"user", "assistant", "system"} and item.content.strip()
    ]
    for item in reversed(valid_history):
        cost = _cost(item)
        if cost > remaining:
            break
        recent_reversed.append(item)
        remaining -= cost
    selected_history = list(reversed(recent_reversed))

    memory_items = [
        memory.strip() for memory in memories
        if isinstance(memory, str) and memory.strip()
    ]
    query_terms = _terms(user_message)
    ranked = sorted(
        enumerate(memory_items),
        key=lambda pair: (len(query_terms & _terms(pair[1])), -pair[0]),
        reverse=True,
    )
    chosen_memories: list[ContextMessage] = []
    for _, memory in ranked:
        item = ContextMessage("memory", memory, "supplied_memory")
        cost = _cost(item)
        if cost <= remaining:
            chosen_memories.append(item)
            remaining -= cost

    selected = selected_history + chosen_memories + [current]
    return AssembledContext(
        messages=tuple(selected),
        used_characters=max_characters - remaining,
        omitted_history=len(history_items) - len(selected_history),
        omitted_memories=len(memory_items) - len(chosen_memories),
    )
