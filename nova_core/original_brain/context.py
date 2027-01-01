"""Bounded context assembly with explicit conversational reference resolution."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


_WORDS = re.compile(r"[\w']+", re.UNICODE)
_REFERENCE_CUES = re.compile(
    r"\b(that one|that|it|this one|this|previous version|earlier|before|"
    r"what did i say|what you said|what did you say)\b|"
    r"(वो वाला|वह वाला|उसके बारे में|पहले क्या कहा|मैंने क्या कहा)",
    re.IGNORECASE,
)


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
    return len(message.role) + len(message.source) + len(message.content) + 5


def resolve_reference(
    user_message: str,
    history: Iterable[ContextMessage],
) -> ContextMessage | None:
    """Resolve common follow-up references to an exact earlier conversation turn.

    This is deliberately conservative: it returns a source message, not an
    invented summary, and returns None when there is no usable prior turn.
    """
    if not isinstance(user_message, str) or not _REFERENCE_CUES.search(user_message):
        return None
    valid = [
        item for item in history
        if isinstance(item, ContextMessage)
        and item.role in {"user", "assistant"}
        and item.content.strip()
    ]
    if not valid:
        return None

    query = user_message.casefold()
    if re.search(r"\bwhat did i say\b|मैंने क्या कहा", query):
        preferred = "user"
    elif re.search(r"\bwhat (?:you|did you) say\b", query):
        preferred = "assistant"
    elif re.search(r"\bprevious version\b|\bwhat you said\b", query):
        preferred = "assistant"
    else:
        preferred = None

    candidates = [item for item in valid if item.role == preferred] if preferred else valid
    if not candidates:
        return None
    target = candidates[-1]
    return ContextMessage(
        "reference",
        f"Earlier {target.role} message (retrieved verbatim): {target.content}",
        "reference_resolution",
    )


def assemble_context(
    user_message: str,
    *,
    history: Iterable[ContextMessage] = (),
    memories: Iterable[str] = (),
    max_characters: int = 6000,
) -> AssembledContext:
    """Build a deterministic context with chronological history and targeted recall."""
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
    valid_history = [
        item for item in history_items
        if item.role in {"user", "assistant", "system"} and item.content.strip()
    ]
    recent_reversed: list[ContextMessage] = []
    for item in reversed(valid_history):
        cost = _cost(item)
        if cost > remaining:
            break
        recent_reversed.append(item)
        remaining -= cost
    selected_history = list(reversed(recent_reversed))

    reference = resolve_reference(user_message, history_items)
    reference_items: list[ContextMessage] = []
    if reference is not None and not any(
        item.role == "reference" and item.content == reference.content
        for item in selected_history
    ):
        cost = _cost(reference)
        if cost <= remaining:
            reference_items.append(reference)
            remaining -= cost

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

    selected = selected_history + reference_items + chosen_memories + [current]
    return AssembledContext(
        messages=tuple(selected),
        used_characters=max_characters - remaining,
        omitted_history=len(history_items) - len(selected_history),
        omitted_memories=len(memory_items) - len(chosen_memories),
    )
