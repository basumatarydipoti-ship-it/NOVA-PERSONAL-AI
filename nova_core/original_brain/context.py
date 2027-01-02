"""Bounded, auditable context assembly and conversational reference resolution."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


_WORDS = re.compile(r"[\w']+", re.UNICODE)
_REFERENCE_CUES = re.compile(
    r"\b(that one|that|it|this one|this|previous version|earlier|before|"
    r"what did i say|what you said|what did you say|what about|same|continue|go on)\b|"
    r"(वो वाला|वह वाला|उसके बारे में|पहले क्या कहा|मैंने क्या कहा|इसके बारे में|और बताओ)",
    re.IGNORECASE,
)
_STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and",
    "or", "in", "on", "for", "with", "about", "what", "which", "who", "how",
    "did", "do", "does", "i", "you", "we", "it", "this", "that", "same", "also", "enjoy", "discussed",
    "earlier", "before", "continue", "go", "one", "मेरे", "क्या", "और", "बताओ",
}


@dataclass(frozen=True)
class ContextMessage:
    role: str
    content: str
    source: str = "conversation"


@dataclass(frozen=True)
class ContextSelectionTrace:
    history_index: int
    role: str
    relevance_score: float
    recency_score: float
    selected: bool
    reason: str


@dataclass(frozen=True)
class AssembledContext:
    messages: tuple[ContextMessage, ...]
    used_characters: int
    omitted_history: int
    omitted_memories: int
    selection_trace: tuple[ContextSelectionTrace, ...] = ()
    reference_resolved: bool = False


def _terms(text: str) -> set[str]:
    return {
        word.casefold() for word in _WORDS.findall(text)
        if len(word) > 1 and word.casefold() not in _STOP_WORDS
    }


def _cost(message: ContextMessage) -> int:
    return len(message.role) + len(message.source) + len(message.content) + 5


def _overlap(left: str, right: str) -> float:
    a, b = _terms(left), _terms(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def resolve_reference(
    user_message: str,
    history: Iterable[ContextMessage],
) -> ContextMessage | None:
    """Resolve a follow-up to a real earlier turn; never synthesise missing text."""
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
    elif re.search(r"\bwhat (?:you|did you) say\b|\bprevious version\b", query):
        preferred = "assistant"
    else:
        preferred = None

    candidates = [(index, item) for index, item in enumerate(valid)
                  if preferred is None or item.role == preferred]
    if not candidates:
        return None

    # Explicit speaker requests select the latest turn by that speaker. Generic
    # follow-ups prefer topical overlap, then recency; if the query has no
    # discriminating terms, use the latest user turn as the conversational anchor.
    if preferred is not None:
        _, target = candidates[-1]
    else:
        query_terms = _terms(user_message)
        if not query_terms:
            user_candidates = [(i, item) for i, item in candidates if item.role == "user"]
            _, target = user_candidates[-1] if user_candidates else candidates[-1]
        else:
            total = max(1, len(valid) - 1)
            _, target = max(
                candidates,
                key=lambda pair: (
                    0.85 * _overlap(user_message, pair[1].content)
                    + 0.15 * pair[0] / total,
                    pair[0],
                ),
            )
    return ContextMessage(
        "reference",
        f"Earlier {target.role} message (retrieved verbatim): {target.content}",
        "reference_resolution",
    )


def _select_history(
    user_message: str,
    history: list[ContextMessage],
    remaining: int,
    strategy: str,
) -> tuple[list[ContextMessage], int, tuple[ContextSelectionTrace, ...]]:
    valid = [
        (index, item) for index, item in enumerate(history)
        if item.role in {"user", "assistant", "system"} and item.content.strip()
    ]
    chosen: list[tuple[int, ContextMessage]] = []
    traces: list[ContextSelectionTrace] = []
    if strategy == "recent":
        for index, item in reversed(valid):
            cost = _cost(item)
            if cost > remaining:
                break
            chosen.append((index, item))
            remaining -= cost
        chosen.reverse()
        selected_indices = {index for index, _ in chosen}
        for index, item in valid:
            traces.append(ContextSelectionTrace(index, item.role, 0.0,
                (index + 1) / max(1, len(history)), index in selected_indices,
                "recent chronological window" if index in selected_indices else "outside recent window or budget"))
    else:
        scored = []
        for index, item in valid:
            relevance = _overlap(user_message, item.content)
            recency = (index + 1) / max(1, len(history))
            score = 0.7 * relevance + 0.3 * recency
            scored.append((score, index, item, relevance, recency))
        selected_indices: set[int] = set()
        for score, index, item, relevance, recency in sorted(
            scored, key=lambda row: (row[0], row[1]), reverse=True
        ):
            cost = _cost(item)
            if cost <= remaining:
                chosen.append((index, item))
                selected_indices.add(index)
                remaining -= cost
        chosen.sort(key=lambda pair: pair[0])
        for score, index, item, relevance, recency in scored:
            traces.append(ContextSelectionTrace(
                index, item.role, round(relevance, 4), round(recency, 4),
                index in selected_indices,
                "relevance/recency ranked selection" if index in selected_indices else "lower priority or context budget",
            ))
    return [item for _, item in chosen], remaining, tuple(traces)


def assemble_context(
    user_message: str,
    *,
    history: Iterable[ContextMessage] = (),
    memories: Iterable[str] = (),
    max_characters: int = 6000,
    history_strategy: str = "recent",
) -> AssembledContext:
    """Assemble a budgeted context using recent-window or relevance-ranked history."""
    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("user_message must be a non-empty string")
    if history_strategy not in {"recent", "balanced"}:
        raise ValueError("history_strategy must be 'recent' or 'balanced'")
    current = ContextMessage("user", user_message.strip(), "current_request")
    current_cost = _cost(current)
    if max_characters < current_cost:
        raise ValueError("max_characters must fit the current user message and its labels")

    history_items = list(history)
    for item in history_items:
        if not isinstance(item, ContextMessage):
            raise TypeError("history items must be ContextMessage instances")

    remaining = max_characters - current_cost
    selected_history, remaining, trace = _select_history(
        user_message, history_items, remaining, history_strategy
    )

    reference = resolve_reference(user_message, history_items)
    reference_items: list[ContextMessage] = []
    reference_resolved = reference is not None
    if reference is not None and not any(
        item.role == "reference" and item.content == reference.content
        for item in selected_history
    ):
        cost = _cost(reference)
        if cost <= remaining:
            reference_items.append(reference)
            remaining -= cost
        else:
            reference_resolved = False

    memory_items = [
        memory.strip() for memory in memories
        if isinstance(memory, str) and memory.strip()
    ]
    query_terms = _terms(user_message)
    ranked = sorted(
        enumerate(memory_items),
        key=lambda pair: (
            len(query_terms & _terms(pair[1])) / max(1, len(query_terms | _terms(pair[1]))),
            -pair[0],
        ),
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
        selection_trace=trace,
        reference_resolved=reference_resolved,
    )
