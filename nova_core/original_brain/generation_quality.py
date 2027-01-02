"""Heuristic diagnostics for isolated NOVA candidate generations.

These checks flag obvious collapse and repetition. They are diagnostic only:
they do not establish correctness, understanding, or release eligibility.
"""
from __future__ import annotations

import re
from collections import Counter


def assess_generation_quality(text: str, *, min_tokens: int = 5,
                              max_repeat_ratio: float = 0.45,
                              min_unique_ratio: float = 0.30) -> dict:
    if not isinstance(text, str):
        raise TypeError("generated text must be a string")
    if isinstance(min_tokens, bool) or not isinstance(min_tokens, int) or min_tokens < 1:
        raise ValueError("min_tokens must be a positive integer")
    for name, value in (("max_repeat_ratio", max_repeat_ratio),
                        ("min_unique_ratio", min_unique_ratio)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number between 0 and 1")
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")

    tokens = re.findall(r"[\\w]+", text.casefold(), flags=re.UNICODE)
    count = len(tokens)
    unique = len(set(tokens))
    frequencies = Counter(tokens)
    repeated_excess = sum(n - 1 for n in frequencies.values())
    repeat_ratio = repeated_excess / count if count else 1.0
    unique_ratio = unique / count if count else 0.0
    warnings = []
    if count < min_tokens:
        warnings.append("too_short_or_empty")
    if repeat_ratio > max_repeat_ratio:
        warnings.append("high_token_repetition")
    if unique_ratio < min_unique_ratio:
        warnings.append("low_vocabulary_diversity")
    if count >= 8 and len(set(tokens[-8:])) <= 2:
        warnings.append("tail_loop_or_repetition")
    return {
        "token_count": count,
        "unique_token_count": unique,
        "repeat_ratio": repeat_ratio,
        "unique_ratio": unique_ratio,
        "warnings": warnings,
        "diagnostic_status": "flagged" if warnings else "no_obvious_collapse_detected",
        "limitations": "Heuristic only; cannot verify factual correctness, relevance, reasoning, or language quality.",
    }


__all__ = ["assess_generation_quality"]
