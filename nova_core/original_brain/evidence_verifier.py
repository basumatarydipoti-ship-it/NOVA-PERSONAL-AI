"""Deterministic source-evidence alignment checks for isolated practice answers.

This is lexical evidence matching, not semantic fact verification. It never
decides correctness, approves training data, or promotes a model.
"""
from __future__ import annotations
import re
import unicodedata


def _tokens(value: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    tokens: list[str] = []
    current: list[str] = []
    for char in normalized:
        category = unicodedata.category(char)
        if category[0] in {"L", "N"} or (category in {"Mn", "Mc", "Me"} and current):
            current.append(char)
        else:
            if current:
                tokens.append("".join(current))
                current = []
    if current:
        tokens.append("".join(current))
    return tokens


def _sentences(value: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?।])\s+|\n+", value) if part.strip()]


def _best_evidence(claim: str, source_tokens: list[str], window: int = 36) -> dict:
    claim_tokens = _tokens(claim)
    if not claim_tokens:
        return {"coverage": 0.0, "evidence_excerpt": "", "matched_tokens": 0}
    unique = set(claim_tokens)
    best = (0.0, 0, "")
    for start in range(max(1, len(source_tokens) - window + 1)):
        segment = source_tokens[start:start + window]
        if not segment:
            continue
        matched = sum(1 for token in unique if token in set(segment))
        coverage = matched / max(1, len(unique))
        if coverage > best[0]:
            best = (coverage, matched, " ".join(segment))
    return {"coverage": round(best[0], 3), "evidence_excerpt": best[2],
            "matched_tokens": best[1]}


def verify_answer_evidence(*, source_text: str, answer: str,
                           support_threshold: float = 0.55) -> dict:
    if not isinstance(source_text, str) or not isinstance(answer, str):
        raise ValueError("source_text and answer must be strings")
    if not 0.3 <= support_threshold <= 0.9:
        raise ValueError("support_threshold must be between 0.3 and 0.9")
    source_tokens = _tokens(source_text)
    claims = _sentences(answer)
    if not source_tokens or not claims:
        return {"method": "lexical_source_window_overlap", "status": "insufficient_text",
                "claim_count": len(claims), "supported_claims": 0,
                "unsupported_claims": claims, "claim_results": [],
                "support_ratio": 0.0, "semantic_correctness_verified": False}
    results = []
    for claim in claims:
        evidence = _best_evidence(claim, source_tokens)
        enough_tokens = len(set(_tokens(claim))) >= 4
        supported = enough_tokens and evidence["coverage"] >= support_threshold
        results.append({"claim": claim[:1200],
                        "status": "lexically_supported" if supported else "not_supported_by_overlap",
                        **evidence})
    supported_count = sum(x["status"] == "lexically_supported" for x in results)
    return {"method": "lexical_source_window_overlap",
            "status": "all_claims_overlap" if supported_count == len(results) else
                      "mixed_overlap" if supported_count else "no_claims_supported_by_overlap",
            "claim_count": len(results), "supported_claims": supported_count,
            "unsupported_claims": [x["claim"] for x in results if x["status"] != "lexically_supported"],
            "claim_results": results, "support_ratio": round(supported_count / len(results), 3),
            "semantic_correctness_verified": False,
            "limitations": [
                "Token overlap cannot establish that a claim is true or logically entailed.",
                "Valid paraphrases may be marked unsupported; repeated terms may create false support.",
                "Review evidence excerpts manually before using this report."
            ]}


__all__ = ["verify_answer_evidence"]
