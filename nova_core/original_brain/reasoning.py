"""Transparent evidence analysis for NOVA's cognitive runtime.

This module organises supplied evidence and flags gaps or contradictions. It
does not generate facts, prove truth, or replace a trained reasoning model.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterable


_WORDS = re.compile(r"[\w']+", re.UNICODE)


def _terms(text: str) -> set[str]:
    return {term.casefold() for term in _WORDS.findall(text) if len(term) > 1}


@dataclass(frozen=True)
class ReasoningEvidence:
    content: str
    source: str
    confidence: float = 0.5
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    evidence_type: str = "provided"

    def __post_init__(self) -> None:
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("evidence content must be non-empty")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("evidence source must be non-empty")
        if self.evidence_type not in {"provided", "memory", "knowledge"}:
            raise ValueError("evidence_type must be provided, memory or knowledge")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError("confidence must be numeric")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        triple = (self.subject, self.predicate, self.object)
        if any(value is not None for value in triple) and not all(
            isinstance(value, str) and value.strip() for value in triple
        ):
            raise ValueError("subject, predicate and object must be supplied together")

    @property
    def is_structured(self) -> bool:
        return self.subject is not None


@dataclass(frozen=True)
class RankedEvidence:
    evidence: ReasoningEvidence
    relevance: float
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class ReasoningAssessment:
    question: str
    status: str
    evidence: tuple[RankedEvidence, ...]
    conflicts: tuple[tuple[str, str, tuple[str, ...]], ...]
    missing_terms: tuple[str, ...]
    explanation: str
    suggested_next_step: str
    reasoning_steps: tuple[str, ...] = ()


class ReasoningEngine:
    """Ranks evidence, identifies structured conflicts and states uncertainty."""

    def __init__(self, *, minimum_relevance: float = 0.15) -> None:
        if (isinstance(minimum_relevance, bool)
                or not isinstance(minimum_relevance, (int, float))
                or not math.isfinite(minimum_relevance)
                or not 0 <= minimum_relevance <= 1):
            raise ValueError("minimum_relevance must be a finite number between 0 and 1")
        self.minimum_relevance = float(minimum_relevance)

    def analyze(
        self, question: str, evidence: Iterable[ReasoningEvidence] = (),
    ) -> ReasoningAssessment:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be non-empty")
        query_terms = _terms(question)
        if not query_terms:
            raise ValueError("question must contain searchable terms")

        ranked: list[RankedEvidence] = []
        for item in evidence:
            if not isinstance(item, ReasoningEvidence):
                raise TypeError("evidence items must be ReasoningEvidence instances")
            content_terms = _terms(item.content)
            if item.is_structured:
                content_terms |= _terms(" ".join((item.subject, item.predicate, item.object)))
            matched = query_terms & content_terms
            relevance = len(matched) / len(query_terms)
            if relevance >= self.minimum_relevance and matched:
                ranked.append(RankedEvidence(item, round(relevance, 4), tuple(sorted(matched))))
        ranked.sort(
            key=lambda item: (item.relevance, item.evidence.confidence, item.evidence.source),
            reverse=True,
        )

        grouped: dict[tuple[str, str], dict[str, list[str]]] = {}
        for item in ranked:
            fact = item.evidence
            if not fact.is_structured:
                continue
            key = (fact.subject.casefold(), fact.predicate.casefold())
            grouped.setdefault(key, {}).setdefault(fact.object.casefold(), []).append(fact.source)

        conflicts = []
        for (subject, predicate), objects in grouped.items():
            if len(objects) > 1:
                descriptions = tuple(sorted(objects))
                conflicts.append((subject, predicate, descriptions))

        covered = set().union(*(set(item.matched_terms) for item in ranked)) if ranked else set()
        missing = tuple(sorted(query_terms - covered))
        steps = [
            f"Compared {len(query_terms)} distinct question terms with supplied evidence.",
            f"Retained {len(ranked)} relevant evidence item(s) using the configured relevance threshold.",
        ]
        for item in ranked:
            steps.append(
                f"{item.evidence.evidence_type} evidence from {item.evidence.source}: "
                f"matched {', '.join(item.matched_terms)}; "
                f"relevance {item.relevance:.4f}; confidence {item.evidence.confidence:.4f}."
            )
        if missing:
            steps.append("Question terms without evidence matches: " + ", ".join(missing) + ".")
        else:
            steps.append("Every question term matched at least one retained evidence item.")
        if conflicts:
            status = "conflicting"
            explanation = "Relevant evidence contains different values for the same subject and relationship."
            next_step = "Check source dates and authority, then request verification before choosing a value."
        elif ranked:
            status = "supported"
            explanation = "Relevant supplied evidence was found; relevance is not proof of truth."
            next_step = "Answer with the evidence and preserve its source and uncertainty."
        else:
            status = "insufficient"
            explanation = "No supplied evidence passed the relevance threshold."
            next_step = "Ask for a source or gather reliable evidence before concluding."

        return ReasoningAssessment(
            question=question.strip(), status=status, evidence=tuple(ranked),
            conflicts=tuple(conflicts), missing_terms=missing,
            explanation=explanation, suggested_next_step=next_step,
            reasoning_steps=tuple(steps),
        )
