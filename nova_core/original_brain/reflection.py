"""Answer self-checks against retrieved evidence; never treats overlap as proof."""
from __future__ import annotations

from dataclasses import dataclass
import re
_WORDS = re.compile(r"[\w']+", re.UNICODE)
from .reasoning import ReasoningAssessment

_WORDS = re.compile(r"[\\w']+", re.UNICODE)
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or",
    "our", "that", "the", "their", "this", "to", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "with", "you",
}


def _terms(value: str) -> set[str]:
    return {
        word.casefold() for word in _WORDS.findall(value)
        if len(word) > 1 and word.casefold() not in _STOP
    }


@dataclass(frozen=True)
class ReflectionResult:
    status: str
    answer_coverage: float
    unsupported_terms: tuple[str, ...]
    evidence_sources: tuple[str, ...]
    checks: tuple[str, ...]
    recommendation: str


class SelfReflection:
    """Evaluate whether a draft stays within the supplied evidence boundary."""

    def __init__(self, *, minimum_answer_coverage: float = 0.5) -> None:
        if (isinstance(minimum_answer_coverage, bool)
                or not isinstance(minimum_answer_coverage, (int, float))
                or not 0 <= minimum_answer_coverage <= 1):
            raise ValueError("minimum_answer_coverage must be between 0 and 1")
        self.minimum_answer_coverage = float(minimum_answer_coverage)

    def evaluate(self, answer: str, assessment: ReasoningAssessment) -> ReflectionResult:
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("answer must be non-empty")
        if not isinstance(assessment, ReasoningAssessment):
            raise TypeError("assessment must be a ReasoningAssessment")

        answer_terms = _terms(answer)
        evidence_terms: set[str] = set()
        for ranked in assessment.evidence:
            fact = ranked.evidence
            evidence_terms |= _terms(fact.content)
            if fact.is_structured:
                evidence_terms |= _terms(" ".join((fact.subject, fact.predicate, fact.object)))

        unsupported = tuple(sorted(answer_terms - evidence_terms))
        coverage = (
            len(answer_terms & evidence_terms) / len(answer_terms)
            if answer_terms else 1.0
        )
        sources = tuple(dict.fromkeys(item.evidence.source for item in assessment.evidence))
        checks = [
            f"Answer term coverage against retrieved evidence: {coverage:.4f}.",
            f"Found {len(sources)} distinct evidence source(s).",
            f"Found {len(unsupported)} answer term(s) absent from retrieved evidence.",
        ]
        if assessment.conflicts:
            status = "conflicted"
            recommendation = "Resolve conflicting evidence before presenting a definitive answer."
            checks.append("Conflicting structured evidence was detected.")
        elif assessment.status == "insufficient" or not assessment.evidence:
            status = "insufficient"
            recommendation = "Gather relevant evidence or clearly state that the answer is unknown."
            checks.append("No relevant evidence is available for this answer.")
        elif coverage < self.minimum_answer_coverage or unsupported:
            status = "needs_review"
            recommendation = "Review unsupported details; remove them or obtain evidence before answering."
            checks.append("Some answer content is not grounded in the retrieved evidence.")
        else:
            status = "grounded"
            recommendation = "Answer may be presented with its evidence sources and uncertainty."
            checks.append("No unsupported answer terms were detected by this lexical check.")

        return ReflectionResult(
            status=status, answer_coverage=round(coverage, 4),
            unsupported_terms=unsupported, evidence_sources=sources,
            checks=tuple(checks), recommendation=recommendation,
        )


__all__ = ["ReflectionResult", "SelfReflection"]
