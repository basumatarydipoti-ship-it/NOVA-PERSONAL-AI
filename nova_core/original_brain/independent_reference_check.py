"""Check whether answer sentences have lexical overlap in multiple independent sources.

This is cross-source corroboration of wording only, not truth verification.
"""
from __future__ import annotations
import re
from urllib.parse import urlparse
from .evidence_verifier import verify_answer_evidence


def verify_against_independent_sources(*, answer: str, sources: list[dict],
                                       minimum_independent_domains: int = 2,
                                       support_threshold: float = 0.55) -> dict:
    if not isinstance(answer, str):
        raise ValueError("answer must be a string")
    if not 1 <= minimum_independent_domains <= 10:
        raise ValueError("minimum_independent_domains must be between 1 and 10")
    if not isinstance(sources, list):
        raise ValueError("sources must be a list")
    usable = []
    seen_domains = set()
    for source in sources:
        if not isinstance(source, dict):
            continue
        url = source.get("source_url", "")
        text = source.get("text", "")
        try:
            parsed = urlparse(url)
            domain = (parsed.hostname or "").lower().removeprefix("www.")
        except (TypeError, ValueError):
            continue
        if parsed.scheme != "https" or not domain or not isinstance(text, str) or not text.strip():
            continue
        if domain in seen_domains:
            continue
        seen_domains.add(domain)
        report = verify_answer_evidence(source_text=text, answer=answer,
                                        support_threshold=support_threshold)
        usable.append({"domain": domain, "title": str(source.get("title", ""))[:200],
                       "source_url": url, "report": report})
    claim_count = len([part for part in re.split(r"(?<=[.!?।])\\s+|\\n+", answer) if part.strip()])
    claims = []
    for index in range(claim_count):
        evidence = []
        for item in usable:
            results = item["report"]["claim_results"]
            if index < len(results) and results[index]["status"] == "lexically_supported":
                evidence.append({"domain": item["domain"],
                                 "title": item["title"],
                                 "source_url": item["source_url"],
                                 "evidence_excerpt": results[index]["evidence_excerpt"],
                                 "coverage": results[index]["coverage"]})
        claims.append({"claim_index": index,
                       "lexically_corroborated": len(evidence) >= minimum_independent_domains,
                       "independent_domain_count": len(evidence),
                       "evidence": evidence})
    corroborated = sum(1 for item in claims if item["lexically_corroborated"])
    return {
        "method": "cross_domain_lexical_overlap",
        "status": "corroborated_overlap" if claims and corroborated == len(claims) else
                  "partial_overlap" if corroborated else "insufficient_independent_overlap",
        "unique_https_domains_checked": len(usable),
        "minimum_independent_domains": minimum_independent_domains,
        "claim_count": claim_count,
        "lexically_corroborated_claims": corroborated,
        "claims": claims,
        "semantic_correctness_verified": False,
        "limitations": [
            "Different domains are not necessarily independent publishers or independent evidence.",
            "Lexical overlap cannot detect logical contradictions or prove factual correctness.",
            "Paraphrases can be missed; copied text across sites can create false corroboration.",
            "A claim without two matching domains remains unverified, not necessarily false.",
        ],
    }


__all__ = ["verify_against_independent_sources"]