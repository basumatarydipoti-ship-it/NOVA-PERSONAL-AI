"""Coverage and metadata gate for owner-curated Hindi/English challenge packs.

This validates a held-out pack; it does not invent questions, answers, or approval.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .heldout_challenge import load_challenge_set

DEFAULT_DOMAINS = (
    "math", "reasoning", "coding", "science",
    "solar_engineering", "conversation", "language",
)
DEFAULT_LANGUAGES = ("en", "hi")
TASK_TYPES = ("objective", "short_answer")


def validate_challenge_curriculum(
    dataset_path: str | Path,
    *,
    required_domains: tuple[str, ...] = DEFAULT_DOMAINS,
    required_languages: tuple[str, ...] = DEFAULT_LANGUAGES,
    minimum_per_domain_language: int = 1,
) -> dict:
    """Require every requested domain/language cell to contain approved eval tasks."""
    if not required_domains or len(set(required_domains)) != len(required_domains):
        raise ValueError("required_domains must be non-empty and unique")
    if not required_languages or len(set(required_languages)) != len(required_languages):
        raise ValueError("required_languages must be non-empty and unique")
    if any(domain not in DEFAULT_DOMAINS for domain in required_domains):
        raise ValueError("unsupported challenge domain")
    if any(language not in DEFAULT_LANGUAGES for language in required_languages):
        raise ValueError("unsupported challenge language")
    if (not isinstance(minimum_per_domain_language, int)
            or isinstance(minimum_per_domain_language, bool)
            or minimum_per_domain_language < 1):
        raise ValueError("minimum_per_domain_language must be a positive integer")

    rows, digest = load_challenge_set(dataset_path)
    domain_counts = Counter()
    language_counts = Counter()
    cell_counts = Counter()
    task_type_counts = Counter()
    for index, row in enumerate(rows, 1):
        domain = row.get("domain")
        language = row.get("language")
        task_type = row.get("task_type")
        if domain not in DEFAULT_DOMAINS:
            raise ValueError(f"record {index}: domain must be one of {DEFAULT_DOMAINS}")
        if language not in DEFAULT_LANGUAGES:
            raise ValueError(f"record {index}: language must be 'en' or 'hi'")
        if task_type not in TASK_TYPES:
            raise ValueError(f"record {index}: task_type must be objective or short_answer")
        domain_counts[domain] += 1
        language_counts[language] += 1
        cell_counts[(domain, language)] += 1
        task_type_counts[task_type] += 1

    missing = [
        {"domain": domain, "language": language, "count": cell_counts[(domain, language)]}
        for domain in required_domains for language in required_languages
        if cell_counts[(domain, language)] < minimum_per_domain_language
    ]
    report = {
        "dataset_sha256": digest,
        "task_count": len(rows),
        "required_domains": list(required_domains),
        "required_languages": list(required_languages),
        "minimum_per_domain_language": minimum_per_domain_language,
        "domain_counts": {key: domain_counts[key] for key in required_domains},
        "language_counts": {key: language_counts[key] for key in required_languages},
        "domain_language_counts": {
            domain: {language: cell_counts[(domain, language)] for language in required_languages}
            for domain in required_domains
        },
        "task_type_counts": {key: task_type_counts[key] for key in TASK_TYPES},
        "missing_coverage": missing,
        "passed": not missing,
        "owner_approval_required": True,
        "evaluation_only": True,
        "training_started": False,
        "checkpoint_changed": False,
        "production_changed": False,
        "limitations": [
            "Coverage validates metadata and counts, not question quality or answer-key correctness.",
            "Mechanical grading does not establish semantic reasoning or practical competence.",
            "Every record must be curated and approved by the owner; this validator grants no approval.",
        ],
    }
    return report


__all__ = ["DEFAULT_DOMAINS", "DEFAULT_LANGUAGES", "validate_challenge_curriculum"]
