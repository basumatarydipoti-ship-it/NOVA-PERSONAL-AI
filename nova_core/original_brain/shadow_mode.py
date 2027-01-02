"""V3.9 isolated shadow comparison for an independent NOVA candidate.

Only hashes and aggregate comparison metadata are persisted. This module does
not route production traffic, execute tools, write to the production database,
or switch models.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Iterable


def _digest(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("comparison values must be strings")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ShadowObservation:
    prompt: str
    baseline_response: str
    candidate_response: str
    task_group: str = "general"

    def __post_init__(self) -> None:
        for name in ("prompt", "baseline_response", "candidate_response", "task_group"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")


@dataclass(frozen=True)
class ShadowComparison:
    prompt_sha256: str
    baseline_response_sha256: str
    candidate_response_sha256: str
    task_group: str
    exact_match: bool
    baseline_chars: int
    candidate_chars: int


class ShadowComparisonStore:
    """Private, content-minimising store for offline candidate comparisons."""

    def __init__(self, database_path: str | Path) -> None:
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS shadow_comparisons (
                    comparison_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt_sha256 TEXT NOT NULL,
                    baseline_response_sha256 TEXT NOT NULL,
                    candidate_response_sha256 TEXT NOT NULL,
                    task_group TEXT NOT NULL,
                    exact_match INTEGER NOT NULL,
                    baseline_chars INTEGER NOT NULL,
                    candidate_chars INTEGER NOT NULL
                )
            """)

    @staticmethod
    def compare(observation: ShadowObservation) -> ShadowComparison:
        if not isinstance(observation, ShadowObservation):
            raise TypeError("observation must be ShadowObservation")
        return ShadowComparison(
            prompt_sha256=_digest(observation.prompt),
            baseline_response_sha256=_digest(observation.baseline_response),
            candidate_response_sha256=_digest(observation.candidate_response),
            task_group=observation.task_group,
            exact_match=observation.baseline_response == observation.candidate_response,
            baseline_chars=len(observation.baseline_response),
            candidate_chars=len(observation.candidate_response),
        )

    def record(self, observation: ShadowObservation) -> ShadowComparison:
        result = self.compare(observation)
        with sqlite3.connect(self.path) as db:
            db.execute(
                """INSERT INTO shadow_comparisons
                (prompt_sha256,baseline_response_sha256,candidate_response_sha256,
                 task_group,exact_match,baseline_chars,candidate_chars)
                VALUES (?,?,?,?,?,?,?)""",
                (result.prompt_sha256, result.baseline_response_sha256,
                 result.candidate_response_sha256, result.task_group,
                 int(result.exact_match), result.baseline_chars, result.candidate_chars),
            )
        return result

    def summary(self) -> dict:
        with sqlite3.connect(self.path) as db:
            rows = db.execute(
                """SELECT COUNT(*), COALESCE(SUM(exact_match),0),
                   COALESCE(AVG(baseline_chars),0), COALESCE(AVG(candidate_chars),0)
                   FROM shadow_comparisons"""
            ).fetchone()
            groups = db.execute(
                """SELECT task_group, COUNT(*), COALESCE(SUM(exact_match),0)
                   FROM shadow_comparisons GROUP BY task_group ORDER BY task_group"""
            ).fetchall()
        count, matches, baseline_avg, candidate_avg = rows
        return {
            "observations": int(count),
            "exact_matches": int(matches),
            "exact_match_rate": (float(matches) / count) if count else None,
            "average_baseline_chars": float(baseline_avg),
            "average_candidate_chars": float(candidate_avg),
            "groups": {
                name: {"observations": int(total), "exact_matches": int(equal)}
                for name, total, equal in groups
            },
            "production_traffic_routed": False,
            "tools_executed": False,
            "production_mutated": False,
            "note": "Offline comparison only; exact-match rate is not a quality judgement.",
        }


__all__ = ["ShadowObservation", "ShadowComparison", "ShadowComparisonStore"]
