"""User-confirmed performance observations for NOVA's private learning loop.

This module measures outcomes; it never changes model weights or promotes a model.
Only explicitly verified feedback contributes to performance reports.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


@dataclass(frozen=True)
class PerformanceObservation:
    """A user-confirmed rating of one answer or task outcome."""

    category: str
    rating: int
    verified: bool
    note: str = ""
    weakness: str = ""
    observation_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("category must be non-empty text")
        if not isinstance(self.rating, int) or isinstance(self.rating, bool) or not 1 <= self.rating <= 5:
            raise ValueError("rating must be an integer from 1 to 5")
        if not isinstance(self.verified, bool):
            raise ValueError("verified must be a boolean")
        if not isinstance(self.note, str) or not isinstance(self.weakness, str):
            raise ValueError("note and weakness must be text")


@dataclass(frozen=True)
class PerformanceReport:
    category: str
    observation_count: int
    average_rating: float
    earlier_average: float | None
    recent_average: float | None
    trend: str
    weakness_counts: dict[str, int]


class PerformanceEvaluator:
    """Stores verified feedback and reports outcome trends by task category."""

    def __init__(self, database: str | Path) -> None:
        self.database = str(database)
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS performance_observations (
                observation_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL
            )""")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database)
        db.row_factory = sqlite3.Row
        return db

    def record(self, observation: PerformanceObservation) -> PerformanceObservation:
        if not isinstance(observation, PerformanceObservation):
            raise TypeError("observation must be a PerformanceObservation")
        if not observation.verified:
            raise ValueError("only user-verified outcomes can be recorded")
        with self._connect() as db:
            db.execute(
                "INSERT INTO performance_observations(observation_id,payload) VALUES(?,?)",
                (observation.observation_id, json.dumps(asdict(observation), ensure_ascii=False)),
            )
        return observation

    def list(self, category: str | None = None) -> list[PerformanceObservation]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT payload FROM performance_observations ORDER BY rowid"
            ).fetchall()
        items = [PerformanceObservation(**json.loads(row["payload"])) for row in rows]
        if category is not None:
            if not isinstance(category, str) or not category.strip():
                raise ValueError("category must be non-empty text")
            items = [item for item in items if item.category.casefold() == category.casefold()]
        return items

    def report(self, category: str) -> PerformanceReport:
        if not isinstance(category, str) or not category.strip():
            raise ValueError("category must be non-empty text")
        items = self.list(category)
        if not items:
            return PerformanceReport(category.strip(), 0, 0.0, None, None, "insufficient_data", {})
        ratings = [item.rating for item in items]
        midpoint = len(ratings) // 2
        earlier = recent = None
        trend = "insufficient_data"
        if len(ratings) >= 2:
            split_at = (len(ratings) + 1) // 2
            earlier_values = ratings[:split_at]
            recent_values = ratings[split_at:]
            earlier = round(sum(earlier_values) / len(earlier_values), 3)
            recent = round(sum(recent_values) / len(recent_values), 3)
            trend = "improving" if recent > earlier else "declining" if recent < earlier else "stable"
        weaknesses: dict[str, int] = {}
        for item in items:
            label = item.weakness.strip().casefold()
            if label:
                weaknesses[label] = weaknesses.get(label, 0) + 1
        return PerformanceReport(
            category=category.strip(),
            observation_count=len(items),
            average_rating=round(sum(ratings) / len(ratings), 3),
            earlier_average=earlier,
            recent_average=recent,
            trend=trend,
            weakness_counts=dict(sorted(weaknesses.items(), key=lambda pair: (-pair[1], pair[0]))),
        )


__all__ = ["PerformanceEvaluator", "PerformanceObservation", "PerformanceReport"]
