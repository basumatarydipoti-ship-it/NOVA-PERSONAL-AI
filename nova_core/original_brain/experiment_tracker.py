"""Persistent, evaluation-set-aware experiment tracking for NOVA's research models.

Records measurements and comparisons only. It never trains, promotes, or deploys.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class ExperimentTracker:
    def __init__(self, database_path: str | Path) -> None:
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS evaluations (
                    evaluation_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    checkpoint_sha256 TEXT NOT NULL,
                    dataset_sha256 TEXT NOT NULL,
                    examples INTEGER NOT NULL,
                    tokens INTEGER NOT NULL,
                    loss REAL NOT NULL,
                    perplexity REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS comparisons (
                    comparison_id TEXT PRIMARY KEY,
                    baseline_id TEXT NOT NULL REFERENCES evaluations(evaluation_id),
                    candidate_id TEXT NOT NULL REFERENCES evaluations(evaluation_id),
                    outcome TEXT NOT NULL,
                    loss_delta REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(baseline_id, candidate_id)
                )
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @staticmethod
    def _digest(path: str | Path) -> str:
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def record_evaluation(
        self,
        *,
        label: str,
        checkpoint_path: str | Path,
        dataset_path: str | Path,
        metrics: dict,
    ) -> dict:
        """Store metrics with hashes of the exact checkpoint and evaluation file."""
        if not isinstance(label, str) or not label.strip():
            raise ValueError("evaluation label is required")
        try:
            loss = float(metrics["loss"])
            perplexity = float(metrics["perplexity"])
            tokens = int(metrics["tokens"])
            examples = int(metrics["examples"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("metrics must contain loss, perplexity, tokens and examples") from exc
        if (not math.isfinite(loss) or loss < 0 or not math.isfinite(perplexity)
                or perplexity <= 0 or tokens < 1 or examples < 1):
            raise ValueError("evaluation metrics must be finite and positive where required")
        checkpoint = Path(checkpoint_path)
        dataset = Path(dataset_path)
        if not checkpoint.is_file() or not dataset.is_file():
            raise FileNotFoundError("checkpoint and evaluation dataset must exist")
        record = {
            "evaluation_id": str(uuid4()),
            "label": label.strip(),
            "checkpoint_sha256": self._digest(checkpoint),
            "dataset_sha256": self._digest(dataset),
            "examples": examples,
            "tokens": tokens,
            "loss": loss,
            "perplexity": perplexity,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._connect() as db:
            db.execute(
                "INSERT INTO evaluations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                tuple(record.values()),
            )
        return record

    def get(self, evaluation_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM evaluations WHERE evaluation_id = ?", (evaluation_id,)
            ).fetchone()
        return dict(row) if row else None

    def list(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM evaluations ORDER BY created_at, evaluation_id").fetchall()
        return [dict(row) for row in rows]

    def compare(self, baseline_id: str, candidate_id: str) -> dict:
        if baseline_id == candidate_id:
            raise ValueError("baseline and candidate must be different")
        baseline = self.get(baseline_id)
        candidate = self.get(candidate_id)
        if baseline is None or candidate is None:
            raise KeyError("unknown baseline or candidate evaluation")
        if baseline["dataset_sha256"] != candidate["dataset_sha256"]:
            raise ValueError("evaluations must use the exact same held-out dataset")
        if baseline["tokens"] != candidate["tokens"] or baseline["examples"] != candidate["examples"]:
            raise ValueError("evaluation coverage differs; comparison is not valid")
        delta = candidate["loss"] - baseline["loss"]
        outcome = "improved" if delta < 0 else "regressed" if delta > 0 else "unchanged"
        result = {
            "comparison_id": str(uuid4()),
            "baseline_id": baseline_id,
            "candidate_id": candidate_id,
            "outcome": outcome,
            "loss_delta": delta,
            "baseline_loss": baseline["loss"],
            "candidate_loss": candidate["loss"],
            "dataset_sha256": baseline["dataset_sha256"],
            "note": "Measurement only. Human review is required; no model was promoted or deployed.",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._connect() as db:
            db.execute(
                "INSERT INTO comparisons VALUES (?, ?, ?, ?, ?, ?)",
                (result["comparison_id"], baseline_id, candidate_id, outcome, delta, result["created_at"]),
            )
        return result

    def comparisons(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM comparisons ORDER BY created_at, comparison_id").fetchall()
        return [dict(row) for row in rows]


__all__ = ["ExperimentTracker"]
