"""Human-reviewed learning queue and approved dataset export for NOVA.

Capturing an experience never grants training permission. A record must pass
the learning policy and receive an explicit review approval before export.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

from .experience import Experience
from .learning_policy import assess_training_candidate


@dataclass(frozen=True)
class LearningItem:
    experience: Experience
    status: str
    review_note: str


@dataclass(frozen=True)
class LearningMatch:
    item: LearningItem
    score: float
    matched_terms: tuple[str, ...]


_WORDS = re.compile(r"[\\w]+", re.UNICODE)
_STOP = {"the", "and", "for", "with", "that", "this", "from", "have", "your", "you", "are", "was", "will", "what", "how", "का", "की", "के", "और", "है", "हैं", "में", "से"}


def _terms(value: str) -> set[str]:
    return {word.casefold() for word in _WORDS.findall(value) if len(word) > 1 and word.casefold() not in _STOP}


class LearningQueue:
    """SQLite queue for experiences awaiting an explicit human review."""

    def __init__(self, database: str | Path) -> None:
        self.database = str(database)
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS learning_items (
                    experience_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
                    review_note TEXT NOT NULL DEFAULT ''
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database)
        db.row_factory = sqlite3.Row
        return db

    def capture(self, experience: Experience) -> LearningItem:
        """Store a traceable experience; never auto-approve it."""
        if not isinstance(experience, Experience):
            raise TypeError("experience must be an Experience")
        with self._connect() as db:
            db.execute(
                "INSERT INTO learning_items(experience_id,payload,status) VALUES(?,?,?)",
                (experience.experience_id, json.dumps(experience.to_dict(), ensure_ascii=False), "pending"),
            )
        return LearningItem(experience, "pending", "")

    def get(self, experience_id: str) -> LearningItem | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT payload,status,review_note FROM learning_items WHERE experience_id=?",
                (experience_id,),
            ).fetchone()
        return self._item(row) if row else None

    def list(self, status: str | None = None) -> list[LearningItem]:
        if status is not None and status not in {"pending", "approved", "rejected"}:
            raise ValueError("invalid learning status")
        with self._connect() as db:
            if status:
                rows = db.execute(
                    "SELECT payload,status,review_note FROM learning_items WHERE status=? ORDER BY rowid",
                    (status,),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT payload,status,review_note FROM learning_items ORDER BY rowid"
                ).fetchall()
        return [self._item(row) for row in rows]

    def retrieve_approved(self, query: str, *, limit: int = 5) -> list[LearningMatch]:
        """Recall only explicitly approved experiences relevant to a query.

        Retrieval is lexical and explainable; it does not establish that a
        recalled experience is universally correct. Pending and rejected
        records are always excluded.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty text")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        query_terms = _terms(query)
        if not query_terms:
            return []
        matches = []
        for item in self.list("approved"):
            experience_terms = _terms(
                item.experience.summary + " " + item.experience.kind.value
                + " " + item.review_note
            )
            overlap = query_terms & experience_terms
            if not overlap:
                continue
            matches.append(LearningMatch(
                item=item,
                score=round(len(overlap) / len(query_terms), 4),
                matched_terms=tuple(sorted(overlap)),
            ))
        matches.sort(
            key=lambda match: (
                match.score,
                match.item.experience.created_at,
                match.item.experience.experience_id,
            ),
            reverse=True,
        )
        return matches[:limit]

    def review(self, experience_id: str, *, approve: bool, note: str = "") -> LearningItem:
        """Approve only eligible, consented records after an explicit review."""
        if not isinstance(approve, bool):
            raise ValueError("approve must be a boolean")
        if not isinstance(note, str):
            raise ValueError("review note must be text")
        item = self.get(experience_id)
        if item is None:
            raise KeyError(experience_id)
        if item.status != "pending":
            raise ValueError("only pending experiences can be reviewed")
        decision = assess_training_candidate(item.experience)
        if approve and not decision.accepted:
            raise ValueError("experience is not eligible: " + decision.reason)
        status = "approved" if approve else "rejected"
        review_note = note.strip() or decision.reason
        with self._connect() as db:
            db.execute(
                "UPDATE learning_items SET status=?, review_note=? WHERE experience_id=? AND status='pending'",
                (status, review_note, experience_id),
            )
        return self.get(experience_id)  # type: ignore[return-value]

    def export_approved(
        self,
        destination: str | Path,
        *,
        source_title: str,
        source_url: str,
        license_name: str,
        license_url: str,
        split: str = "train",
    ) -> int:
        """Export only reviewed items with consent and complete provenance."""
        metadata = (source_title, source_url, license_name, license_url)
        if not all(isinstance(value, str) and value.strip() for value in metadata):
            raise ValueError("complete source and license provenance is required")
        if split not in {"train", "eval"}:
            raise ValueError("split must be train or eval")
        from urllib.parse import urlparse
        for value in (source_url, license_url):
            parsed = urlparse(value)
            if parsed.scheme != "https" or not parsed.netloc:
                raise ValueError("source and license URLs must use HTTPS")

        rows = self.list("approved")
        if not rows:
            return 0
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with target.open("a", encoding="utf-8") as stream:
            for item in rows:
                record = {
                    "text": item.experience.summary,
                    "approved_for_training": True,
                    "experience_id": item.experience.experience_id,
                    "source_title": source_title,
                    "source_url": source_url,
                    "license": license_name,
                    "license_url": license_url,
                    "split": split,
                    "review_note": item.review_note,
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
        return count

    @staticmethod
    def _item(row: sqlite3.Row) -> LearningItem:
        data = json.loads(row["payload"])
        from .experience import ExperienceKind
        data["kind"] = ExperienceKind(data["kind"])
        experience = Experience(**data)
        return LearningItem(experience, row["status"], row["review_note"])


__all__ = ["LearningItem", "LearningMatch", "LearningQueue"]
