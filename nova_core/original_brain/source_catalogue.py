"""Human-reviewed catalogue of candidate learning-source websites for NOVA.

A catalogue entry is only a lead. It is not a licence assertion, endorsement,
download permission, or training approval. Only explicitly reviewed entries can
contribute exact hostnames to the acquisition allowlist.
"""
from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from .corpus import ALLOWED_LICENSES

_LANGUAGES = {"hi", "en", "mixed"}
_STAGES = {"language", "conversation", "knowledge", "instructions", "reasoning"}
_STATUSES = {"candidate", "approved", "rejected"}


def _https(value: str, field: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError(f"{field} must be a plain HTTPS URL")
    return parsed.hostname.lower().rstrip(".")


@dataclass(frozen=True)
class SourceCandidate:
    source_id: str
    name: str
    homepage_url: str
    host: str
    languages: tuple[str, ...]
    stages: tuple[str, ...]
    description: str
    status: str
    license_name: str | None
    license_url: str | None
    review_note: str


REFERENCE_SOURCES = (
    {
        "name": "National Digital Library of India",
        "homepage_url": "https://ndl.iitkgp.ac.in/",
        "languages": ("hi", "en", "mixed"),
        "stages": ("language", "knowledge", "instructions", "reasoning"),
        "description": "Searchable Indian learning-resource catalogue. Individual item rights vary; inspect each record's rights metadata.",
    },
    {
        "name": "CLIx Open Educational Resources",
        "homepage_url": "https://clixoer.tiss.edu/",
        "languages": ("hi", "en", "mixed"),
        "stages": ("language", "conversation", "knowledge", "instructions"),
        "description": "Reported English and Hindi school learning resources; verify the current resource page and exact licence before reuse.",
    },
    {
        "name": "OpenStax",
        "homepage_url": "https://openstax.org/",
        "languages": ("en",),
        "stages": ("knowledge", "reasoning"),
        "description": "Peer-reviewed open textbooks. Check the licence and attribution terms on each specific book.",
    },
    {
        "name": "OER Commons",
        "homepage_url": "https://www.oercommons.org/",
        "languages": ("hi", "en", "mixed"),
        "stages": ("language", "conversation", "knowledge", "instructions", "reasoning"),
        "description": "Searchable OER discovery library with mixed rights; inspect each resource's licence individually.",
    },
)


def seed_reference_sources(catalogue: "SourceCatalogue") -> int:
    """Add starter discovery leads as candidates only; never pre-approve licences."""
    added = 0
    for source in REFERENCE_SOURCES:
        try:
            catalogue.add_candidate(**source)
        except ValueError as exc:
            if "already in the catalogue" not in str(exc):
                raise
        else:
            added += 1
    return added


class SourceCatalogue:
    """SQLite source directory; approval requires an explicit licence review."""

    def __init__(self, database: str | Path) -> None:
        self.database = str(database)
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS learning_sources (
                    source_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    homepage_url TEXT NOT NULL UNIQUE,
                    host TEXT NOT NULL,
                    languages TEXT NOT NULL,
                    stages TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('candidate','approved','rejected')),
                    license_name TEXT,
                    license_url TEXT,
                    review_note TEXT NOT NULL DEFAULT ''
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database)
        db.row_factory = sqlite3.Row
        return db

    def add_candidate(
        self,
        name: str,
        homepage_url: str,
        *,
        languages: tuple[str, ...] | list[str],
        stages: tuple[str, ...] | list[str],
        description: str = "",
    ) -> SourceCandidate:
        """Register a lead without assuming anything about its copyright terms."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("source name is required")
        host = _https(homepage_url, "homepage_url")
        langs = tuple(sorted(set(languages)))
        topics = tuple(sorted(set(stages)))
        if not langs or not set(langs) <= _LANGUAGES:
            raise ValueError("languages must contain hi, en or mixed")
        if not topics or not set(topics) <= _STAGES:
            raise ValueError("stages contain an unknown curriculum stage")
        if not isinstance(description, str):
            raise ValueError("description must be text")
        source_id = hashlib.sha256(homepage_url.strip().encode("utf-8")).hexdigest()[:24]
        try:
            with self._connect() as db:
                db.execute(
                    """INSERT INTO learning_sources
                    (source_id,name,homepage_url,host,languages,stages,description,status)
                    VALUES(?,?,?,?,?,?,?,'candidate')""",
                    (source_id, name.strip(), homepage_url.strip(), host,
                     ",".join(langs), ",".join(topics), description.strip()),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("source URL is already in the catalogue") from exc
        return self.get(source_id)  # type: ignore[return-value]

    def get(self, source_id: str) -> SourceCandidate | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM learning_sources WHERE source_id=?", (source_id,)
            ).fetchone()
        return self._candidate(row) if row else None

    def list(
        self,
        *,
        language: str | None = None,
        stage: str | None = None,
        status: str | None = None,
    ) -> list[SourceCandidate]:
        if language is not None and language not in _LANGUAGES:
            raise ValueError("unknown language filter")
        if stage is not None and stage not in _STAGES:
            raise ValueError("unknown curriculum stage filter")
        if status is not None and status not in _STATUSES:
            raise ValueError("unknown source status filter")
        with self._connect() as db:
            rows = db.execute("SELECT * FROM learning_sources ORDER BY name COLLATE NOCASE").fetchall()
        items = [self._candidate(row) for row in rows]
        return [
            item for item in items
            if (language is None or language in item.languages or "mixed" in item.languages)
            and (stage is None or stage in item.stages)
            and (status is None or item.status == status)
        ]

    def review(
        self,
        source_id: str,
        *,
        approve: bool,
        license_name: str | None = None,
        license_url: str | None = None,
        note: str = "",
    ) -> SourceCandidate:
        """Approve only after a human checked the exact source and licence terms."""
        if not isinstance(approve, bool) or not isinstance(note, str):
            raise ValueError("approve must be boolean and note must be text")
        item = self.get(source_id)
        if item is None:
            raise KeyError(source_id)
        if item.status != "candidate":
            raise ValueError("only candidate sources can be reviewed")
        if approve:
            if license_name not in ALLOWED_LICENSES or not isinstance(license_url, str):
                raise ValueError("approval requires an accepted, explicitly checked licence")
            _https(license_url, "license_url")
        elif license_name is not None or license_url is not None:
            raise ValueError("rejected sources cannot receive licence metadata")
        with self._connect() as db:
            cursor = db.execute(
                """UPDATE learning_sources SET status=?,license_name=?,license_url=?,review_note=?
                   WHERE source_id=? AND status='candidate'""",
                ("approved" if approve else "rejected", license_name if approve else None,
                 license_url if approve else None, note.strip(), source_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("source was already reviewed")
        return self.get(source_id)  # type: ignore[return-value]

    def approved_hosts(self) -> frozenset[str]:
        """Return exact hosts for sources whose licence was explicitly reviewed."""
        return frozenset(item.host for item in self.list(status="approved"))

    @staticmethod
    def _candidate(row: sqlite3.Row) -> SourceCandidate:
        return SourceCandidate(
            source_id=row["source_id"], name=row["name"],
            homepage_url=row["homepage_url"], host=row["host"],
            languages=tuple(filter(None, row["languages"].split(","))),
            stages=tuple(filter(None, row["stages"].split(","))),
            description=row["description"], status=row["status"],
            license_name=row["license_name"], license_url=row["license_url"],
            review_note=row["review_note"],
        )


__all__ = ["REFERENCE_SOURCES", "SourceCandidate", "SourceCatalogue", "seed_reference_sources"]
