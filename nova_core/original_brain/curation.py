"""Provenance-aware intake and human review for external learning material.

This module does not scrape or approve material automatically. It stores candidate
text with source/licence metadata, requires explicit review, and exports only
approved records to the existing JSONL corpus format.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from .corpus import ALLOWED_LICENSES
from .curriculum import CURRICULUM_STAGES

_LANGUAGES = {"hi", "en", "mixed"}
_STAGES = {name for name, _ in CURRICULUM_STAGES}
_STATUSES = {"pending", "approved", "rejected"}


def _normalise_text(value: str) -> str:
    return " ".join(value.casefold().split())


def _https_url(value: str, field: str) -> None:
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"{field} must be an HTTPS URL")


def _secret_like(text: str) -> bool:
    patterns = (
        r"(?i)\b(api[_-]?key|password|secret|access[_-]?token)\b\s*[:=]",
        r"\bsk-[A-Za-z0-9_-]{12,}\b",
    )
    return any(re.search(pattern, text) for pattern in patterns)


@dataclass(frozen=True)
class Material:
    material_id: str
    text: str
    source_title: str
    source_url: str
    license_name: str
    license_url: str
    language: str
    stage: str
    status: str
    split: str | None
    review_note: str


class MaterialCuration:
    """SQLite inbox for external material; nothing is trainable while pending."""

    def __init__(self, database: str | Path) -> None:
        self.database = str(database)
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS curated_material (
                    material_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    text_hash TEXT NOT NULL UNIQUE,
                    source_title TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    license_name TEXT NOT NULL,
                    license_url TEXT NOT NULL,
                    language TEXT NOT NULL CHECK(language IN ('hi','en','mixed')),
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
                    split TEXT CHECK(split IS NULL OR split IN ('train','eval')),
                    review_note TEXT NOT NULL DEFAULT ''
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database)
        db.row_factory = sqlite3.Row
        return db

    def add(
        self,
        text: str,
        *,
        source_title: str,
        source_url: str,
        license_name: str,
        license_url: str,
        language: str,
        stage: str,
    ) -> Material:
        """Add one candidate. Provenance is checked, but licence truth is not inferred."""
        fields = (text, source_title, source_url, license_name, license_url)
        if not all(isinstance(value, str) and value.strip() for value in fields):
            raise ValueError("text and complete source/licence metadata are required")
        if len(text.strip()) < 20:
            raise ValueError("material is too short to curate")
        _https_url(source_url, "source_url")
        _https_url(license_url, "license_url")
        if license_name not in ALLOWED_LICENSES:
            raise ValueError("unsupported or unverified license label")
        if language not in _LANGUAGES:
            raise ValueError("language must be hi, en or mixed")
        if stage not in _STAGES:
            raise ValueError("unknown curriculum stage")
        if _secret_like(text):
            raise ValueError("material appears to contain credential-like content")
        fingerprint = hashlib.sha256(_normalise_text(text).encode("utf-8")).hexdigest()
        material_id = hashlib.sha256((fingerprint + source_url).encode("utf-8")).hexdigest()[:32]
        with self._connect() as db:
            try:
                db.execute(
                    """INSERT INTO curated_material
                    (material_id,text,text_hash,source_title,source_url,license_name,
                     license_url,language,stage,status)
                    VALUES(?,?,?,?,?,?,?,?,?,'pending')""",
                    (material_id, text.strip(), fingerprint, source_title.strip(),
                     source_url.strip(), license_name, license_url.strip(), language, stage),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("duplicate material text already exists in the curation inbox") from exc
        return self.get(material_id)  # type: ignore[return-value]

    def get(self, material_id: str) -> Material | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM curated_material WHERE material_id=?", (material_id,)
            ).fetchone()
        return self._material(row) if row else None

    def list(self, status: str | None = None) -> list[Material]:
        if status is not None and status not in _STATUSES:
            raise ValueError("invalid curation status")
        with self._connect() as db:
            if status:
                rows = db.execute(
                    "SELECT * FROM curated_material WHERE status=? ORDER BY rowid", (status,)
                ).fetchall()
            else:
                rows = db.execute("SELECT * FROM curated_material ORDER BY rowid").fetchall()
        return [self._material(row) for row in rows]

    def review(
        self,
        material_id: str,
        *,
        approve: bool,
        split: str | None = None,
        note: str = "",
    ) -> Material:
        """Explicitly approve or reject a pending record after human source review."""
        if not isinstance(approve, bool):
            raise ValueError("approve must be a boolean")
        if not isinstance(note, str):
            raise ValueError("review note must be text")
        item = self.get(material_id)
        if item is None:
            raise KeyError(material_id)
        if item.status != "pending":
            raise ValueError("only pending material can be reviewed")
        if approve:
            if split not in {"train", "eval"}:
                raise ValueError("approved material needs an explicit train or eval split")
            if item.license_name not in ALLOWED_LICENSES:
                raise ValueError("licence is not on the accepted list")
            _https_url(item.source_url, "source_url")
            _https_url(item.license_url, "license_url")
            if _secret_like(item.text):
                raise ValueError("material appears to contain credential-like content")
            with self._connect() as db:
                conflict = db.execute(
                    """SELECT 1 FROM curated_material
                       WHERE source_url=? AND status='approved' AND split<>? LIMIT 1""",
                    (item.source_url, split),
                ).fetchone()
            if conflict:
                raise ValueError("one source URL cannot be assigned to both train and eval")
        elif split is not None:
            raise ValueError("rejected material cannot receive a dataset split")
        with self._connect() as db:
            cursor = db.execute(
                """UPDATE curated_material SET status=?, split=?, review_note=?
                   WHERE material_id=? AND status='pending'""",
                ("approved" if approve else "rejected", split if approve else None,
                 note.strip(), material_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("material was already reviewed")
        return self.get(material_id)  # type: ignore[return-value]

    def export_approved(self, destination: str | Path) -> int:
        """Atomically write a clean JSONL corpus containing approved items only."""
        rows = self.list("approved")
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=target.name, suffix=".tmp", dir=str(target.parent))
        os.close(fd)
        try:
            with open(temporary, "w", encoding="utf-8") as stream:
                for item in rows:
                    record = {
                        "text": item.text,
                        "approved_for_training": True,
                        "source_title": item.source_title,
                        "source_url": item.source_url,
                        "license": item.license_name,
                        "license_url": item.license_url,
                        "split": item.split,
                        "language": item.language,
                        "stage": item.stage,
                        "curation_id": item.material_id,
                        "review_note": item.review_note,
                    }
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return len(rows)

    @staticmethod
    def _material(row: sqlite3.Row) -> Material:
        return Material(
            material_id=row["material_id"], text=row["text"],
            source_title=row["source_title"], source_url=row["source_url"],
            license_name=row["license_name"], license_url=row["license_url"],
            language=row["language"], stage=row["stage"], status=row["status"],
            split=row["split"], review_note=row["review_note"],
        )


__all__ = ["Material", "MaterialCuration"]
