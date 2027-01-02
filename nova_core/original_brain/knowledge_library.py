"""Provenance-aware searchable document library for NOVA's private brain.

Documents are pending by default. Only explicitly approved documents are searchable.
This library is separate from neural training: retrieval approval never means that
content is automatically exported into model weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import math
import re
import sqlite3
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

from .corpus import ALLOWED_LICENSES

_WORDS = re.compile(r"[\w']+", re.UNICODE)
_LANGUAGES = {"en", "hi", "mixed"}
_STATUSES = {"pending", "approved", "rejected"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _terms(value: str) -> list[str]:
    return [word.casefold() for word in _WORDS.findall(value) if len(word) > 1]


def _chunks(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split text into bounded, paragraph-aware chunks with small overlap."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs or [text.strip()]:
        while len(paragraph) > max_chars:
            piece, paragraph = paragraph[:max_chars], paragraph[max_chars - overlap:]
            if current:
                chunks.append(current)
                current = ""
            chunks.append(piece)
        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if current and overlap else ""
            current = f"{tail}\n{paragraph}".strip() if tail else paragraph
            if len(current) > max_chars:
                current = current[-max_chars:]
    if current:
        chunks.append(current)
    return chunks


@dataclass(frozen=True)
class KnowledgeDocument:
    document_id: str
    title: str
    text: str
    source_url: str
    license_name: str
    license_url: str
    language: str
    category: str
    status: str
    created_at: str
    reviewed_at: str | None


@dataclass(frozen=True)
class KnowledgeChunk:
    document_id: str
    title: str
    text: str
    source_url: str
    license_name: str
    language: str
    category: str
    score: float
    matched_terms: tuple[str, ...]


class KnowledgeLibrary:
    """SQLite document store with provenance, explicit review and lexical retrieval."""

    def __init__(self, database: str | Path, *, chunk_chars: int = 1200, overlap: int = 120) -> None:
        if chunk_chars < 200 or overlap < 0 or overlap >= chunk_chars:
            raise ValueError("chunk_chars must be >=200 and overlap must be smaller")
        self.database = str(database)
        self.chunk_chars, self.overlap = chunk_chars, overlap
        if self.database != ":memory:":
            Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS knowledge_documents (
                    document_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    content_hash TEXT NOT NULL UNIQUE,
                    source_url TEXT NOT NULL,
                    license_name TEXT NOT NULL,
                    license_url TEXT NOT NULL,
                    language TEXT NOT NULL CHECK(language IN ('en','hi','mixed')),
                    category TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT
                );
                CREATE TABLE IF NOT EXISTS knowledge_chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL REFERENCES knowledge_documents(document_id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    UNIQUE(document_id, ordinal)
                );
                CREATE INDEX IF NOT EXISTS idx_knowledge_documents_status
                    ON knowledge_documents(status);
                CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_document
                    ON knowledge_chunks(document_id, ordinal);
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @staticmethod
    def _document(row: sqlite3.Row) -> KnowledgeDocument:
        return KnowledgeDocument(**dict(row))

    def add_document(
        self, title: str, text: str, *, source_url: str, license_name: str,
        license_url: str, language: str, category: str,
    ) -> KnowledgeDocument:
        """Store a pending candidate; metadata presence is checked, truth is not inferred."""
        values = (title, text, source_url, license_name, license_url, language, category)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("all document content and provenance fields are required")
        if len(text.strip()) < 80:
            raise ValueError("document text must contain at least 80 characters")
        if len(text) > 5_000_000:
            raise ValueError("document exceeds the 5 MB text limit")
        for field, url in (("source_url", source_url), ("license_url", license_url)):
            parsed = urlparse(url)
            if parsed.scheme != "https" or not parsed.netloc:
                raise ValueError(f"{field} must be an HTTPS URL")
        if license_name not in ALLOWED_LICENSES:
            raise ValueError("licence label is not on the accepted list")
        if language not in _LANGUAGES:
            raise ValueError("language must be en, hi or mixed")
        clean_text = text.strip()
        fingerprint = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
        document_id, now = str(uuid4()), _now()
        pieces = _chunks(clean_text, self.chunk_chars, self.overlap)
        with self._connect() as db:
            try:
                db.execute(
                    """INSERT INTO knowledge_documents
                    VALUES(?,?,?,?,?,?,?,?,?,'pending',?,NULL)""",
                    (document_id, title.strip(), clean_text, fingerprint, source_url.strip(),
                     license_name, license_url.strip(), language, category.strip(), now),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("duplicate document content already exists") from exc
            db.executemany(
                "INSERT INTO knowledge_chunks(document_id,ordinal,text) VALUES(?,?,?)",
                [(document_id, index, piece) for index, piece in enumerate(pieces)],
            )
        result = self.get_document(document_id)
        assert result is not None
        return result

    def get_document(self, document_id: str) -> KnowledgeDocument | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT document_id,title,text,source_url,license_name,license_url,language,category,status,created_at,reviewed_at "
                "FROM knowledge_documents WHERE document_id=?", (document_id,)
            ).fetchone()
        return self._document(row) if row else None

    def review(self, document_id: str, *, approve: bool) -> KnowledgeDocument:
        if not isinstance(approve, bool):
            raise ValueError("approve must be a boolean")
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE knowledge_documents SET status=?, reviewed_at=? "
                "WHERE document_id=? AND status='pending'",
                ("approved" if approve else "rejected", _now(), document_id),
            )
            if cursor.rowcount != 1:
                exists = db.execute(
                    "SELECT 1 FROM knowledge_documents WHERE document_id=?", (document_id,)
                ).fetchone()
                if not exists:
                    raise KeyError(document_id)
                raise ValueError("only pending documents can be reviewed")
        result = self.get_document(document_id)
        assert result is not None
        return result

    def list_documents(self, *, status: str = "pending", limit: int = 100) -> list[KnowledgeDocument]:
        if status not in _STATUSES | {"all"} or limit < 1:
            raise ValueError("invalid status or limit")
        sql = "SELECT document_id,title,text,source_url,license_name,license_url,language,category,status,created_at,reviewed_at FROM knowledge_documents"
        params: list[object] = []
        if status != "all":
            sql += " WHERE status=?"
            params.append(status)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as db:
            return [self._document(row) for row in db.execute(sql, params)]

    def search(self, query: str, *, limit: int = 8) -> list[KnowledgeChunk]:
        """Search approved chunks only; returns source metadata with every result."""
        if not isinstance(query, str) or not query.strip() or not 1 <= limit <= 100:
            raise ValueError("query must be non-empty and limit must be between 1 and 100")
        terms = set(_terms(query))
        if not terms:
            return []
        with self._connect() as db:
            rows = db.execute("""
                SELECT d.document_id,d.title,d.source_url,d.license_name,d.language,d.category,
                       c.text
                FROM knowledge_chunks c
                JOIN knowledge_documents d ON d.document_id=c.document_id
                WHERE d.status='approved'
            """).fetchall()
            total_docs = db.execute(
                "SELECT COUNT(*) FROM knowledge_documents WHERE status='approved'"
            ).fetchone()[0]
        if not rows:
            return []
        document_frequency: dict[str, int] = {}
        for row in rows:
            present = set(_terms(row["text"]))
            for term in terms & present:
                document_frequency[term] = document_frequency.get(term, 0) + 1
        matches: list[KnowledgeChunk] = []
        for row in rows:
            tokens = _terms(row["text"])
            present = set(tokens)
            matched = terms & present
            if not matched:
                continue
            tf = sum(tokens.count(term) for term in matched)
            idf = sum(math.log(1 + (total_docs + 1) / (document_frequency.get(term, 0) + 1)) for term in matched)
            score = (1 + math.log(tf)) * idf * (len(matched) / len(terms))
            matches.append(KnowledgeChunk(
                document_id=row["document_id"], title=row["title"], text=row["text"],
                source_url=row["source_url"], license_name=row["license_name"],
                language=row["language"], category=row["category"],
                score=round(score, 6), matched_terms=tuple(sorted(matched)),
            ))
        matches.sort(key=lambda item: (item.score, item.title), reverse=True)
        return matches[:limit]

    def stats(self) -> dict[str, int]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT status,COUNT(*) AS count FROM knowledge_documents GROUP BY status"
            ).fetchall()
            chunks = db.execute("SELECT COUNT(*) FROM knowledge_chunks").fetchone()[0]
        result = {status: 0 for status in _STATUSES}
        result.update({row["status"]: row["count"] for row in rows})
        result["chunks"] = chunks
        return result


__all__ = ["KnowledgeChunk", "KnowledgeDocument", "KnowledgeLibrary"]
