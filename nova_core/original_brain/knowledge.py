"""Structured, reviewable knowledge graph backed by SQLite.

Facts are stored as subject-predicate-object triples with provenance and
confidence. New facts are pending by default; retrieval and traversal expose
approved facts only.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import re
import sqlite3
from pathlib import Path
from typing import Iterable
from uuid import uuid4


_WORDS = re.compile(r"[\\w']+", re.UNICODE)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _terms(value: str) -> set[str]:
    return {word.casefold() for word in _WORDS.findall(value) if len(word) > 1}


@dataclass(frozen=True)
class KnowledgeFact:
    fact_id: str
    subject: str
    predicate: str
    object: str
    category: str
    source: str
    confidence: float
    status: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class KnowledgeMatch:
    fact: KnowledgeFact
    score: float
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class KnowledgePath:
    start_entity: str
    end_entity: str
    path: tuple[KnowledgeFact, ...]


class KnowledgeStore:
    """SQLite triple store with explicit review and bounded graph traversal."""

    def __init__(self, database: str | Path) -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS knowledge_facts (
                    fact_id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object TEXT NOT NULL,
                    category TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK(confidence >= 0 AND confidence <= 1),
                    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected','archived')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_knowledge_status
                    ON knowledge_facts(status);
                CREATE INDEX IF NOT EXISTS idx_knowledge_subject
                    ON knowledge_facts(subject);
                CREATE INDEX IF NOT EXISTS idx_knowledge_object
                    ON knowledge_facts(object);
            """)

    @staticmethod
    def _from_row(row: sqlite3.Row) -> KnowledgeFact:
        return KnowledgeFact(**dict(row))

    def add_fact(
        self, subject: str, predicate: str, object: str, *,
        category: str = "general", source: str,
        confidence: float = 0.5,
    ) -> KnowledgeFact:
        values = (subject, predicate, object, category, source)
        if any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError("subject, predicate, object, category and source must be non-empty")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        fact_id, now = str(uuid4()), _now()
        with self._connect() as db:
            db.execute(
                "INSERT INTO knowledge_facts VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                (fact_id, subject.strip(), predicate.strip(), object.strip(),
                 category.strip(), source.strip(), float(confidence), now, now),
            )
            row = db.execute("SELECT * FROM knowledge_facts WHERE fact_id=?", (fact_id,)).fetchone()
        return self._from_row(row)

    def get(self, fact_id: str) -> KnowledgeFact | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM knowledge_facts WHERE fact_id=?", (fact_id,)).fetchone()
        return self._from_row(row) if row else None

    def review(self, fact_id: str, *, approve: bool) -> KnowledgeFact:
        if not isinstance(approve, bool):
            raise ValueError("approve must be a boolean")
        with self._connect() as db:
            row = db.execute("SELECT status FROM knowledge_facts WHERE fact_id=?", (fact_id,)).fetchone()
            if row is None:
                raise KeyError(fact_id)
            if row["status"] != "pending":
                raise ValueError("only pending facts can be reviewed")
            db.execute(
                "UPDATE knowledge_facts SET status=?, updated_at=? WHERE fact_id=?",
                ("approved" if approve else "rejected", _now(), fact_id),
            )
        result = self.get(fact_id)
        assert result is not None
        return result

    def archive(self, fact_id: str) -> KnowledgeFact:
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE knowledge_facts SET status='archived', updated_at=? "
                "WHERE fact_id=? AND status='approved'", (_now(), fact_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(fact_id)
        result = self.get(fact_id)
        assert result is not None
        return result

    def list_facts(self, *, status: str = "approved", category: str | None = None) -> list[KnowledgeFact]:
        if status not in {"pending", "approved", "rejected", "archived", "all"}:
            raise ValueError("invalid status")
        sql, params = "SELECT * FROM knowledge_facts WHERE 1=1", []
        if status != "all":
            sql += " AND status=?"
            params.append(status)
        if category is not None:
            sql += " AND category=?"
            params.append(category)
        sql += " ORDER BY updated_at DESC"
        with self._connect() as db:
            return [self._from_row(r) for r in db.execute(sql, params)]

    def retrieve(self, query: str, *, limit: int = 8) -> list[KnowledgeMatch]:
        if not isinstance(query, str) or not query.strip() or limit < 1:
            raise ValueError("query must be non-empty and limit must be positive")
        terms = _terms(query)
        if not terms:
            return []
        ranked = []
        for fact in self.list_facts():
            searchable = " ".join((fact.subject, fact.predicate, fact.object, fact.category))
            matched = terms & _terms(searchable)
            if matched:
                score = len(matched) / len(terms) * 0.8 + fact.confidence * 0.2
                ranked.append(KnowledgeMatch(fact, round(score, 4), tuple(sorted(matched))))
        ranked.sort(key=lambda item: (item.score, item.fact.confidence, item.fact.updated_at), reverse=True)
        return ranked[:limit]

    def traverse(self, start_entity: str, *, depth: int = 2, limit: int = 30) -> list[KnowledgePath]:
        """Return approved paths in either direction, bounded to depth 1..3."""
        if not isinstance(start_entity, str) or not start_entity.strip():
            raise ValueError("start_entity must be non-empty")
        if not 1 <= depth <= 3 or limit < 1:
            raise ValueError("depth must be 1..3 and limit must be positive")
        facts = self.list_facts()
        queue: list[tuple[str, tuple[KnowledgeFact, ...], frozenset[str]]] = [
            (start_entity.strip(), (), frozenset({start_entity.strip().casefold()}))
        ]
        results: list[KnowledgePath] = []
        while queue and len(results) < limit:
            entity, path, visited = queue.pop(0)
            if len(path) >= depth:
                continue
            for fact in facts:
                next_entity = None
                if fact.subject.casefold() == entity.casefold():
                    next_entity = fact.object
                elif fact.object.casefold() == entity.casefold():
                    next_entity = fact.subject
                if next_entity is None or next_entity.casefold() in visited:
                    continue
                next_path = path + (fact,)
                results.append(KnowledgePath(start_entity.strip(), next_entity, next_path))
                if len(results) >= limit:
                    break
                queue.append((next_entity, next_path, visited | {next_entity.casefold()}))
        return results
