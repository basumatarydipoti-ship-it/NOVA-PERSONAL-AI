"""Persistent SQLite memory store for NOVA's isolated original brain.

Memory writes are explicit. Retrieval is lexical and explainable; no model is
used to invent, merge or silently rewrite stored facts.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Iterable
from uuid import uuid4


_STOP = {"the", "and", "for", "with", "that", "this", "from", "have", "your", "you",
         "are", "was", "will", "about", "into", "what", "when", "where", "how",
         "का", "की", "के", "और", "है", "हैं", "को", "में", "से", "पर", "यह", "वह"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _unicode_tokens(value: str) -> list[str]:
    """Tokenize letters, numbers and combining marks across writing systems."""
    tokens: list[str] = []
    current: list[str] = []
    for char in value:
        category = unicodedata.category(char)
        if category[0] in {"L", "N", "M"} or (
            char in {"'", "’"} and current
        ):
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def _term_counts(value: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for raw in _unicode_tokens(value):
        word = raw.casefold()
        if len(word) > 1 and word not in _STOP:
            counts[word] = counts.get(word, 0) + 1
    return counts


def _terms(value: str) -> set[str]:
    return set(_term_counts(value))


@dataclass(frozen=True)
class Memory:
    memory_id: str
    content: str
    category: str
    importance: int
    source: str
    created_at: str
    updated_at: str
    access_count: int
    tags: tuple[str, ...]
    status: str = "active"


@dataclass(frozen=True)
class MemoryMatch:
    memory: Memory
    score: float
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class MemoryLink:
    source_id: str
    target_id: str
    relation: str
    created_at: str


class MemoryStore:
    """Small standard-library SQLite store. Create one per database path."""

    def __init__(self, database: str | Path) -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL,
                    importance INTEGER NOT NULL CHECK (importance BETWEEN 1 AND 5),
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active'
                );
                CREATE TABLE IF NOT EXISTS memory_tags (
                    memory_id TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
                    tag TEXT NOT NULL,
                    PRIMARY KEY (memory_id, tag)
                );
                CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status);
                CREATE TABLE IF NOT EXISTS memory_links (
                    source_id TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
                    target_id TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
                    relation TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (source_id, target_id, relation),
                    CHECK (source_id != target_id)
                );
            """)

    @staticmethod
    def _row_to_memory(row: sqlite3.Row, tags: Iterable[str]) -> Memory:
        return Memory(
            memory_id=row["memory_id"], content=row["content"],
            category=row["category"], importance=row["importance"],
            source=row["source"], created_at=row["created_at"],
            updated_at=row["updated_at"], access_count=row["access_count"],
            tags=tuple(tags), status=row["status"],
        )

    def _get(self, db: sqlite3.Connection, memory_id: str) -> Memory | None:
        row = db.execute("SELECT * FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
        if row is None:
            return None
        tags = [r["tag"] for r in db.execute(
            "SELECT tag FROM memory_tags WHERE memory_id=? ORDER BY tag", (memory_id,)
        )]
        return self._row_to_memory(row, tags)

    def add(
        self, content: str, *, category: str = "general", importance: int = 3,
        source: str = "user_provided", tags: Iterable[str] = (),
    ) -> Memory:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("memory content must be non-empty")
        if (isinstance(importance, bool) or not isinstance(importance, int)
                or not 1 <= importance <= 5):
            raise ValueError("importance must be an integer between 1 and 5")
        if not isinstance(category, str) or not category.strip():
            raise ValueError("category must be non-empty text")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be non-empty text")
        if isinstance(tags, (str, bytes)):
            raise ValueError("tags must be an iterable of non-empty text values, not a string")
        try:
            tag_values = tuple(tags)
        except TypeError as exc:
            raise ValueError("tags must be an iterable of non-empty text values") from exc
        if any(not isinstance(tag, str) for tag in tag_values):
            raise ValueError("every tag must be text")
        memory_id, now = str(uuid4()), _now()
        clean_tags = sorted({tag.strip().casefold() for tag in tag_values if tag.strip()})
        with self._connect() as db:
            db.execute(
                "INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, 0, 'active')",
                (memory_id, content.strip(), category.strip(), importance, source.strip(), now, now),
            )
            db.executemany(
                "INSERT INTO memory_tags(memory_id, tag) VALUES (?, ?)",
                [(memory_id, tag) for tag in clean_tags],
            )
            result = self._get(db, memory_id)
        assert result is not None
        return result

    def get(self, memory_id: str) -> Memory | None:
        with self._connect() as db:
            return self._get(db, memory_id)

    def list(self, *, category: str | None = None, include_archived: bool = False) -> list[Memory]:
        query = "SELECT memory_id FROM memories WHERE 1=1"
        params: list[object] = []
        if not include_archived:
            query += " AND status='active'"
        if category is not None:
            query += " AND category=?"
            params.append(category)
        query += " ORDER BY importance DESC, updated_at DESC"
        with self._connect() as db:
            ids = [r["memory_id"] for r in db.execute(query, params)]
            return [memory for mid in ids if (memory := self._get(db, mid)) is not None]

    def correct(
        self, memory_id: str, corrected_content: str, *,
        category: str | None = None, importance: int | None = None,
        tags: Iterable[str] | None = None,
    ) -> Memory:
        if not corrected_content.strip():
            raise ValueError("corrected_content must be non-empty")
        if importance is not None and not 1 <= importance <= 5:
            raise ValueError("importance must be between 1 and 5")
        with self._connect() as db:
            if self._get(db, memory_id) is None:
                raise KeyError(memory_id)
            db.execute(
                "UPDATE memories SET content=?, category=COALESCE(?, category), "
                "importance=COALESCE(?, importance), updated_at=? WHERE memory_id=?",
                (corrected_content.strip(), category, importance, _now(), memory_id),
            )
            if tags is not None:
                db.execute("DELETE FROM memory_tags WHERE memory_id=?", (memory_id,))
                db.executemany(
                    "INSERT INTO memory_tags(memory_id, tag) VALUES (?, ?)",
                    [(memory_id, tag) for tag in sorted({t.strip().casefold() for t in tags if t.strip()})],
                )
            result = self._get(db, memory_id)
        assert result is not None
        return result

    def archive(self, memory_id: str) -> None:
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE memories SET status='archived', updated_at=? WHERE memory_id=?",
                (_now(), memory_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(memory_id)

    def retrieve(self, query: str, *, limit: int = 5) -> list[MemoryMatch]:
        """Rank active memories with BM25, importance and light access signals."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty")
        if limit < 1:
            raise ValueError("limit must be positive")
        query_terms = _term_counts(query)
        if not query_terms:
            return []

        candidates = self.list()
        if not candidates:
            return []
        documents = [
            _term_counts(memory.content + " " + memory.category + " " + " ".join(memory.tags))
            for memory in candidates
        ]
        document_frequency: dict[str, int] = {}
        for document in documents:
            for term in document:
                document_frequency[term] = document_frequency.get(term, 0) + 1
        average_length = max(
            sum(sum(document.values()) for document in documents) / len(documents),
            1.0,
        )
        total_documents = len(documents)
        k1, b = 1.5, 0.75
        ranked: list[MemoryMatch] = []
        for memory, document in zip(candidates, documents):
            matched = set(query_terms) & set(document)
            if not matched:
                continue
            length = sum(document.values())
            score = 0.0
            for term in matched:
                frequency = document[term]
                df = document_frequency[term]
                inverse_frequency = math.log(
                    1.0 + (total_documents - df + 0.5) / (df + 0.5)
                )
                denominator = frequency + k1 * (
                    1.0 - b + b * length / average_length
                )
                score += inverse_frequency * (
                    frequency * (k1 + 1.0) / denominator
                )
            score += (memory.importance / 5) * 0.05
            score += min(memory.access_count, 10) * 0.005
            ranked.append(
                MemoryMatch(memory, round(score, 4), tuple(sorted(matched)))
            )
        ranked.sort(
            key=lambda item: (item.score, item.memory.importance, item.memory.updated_at),
            reverse=True,
        )
        selected = ranked[:limit]
        if selected:
            with self._connect() as db:
                db.executemany(
                    "UPDATE memories SET access_count=access_count+1 WHERE memory_id=?",
                    [(item.memory.memory_id,) for item in selected],
                )
        return selected

    def retrieve_semantic(
        self, query: str, encoder, *, limit: int = 5,
        minimum_score: float = -1.0,
    ) -> list[MemoryMatch]:
        """Rank active memories with an explicitly trained semantic encoder."""
        from .semantic_memory import SemanticMemoryEncoder
        if not isinstance(encoder, SemanticMemoryEncoder):
            raise TypeError("encoder must be a SemanticMemoryEncoder")
        if not encoder.is_trained:
            raise ValueError("semantic encoder must be trained before retrieval")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty")
        if limit < 1 or not math.isfinite(minimum_score) or not -1.0 <= minimum_score <= 1.0:
            raise ValueError("invalid limit or minimum_score")
        memories = self.list()
        if not memories:
            return []
        ranked = encoder.rank(
            query,
            [item.content + " " + " ".join(item.tags) for item in memories],
            limit=min(limit, len(memories)),
        )
        results = [
            MemoryMatch(memories[index], round(score, 4), ("semantic:encoder",))
            for index, score in ranked if score >= minimum_score
        ]
        if results:
            with self._connect() as db:
                db.executemany(
                    "UPDATE memories SET access_count=access_count+1 WHERE memory_id=?",
                    [(item.memory.memory_id,) for item in results],
                )
        return results

    def retrieve_hybrid(
        self, query: str, encoder, *, limit: int = 5,
        lexical_weight: float = 0.5, semantic_weight: float = 0.5,
    ) -> list[MemoryMatch]:
        """Blend BM25 and trained semantic scores with visible provenance."""
        if not math.isfinite(lexical_weight) or not math.isfinite(semantic_weight):
            raise ValueError("retrieval weights must be finite")
        if lexical_weight < 0 or semantic_weight < 0 or lexical_weight + semantic_weight <= 0:
            raise ValueError("retrieval weights must be non-negative and not both zero")
        if limit < 1:
            raise ValueError("limit must be positive")
        total = lexical_weight + semantic_weight
        lw, sw = lexical_weight / total, semantic_weight / total
        lexical = {m.memory.memory_id: m for m in self.retrieve(query, limit=max(limit * 3, limit))}
        semantic = {m.memory.memory_id: m for m in self.retrieve_semantic(
            query, encoder, limit=max(limit * 3, limit)
        )}
        combined = {}
        for memory_id in lexical.keys() | semantic.keys():
            left, right = lexical.get(memory_id), semantic.get(memory_id)
            memory = left.memory if left is not None else right.memory
            lexical_score = left.score if left is not None else 0.0
            semantic_score = ((right.score + 1.0) / 2.0) if right is not None else 0.0
            terms = set(left.matched_terms if left is not None else ())
            if right is not None:
                terms.update(right.matched_terms)
            combined[memory_id] = MemoryMatch(
                memory, round(lw * lexical_score + sw * semantic_score, 4),
                tuple(sorted(terms)),
            )
        ranked = sorted(
            combined.values(),
            key=lambda item: (item.score, item.memory.importance, item.memory.updated_at),
            reverse=True,
        )
        return ranked[:limit]

    def retrieve_many(self, queries: Iterable[str], *, limit: int = 5) -> list[MemoryMatch]:
        """Rank memories across several related turns without duplicating results.

        The first query is the current request; later queries provide conversational
        context and receive a smaller contribution. Each memory is returned once.
        """
        if limit < 1:
            raise ValueError("limit must be positive")
        clean_queries = []
        seen_queries = set()
        for query in queries:
            if not isinstance(query, str) or not query.strip():
                continue
            normalized = query.strip().casefold()
            if normalized not in seen_queries and _terms(query):
                clean_queries.append(query.strip())
                seen_queries.add(normalized)
        if not clean_queries:
            return []

        combined: dict[str, tuple[Memory, float, set[str]]] = {}
        for index, query in enumerate(clean_queries):
            weight = 1.0 if index == 0 else 0.55 / index
            for match in self.retrieve(query, limit=max(limit * 3, limit)):
                memory_id = match.memory.memory_id
                if memory_id not in combined:
                    combined[memory_id] = (match.memory, match.score * weight, set(match.matched_terms))
                else:
                    memory, score, terms = combined[memory_id]
                    terms.update(match.matched_terms)
                    combined[memory_id] = (memory, max(score, match.score * weight) + min(0.08, weight * 0.04), terms)
        ranked = [
            MemoryMatch(memory, round(min(score, 1.0), 4), tuple(sorted(terms)))
            for memory, score, terms in combined.values()
        ]
        ranked.sort(key=lambda item: (item.score, item.memory.importance, item.memory.updated_at), reverse=True)
        return ranked[:limit]

    def retrieve_related_concepts(
        self, query: str, *, limit: int = 5, max_expansions: int = 8,
        association_weight: float = 0.45,
    ) -> list[MemoryMatch]:
        """Expand a query with corpus-local co-occurring concepts.

        This is lightweight distributional association, not synonym detection
        or a pretrained semantic embedding. Expansion terms are exposed in
        matched_terms with a related: prefix.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty")
        if limit < 1 or max_expansions < 1:
            raise ValueError("limit and max_expansions must be positive")
        if not math.isfinite(association_weight) or not 0.0 <= association_weight <= 1.0:
            raise ValueError("association_weight must be finite and between zero and one")

        query_terms = _terms(query)
        if not query_terms:
            return []
        memories = self.list()
        documents = [
            _terms(item.content + " " + " ".join(item.tags))
            for item in memories
        ]
        document_frequency: dict[str, int] = {}
        for document in documents:
            for term in document:
                document_frequency[term] = document_frequency.get(term, 0) + 1

        related_scores: dict[str, float] = {}
        for document in documents:
            anchors = query_terms & document
            if not anchors:
                continue
            for term in document - query_terms:
                # Reward concepts co-occurring with several query terms, but
                # discount terms appearing in almost every stored memory.
                support = len(anchors) / len(query_terms)
                rarity = math.log(1.0 + len(documents) / document_frequency[term])
                related_scores[term] = related_scores.get(term, 0.0) + support * rarity

        expanded_terms = sorted(
            related_scores,
            key=lambda term: (related_scores[term], term),
            reverse=True,
        )[:max_expansions]
        if not expanded_terms:
            return self.retrieve(query, limit=limit)

        base = {
            item.memory.memory_id: item
            for item in self.retrieve(query, limit=max(limit * 3, limit))
        }
        expanded_query = " ".join(expanded_terms)
        related = self.retrieve(expanded_query, limit=max(limit * 3, limit))
        combined: dict[str, MemoryMatch] = dict(base)
        for match in related:
            existing = combined.get(match.memory.memory_id)
            related_terms = {
                f"related:{term}" for term in set(match.matched_terms) & set(expanded_terms)
            }
            if existing is None:
                combined[match.memory.memory_id] = MemoryMatch(
                    match.memory,
                    round(match.score * association_weight, 4),
                    tuple(sorted(related_terms)),
                )
            else:
                combined[match.memory.memory_id] = MemoryMatch(
                    existing.memory,
                    max(existing.score, match.score * association_weight),
                    tuple(sorted(set(existing.matched_terms) | related_terms)),
                )
        ranked = list(combined.values())
        ranked.sort(
            key=lambda item: (item.score, item.memory.importance, item.memory.updated_at),
            reverse=True,
        )
        return ranked[:limit]

    def retrieve_associated(
        self, queries: Iterable[str], *, limit: int = 8,
        association_weight: float = 0.65, max_depth: int = 2,
        max_expansions: int = 64,
    ) -> list[MemoryMatch]:
        """Retrieve matching memories and a bounded, decaying link neighborhood.

        Traversal is breadth-first and treats links as bidirectional, matching
        the semantics of :meth:`links`. Each memory is expanded at most once;
        inactive memories are never returned or traversed.
        """
        if limit < 1:
            raise ValueError("limit must be positive")
        if not 0.0 <= association_weight <= 1.0:
            raise ValueError("association_weight must be between zero and one")
        if max_depth < 0:
            raise ValueError("max_depth must be non-negative")
        if max_expansions < 1:
            raise ValueError("max_expansions must be positive")

        seeds = self.retrieve_many(queries, limit=limit)
        if not seeds or association_weight == 0 or max_depth == 0:
            return seeds[:limit]

        active = {item.memory_id: item for item in self.list()}
        combined = {item.memory.memory_id: item for item in seeds}
        # Queue entries are (memory id, path score, depth, relation).
        frontier = [
            (item.memory.memory_id, item.score, 0, "")
            for item in seeds if item.memory.memory_id in active
        ]
        visited = {memory_id for memory_id, _, _, _ in frontier}
        expansions = 0

        while frontier and expansions < max_expansions:
            memory_id, path_score, depth, _ = frontier.pop(0)
            if depth >= max_depth:
                continue
            expansions += 1
            neighbors = []
            for link in self.links(memory_id):
                related_id = (
                    link.target_id if link.source_id == memory_id else link.source_id
                )
                if related_id in active:
                    neighbors.append((related_id, link.relation))
            neighbors.sort(key=lambda item: (item[0], item[1]))

            for related_id, relation in neighbors:
                related = active[related_id]
                score = round(path_score * association_weight, 4)
                existing = combined.get(related_id)
                if existing is not None:
                    combined[related_id] = MemoryMatch(
                        existing.memory,
                        max(existing.score, score),
                        tuple(sorted(set(existing.matched_terms) | {
                            f"linked:{relation}", f"depth:{depth + 1}"
                        })),
                    )
                    continue
                if related_id in visited:
                    continue
                visited.add(related_id)
                if existing is None:
                    combined[related_id] = MemoryMatch(
                        related, score, (f"linked:{relation}", f"depth:{depth + 1}")
                    )
                else:
                    combined[related_id] = MemoryMatch(
                        existing.memory,
                        max(existing.score, score),
                        tuple(sorted(set(existing.matched_terms) | {
                            f"linked:{relation}", f"depth:{depth + 1}"
                        })),
                    )
                frontier.append((related_id, score, depth + 1, relation))
                if len(visited) >= max_expansions + len(seeds):
                    break

        ranked = list(combined.values())
        ranked.sort(
            key=lambda item: (item.score, item.memory.importance, item.memory.updated_at),
            reverse=True,
        )
        return ranked[:limit]

    def suggest_links(self, memory_id: str, *, minimum_overlap: int = 2, limit: int = 5) -> list[MemoryMatch]:
        source = self.get(memory_id)
        if source is None:
            raise KeyError(memory_id)
        if minimum_overlap < 1 or limit < 1:
            raise ValueError("minimum_overlap and limit must be positive")
        source_terms = _terms(source.content + " " + " ".join(source.tags))
        suggestions = []
        for candidate in self.list():
            if candidate.memory_id == memory_id:
                continue
            overlap = source_terms & _terms(candidate.content + " " + " ".join(candidate.tags))
            if len(overlap) >= minimum_overlap:
                suggestions.append(MemoryMatch(candidate, len(overlap) / max(len(source_terms), 1), tuple(sorted(overlap))))
        suggestions.sort(key=lambda item: (item.score, item.memory.importance), reverse=True)
        return suggestions[:limit]

    def link(self, source_id: str, target_id: str, *, relation: str = "related") -> MemoryLink:
        if source_id == target_id:
            raise ValueError("a memory cannot link to itself")
        if not relation.strip():
            raise ValueError("relation must be non-empty")
        now = _now()
        with self._connect() as db:
            if self._get(db, source_id) is None or self._get(db, target_id) is None:
                raise KeyError("both memories must exist")
            db.execute(
                "INSERT OR REPLACE INTO memory_links VALUES (?, ?, ?, ?)",
                (source_id, target_id, relation.strip(), now),
            )
        return MemoryLink(source_id, target_id, relation.strip(), now)

    def links(self, memory_id: str) -> list[MemoryLink]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM memory_links WHERE source_id=? OR target_id=? ORDER BY created_at",
                (memory_id, memory_id),
            ).fetchall()
        return [MemoryLink(r["source_id"], r["target_id"], r["relation"], r["created_at"]) for r in rows]
