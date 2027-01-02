"""Repeatable, evidence-tracked study loop for NOVA's isolated original brain.

The loop converts explicitly approved study material into source-grounded practice,
grades objective short answers with a transparent lexical rubric, tracks mastery,
and selects the next weak objective. It does not claim semantic understanding,
does not approve source material, and never trains/promotes a neural checkpoint.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

_WORDS = re.compile(r"[\w']+", re.UNICODE)
_STOP = {"the", "and", "for", "with", "that", "this", "from", "have", "your", "you", "are", "was", "will", "what", "how", "into", "their", "there", "का", "की", "के", "और", "है", "हैं", "में", "से"}
_DEFAULT_OBJECTIVES = (
    ("math", "Mathematics", "Solve a worked problem and explain each step."),
    ("reasoning", "Reasoning", "Compare claims, identify assumptions and justify a conclusion."),
    ("science", "Science", "Explain a mechanism, its evidence and its limitations."),
    ("coding", "Computer science", "Explain an algorithm and trace a small example."),
    ("conversation", "Hindi-English conversation", "Answer clearly, preserve context and adapt tone."),
    ("solar", "Solar farm specialist", "Explain a solar project concept, its evidence and practical risks."),
)


def _terms(value: str) -> set[str]:
    return {w.casefold() for w in _WORDS.findall(value) if len(w) > 2 and w.casefold() not in _STOP}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ContinuousLearningLoop:
    """Local persistent practice engine over explicitly approved source records."""

    def __init__(self, database: str | Path) -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS study_material (
                    material_id TEXT PRIMARY KEY, title TEXT NOT NULL,
                    text TEXT NOT NULL, source_url TEXT NOT NULL,
                    license TEXT NOT NULL, language TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS study_tasks (
                    task_id TEXT PRIMARY KEY, material_id TEXT NOT NULL,
                    objective TEXT NOT NULL, question TEXT NOT NULL,
                    expected_terms TEXT NOT NULL, created_at TEXT NOT NULL,
                    UNIQUE(material_id, objective)
                );
                CREATE TABLE IF NOT EXISTS study_attempts (
                    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL, answer TEXT NOT NULL,
                    score REAL NOT NULL, matched_terms TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def ingest_approved_jsonl(self, path: str | Path) -> dict:
        """Import only rows explicitly marked approved_for_study with provenance."""
        imported = rejected = 0
        with Path(path).open(encoding="utf-8") as stream, self._connect() as db:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    rejected += 1
                    continue
                required = ("material_id", "title", "text", "source_url", "license", "language")
                if row.get("approved_for_study") is not True or any(not row.get(k) for k in required):
                    rejected += 1
                    continue
                if not str(row["source_url"]).startswith("https://") or row["language"] not in {"en", "hi", "mixed"}:
                    rejected += 1
                    continue
                if row["license"] not in {"Public Domain", "CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"}:
                    rejected += 1
                    continue
                cursor = db.execute(
                    "INSERT OR IGNORE INTO study_material VALUES(?,?,?,?,?,?)",
                    tuple(str(row[k]) for k in required),
                )
                imported += max(0, cursor.rowcount)
        return {"imported": int(imported), "rejected_or_unapproved": rejected}

    def build_practice(self, *, per_material: int = 2) -> dict:
        """Create repeatable source-grounded prompts; answer keys remain internal."""
        if not 1 <= per_material <= 10:
            raise ValueError("per_material must be between 1 and 10")
        created = 0
        with self._connect() as db:
            materials = db.execute("SELECT * FROM study_material ORDER BY material_id").fetchall()
            for material in materials:
                sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", material["text"]) if len(_terms(s)) >= 8]
                if not sentences:
                    continue
                for index, sentence in enumerate(sentences[:per_material]):
                    terms = sorted(_terms(sentence))
                    objective = f"source:{material['material_id']}:{index}"
                    question = (
                        f"Study source: {material['title']}\\n"
                        f"Passage: {sentence}\\n"
                        "Explain the key idea in your own words, then give one example "
                        "and identify one limitation."
                    )
                    task_id = f"{material['material_id']}:{index}"
                    cursor = db.execute(
                        "INSERT OR IGNORE INTO study_tasks VALUES(?,?,?,?,?,?)",
                        (task_id, material["material_id"], objective, question,
                         json.dumps(terms, ensure_ascii=False), _now()),
                    )
                    created += cursor.rowcount
        return {"materials": len(materials), "new_tasks": created, "total_tasks": self.stats()["tasks"]}

    def submit_answer(self, task_id: str, answer: str) -> dict:
        """Score concept-term coverage transparently; this is not semantic grading."""
        if not isinstance(answer, str) or len(answer.strip()) < 3:
            raise ValueError("answer must contain at least three characters")
        with self._connect() as db:
            task = db.execute("SELECT * FROM study_tasks WHERE task_id=?", (task_id,)).fetchone()
            if task is None:
                raise KeyError(task_id)
            expected = set(json.loads(task["expected_terms"]))
            matched = expected & _terms(answer)
            score = round(len(matched) / max(1, min(len(expected), 12)), 3)
            db.execute(
                "INSERT INTO study_attempts(task_id,answer,score,matched_terms,created_at) VALUES(?,?,?,?,?)",
                (task_id, answer.strip(), score, json.dumps(sorted(matched), ensure_ascii=False), _now()),
            )
        return {
            "task_id": task_id, "score": score, "matched_terms": sorted(matched),
            "missing_terms": sorted(expected - matched),
            "grading": "transparent_keyword_coverage_only",
            "next_step": "review the source and retry" if score < 0.6 else "attempt a new unseen task",
        }

    def next_tasks(self, *, limit: int = 10) -> list[dict]:
        """Prioritise never-attempted tasks, then tasks with lowest latest score."""
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        with self._connect() as db:
            rows = db.execute("""
                SELECT t.task_id,t.objective,t.question,m.title,m.source_url,
                       (SELECT a.score FROM study_attempts a WHERE a.task_id=t.task_id
                        ORDER BY a.attempt_id DESC LIMIT 1) AS latest_score
                FROM study_tasks t JOIN study_material m USING(material_id)
                ORDER BY CASE WHEN latest_score IS NULL THEN 0 ELSE 1 END,
                         latest_score ASC, t.task_id
                LIMIT ?
            """, (limit,)).fetchall()
        return [dict(row) for row in rows]

    def report(self) -> dict:
        with self._connect() as db:
            rows = db.execute("""
                SELECT t.task_id,t.objective,COUNT(a.attempt_id) attempts,
                       MAX(a.score) best_score,
                       (SELECT a2.score FROM study_attempts a2 WHERE a2.task_id=t.task_id
                        ORDER BY a2.attempt_id DESC LIMIT 1) latest_score
                FROM study_tasks t LEFT JOIN study_attempts a ON a.task_id=t.task_id
                GROUP BY t.task_id,t.objective ORDER BY t.task_id
            """).fetchall()
        return {
            "tasks": [dict(row) for row in rows],
            "mastered": sum(1 for row in rows if row["best_score"] is not None and row["best_score"] >= 0.8),
            "needs_review": sum(1 for row in rows if row["latest_score"] is not None and row["latest_score"] < 0.6),
            "note": "Keyword coverage is a lightweight practice signal, not proof of understanding or model capability.",
        }

    def stats(self) -> dict:
        with self._connect() as db:
            return {
                "materials": db.execute("SELECT COUNT(*) FROM study_material").fetchone()[0],
                "tasks": db.execute("SELECT COUNT(*) FROM study_tasks").fetchone()[0],
                "attempts": db.execute("SELECT COUNT(*) FROM study_attempts").fetchone()[0],
            }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NOVA's approved-material study loop")
    parser.add_argument("--database", required=True)
    parser.add_argument("--approved-materials", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    loop = ContinuousLearningLoop(args.database)
    imported = loop.ingest_approved_jsonl(args.approved_materials) if args.approved_materials and args.approved_materials.exists() else {"imported": 0, "rejected_or_unapproved": 0}
    practice = loop.build_practice()
    report = {
        "mode": "continuous_study_practice",
        "import": imported,
        "practice": practice,
        "next_tasks": loop.next_tasks(),
        "progress": loop.report(),
        "neural_training_started": False,
        "model_promoted": False,
        "production_changed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
