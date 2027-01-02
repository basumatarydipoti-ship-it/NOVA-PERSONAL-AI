"""Generate the next practice exercise from owner-reviewed performance.

Exercises are deterministic, source-grounded prompts. They are not model-generated
facts, and an external teacher score never unlocks progression without owner approval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from .learning_loop import ContinuousLearningLoop


def _exercise(score: int, title: str, passage: str, previous_question: str) -> tuple[str, str]:
    excerpt = passage[:1800].strip()
    if score < 60:
        level = "remedial"
        question = (
            f"REMEDIAL PRACTICE — {title}\\n"
            f"Source passage: {excerpt}\\n"
            "In 3–5 simple sentences, explain the central idea. Define the most "
            "important term, then give one example that is directly supported by "
            "the passage. Do not add facts that the passage does not establish."
        )
    elif score < 80:
        level = "application"
        question = (
            f"APPLICATION PRACTICE — {title}\\n"
            f"Source passage: {excerpt}\\n"
            f"Earlier exercise: {previous_question[:600]}\\n"
            "Apply the passage's main principle to a new, clearly labelled "
            "hypothetical example. Show the reasoning step by step, identify "
            "which parts are supported by the source, and state one uncertainty."
        )
    else:
        level = "transfer"
        question = (
            f"TRANSFER / CHALLENGE PRACTICE — {title}\\n"
            f"Source passage: {excerpt}\\n"
            f"Earlier exercise: {previous_question[:600]}\\n"
            "Build a counterexample or boundary case that tests the principle. "
            "Explain whether the source supports your conclusion, identify an "
            "assumption, and state what additional evidence would be needed. "
            "Separate source facts from your own inference."
        )
    return level, question


def generate_adaptive_exercises(*, database: str | Path, limit: int = 20) -> dict:
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    loop = ContinuousLearningLoop(database)
    with loop._connect() as db:
        review_table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='generated_practice_review'"
        ).fetchone()
        if review_table is None:
            return {
                "mode": "owner_review_gated_adaptive_exercise_generation",
                "new_exercises": 0, "already_present": 0, "exercises": [],
                "reason": "no practice review table exists yet",
                "requires_owner_review": True, "neural_training_started": False,
                "model_promoted": False, "production_changed": False,
            }
        # A score only counts when its review row is explicitly owner-approved.
        rows = db.execute("""
            SELECT t.task_id, t.material_id, t.question, m.title, m.text,
                   MAX(r.reviewer_score) AS score
            FROM study_tasks t
            JOIN study_material m USING(material_id)
            JOIN generated_practice_review r ON r.task_id=t.task_id
            WHERE r.status='approved'
              AND r.reviewer_score IS NOT NULL
            GROUP BY t.task_id, t.material_id, t.question, m.title, m.text
            ORDER BY t.task_id
            LIMIT ?
        """, (limit,)).fetchall()
        created = []
        existing = 0
        for row in rows:
            score = int(row["score"])
            if not 0 <= score <= 100:
                continue
            level, question = _exercise(
                score, row["title"], row["text"], row["question"]
            )
            objective = f"adaptive:{row['task_id']}:{level}"
            digest = hashlib.sha256(objective.encode("utf-8")).hexdigest()[:20]
            task_id = f"adaptive:{digest}"
            cursor = db.execute(
                "INSERT OR IGNORE INTO study_tasks "
                "(task_id,material_id,objective,question,expected_terms,created_at) "
                "VALUES(?,?,?,?,?,datetime('now'))",
                (task_id, row["material_id"], objective, question,
                 json.dumps([], ensure_ascii=False)),
            )
            if cursor.rowcount:
                created.append({
                    "task_id": task_id, "parent_task_id": row["task_id"],
                    "level": level, "owner_score": score,
                })
            else:
                existing += 1
    return {
        "mode": "owner_review_gated_adaptive_exercise_generation",
        "new_exercises": len(created),
        "already_present": existing,
        "exercises": created,
        "requires_owner_review": True,
        "neural_training_started": False,
        "model_promoted": False,
        "production_changed": False,
        "limitations": [
            "Prompts are deterministic templates grounded in approved source material.",
            "The generator does not create an answer key or prove semantic mastery.",
            "Only explicitly owner-approved scores can unlock the next difficulty.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate follow-up exercises from owner-approved practice reviews"
    )
    parser.add_argument("--database", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    result = generate_adaptive_exercises(database=args.database, limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\\n",
                           encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["generate_adaptive_exercises"]
