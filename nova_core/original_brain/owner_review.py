"""Explicit owner review workflow for generated V2 practice attempts."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .learning_loop import ContinuousLearningLoop


def list_pending(*, database: str | Path, limit: int = 50) -> list[dict]:
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500")
    loop = ContinuousLearningLoop(database)
    with loop._connect() as db:
        rows = db.execute("""
            SELECT r.task_id, r.checkpoint_sha256, r.status, r.reviewer_score,
                   r.reviewer_notes, a.answer, t.question, m.title,
                   m.source_url, m.license
            FROM generated_practice_review r
            JOIN generated_practice_attempts a
              ON a.task_id=r.task_id AND a.checkpoint_sha256=r.checkpoint_sha256
            JOIN study_tasks t ON t.task_id=r.task_id
            JOIN study_material m ON m.material_id=t.material_id
            WHERE r.status IN ('pending_owner_review','pending_semantic_review')
            ORDER BY r.task_id LIMIT ?
        """, (limit,)).fetchall()
    return [dict(row) for row in rows]


def approve_attempt(*, database: str | Path, task_id: str,
                    checkpoint_sha256: str, corrected_answer: str,
                    split: str, output_path: str | Path,
                    owner_score: int | None = None,
                    owner_approved: bool = False) -> dict:
    if owner_approved is not True:
        raise PermissionError("explicit owner approval is required")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id is required")
    if not isinstance(corrected_answer, str) or len(corrected_answer.strip()) < 3:
        raise ValueError("a substantive corrected answer is required")
    if split not in {"train", "validation", "eval"}:
        raise ValueError("split must be train, validation or eval")
    if owner_score is not None and (
        isinstance(owner_score, bool) or not isinstance(owner_score, int)
        or not 0 <= owner_score <= 100
    ):
        raise ValueError("owner_score must be an integer from 0 to 100")
    if len(checkpoint_sha256) != 64 or any(
        c not in "0123456789abcdef" for c in checkpoint_sha256.lower()
    ):
        raise ValueError("checkpoint_sha256 must be a 64-character SHA-256 hex digest")

    loop = ContinuousLearningLoop(database)
    with loop._connect() as db:
        row = db.execute("""
            SELECT r.status, a.answer, t.question, m.title, m.source_url, m.license
            FROM generated_practice_review r
            JOIN generated_practice_attempts a
              ON a.task_id=r.task_id AND a.checkpoint_sha256=r.checkpoint_sha256
            JOIN study_tasks t ON t.task_id=r.task_id
            JOIN study_material m ON m.material_id=t.material_id
            WHERE r.task_id=? AND r.checkpoint_sha256=?
        """, (task_id, checkpoint_sha256)).fetchone()
        if row is None:
            raise KeyError("matching generated practice attempt not found")
        if row["status"] not in {"pending_owner_review", "pending_semantic_review"}:
            raise ValueError("attempt is not pending owner review")
        if row["license"] not in {"Public Domain", "CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"}:
            raise ValueError("source licence is not allowlisted")

        record = {
            "attempt_id": task_id + ":" + checkpoint_sha256,
            "task_id": task_id,
            "prompt": row["question"],
            "student_answer": row["answer"],
            "corrected_answer": corrected_answer.strip(),
            "source_url": row["source_url"],
            "license": row["license"],
            "checkpoint_sha256": checkpoint_sha256,
            "split": split,
            "owner_score": owner_score,
            "review_status": "approved",
            "owner_approved": True,
            "owner_reviewed_at": datetime.now(timezone.utc).isoformat(),
            "approved_for_training": False,
            "note": "Review-approved export candidate only; dataset builder requires a separate explicit export confirmation.",
        }
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        db.execute("""
            UPDATE generated_practice_review
            SET status='approved', reviewer_score=?, reviewer_notes=?,
                evaluation_json=COALESCE(evaluation_json, '{}')
            WHERE task_id=? AND checkpoint_sha256=?
        """, (owner_score, "Owner approved corrected answer; split=" + split,
              task_id, checkpoint_sha256))
    return {"status": "approved_for_review_export_only", "record": record,
            "neural_training_started": False, "production_changed": False}


def main() -> int:
    parser = argparse.ArgumentParser(description="List or approve NOVA generated practice attempts")
    parser.add_argument("--database", required=True)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--task-id")
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--corrected-answer")
    parser.add_argument("--split", choices=("train", "validation", "eval"))
    parser.add_argument("--score", type=int, help="optional owner-assigned answer score from 0 to 100")
    parser.add_argument("--output", type=Path, default=Path("data/review/owner-reviewed.jsonl"))
    parser.add_argument("--owner-approved", action="store_true")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(list_pending(database=args.database, limit=args.limit),
                         ensure_ascii=False, indent=2))
        return 0
    required = (args.task_id, args.checkpoint_sha256, args.corrected_answer, args.split)
    if any(value is None for value in required):
        parser.error("approval requires --task-id, --checkpoint-sha256, --corrected-answer and --split")
    result = approve_attempt(
        database=args.database, task_id=args.task_id,
        checkpoint_sha256=args.checkpoint_sha256,
        corrected_answer=args.corrected_answer, split=args.split,
        output_path=args.output, owner_score=args.score,
        owner_approved=args.owner_approved,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
