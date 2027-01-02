"""Evidence-led curriculum planning from owner-reviewed practice scores.

Plans objectives and study priorities only. It does not generate source content,
grade answers, fetch materials, train weights, or change model checkpoints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .learning_loop import ContinuousLearningLoop


def build_adaptive_plan(*, database: str | Path, limit: int = 20) -> dict:
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    loop = ContinuousLearningLoop(database)
    with loop._connect() as db:
        rows = db.execute("""
            SELECT t.task_id, t.objective, t.question, m.title, m.source_url,
                   r.review_status, r.reviewer_score,
                   (SELECT COUNT(*) FROM generated_practice_attempts a
                    WHERE a.task_id=t.task_id) AS attempts
            FROM study_tasks t
            JOIN study_material m USING(material_id)
            LEFT JOIN (\n                SELECT task_id, 'approved' AS review_status, MAX(reviewer_score) AS reviewer_score\n                FROM generated_practice_review WHERE status='approved'\n                GROUP BY task_id\n            ) r ON r.task_id=t.task_id
            ORDER BY
              CASE WHEN r.review_status='approved' AND r.reviewer_score IS NOT NULL
                   THEN r.reviewer_score ELSE -1 END ASC,
              attempts ASC, t.task_id ASC
            LIMIT ?
        """, (limit,)).fetchall()

    objectives = []
    for row in rows:
        score = row["reviewer_score"] if row["review_status"] == "approved" else None
        if score is None:
            priority = "unreviewed"
            action = "Obtain owner review before treating this attempt as evidence; then decide whether another practice question is needed."
        elif score < 60:
            priority = "high"
            action = "Revisit the approved source, identify the missing concepts, and prepare a simpler follow-up exercise."
        elif score < 80:
            priority = "medium"
            action = "Reinforce the concept with a different example and a short explanation exercise."
        else:
            priority = "advance"
            action = "Consider a harder transfer question using a different approved source."
        objectives.append({
            "task_id": row["task_id"],
            "topic": row["title"],
            "objective": row["objective"],
            "source_url": row["source_url"],
            "owner_review_score": score,
            "review_status": row["review_status"] or "not_reviewed",
            "attempt_count": row["attempts"],
            "priority": priority,
            "recommended_next_step": action,
        })
    counts = {
        "high": sum(x["priority"] == "high" for x in objectives),
        "medium": sum(x["priority"] == "medium" for x in objectives),
        "advance": sum(x["priority"] == "advance" for x in objectives),
        "unreviewed": sum(x["priority"] == "unreviewed" for x in objectives),
    }
    return {
        "mode": "owner_evidence_led_curriculum_plan",
        "objectives": objectives,
        "priority_counts": counts,
        "training_started": False,
        "content_fetched": False,
        "production_changed": False,
        "limitations": [
            "Only owner-approved scores influence mastery priority.",
            "Missing scores are marked unreviewed, not treated as failure.",
            "The plan recommends next steps; it does not create or solve exercises.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NOVA's owner-evidence-led study plan")
    parser.add_argument("--database", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    result = build_adaptive_plan(database=args.database, limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
