"""Run isolated V2 practice attempts and store them as untrusted review records."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from .inference_v2 import V2InferenceEngine
from .learning_loop import ContinuousLearningLoop
from .evidence_verifier import verify_answer_evidence
from .independent_reference_check import verify_against_independent_sources

def run_practice_attempts(*, database: str | Path, checkpoint: str | Path,
                          output_path: str | Path, limit: int = 10,
                          device: str = "cpu",
                          engine_factory: Callable[..., object] = V2InferenceEngine,
                          evaluator: Callable[..., dict] | None = None) -> dict:
    """Generate bounded answers for unseen/weak tasks; never grade or train them."""
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    loop = ContinuousLearningLoop(database)
    with loop._connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS generated_practice_attempts (
            task_id TEXT NOT NULL, checkpoint_sha256 TEXT NOT NULL,
            answer TEXT NOT NULL, generated_tokens INTEGER NOT NULL,
            created_at TEXT NOT NULL, PRIMARY KEY(task_id, checkpoint_sha256))""")
        db.execute("""CREATE TABLE IF NOT EXISTS generated_practice_review (
            task_id TEXT NOT NULL, checkpoint_sha256 TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending_semantic_review',
            reviewer_score INTEGER, reviewer_notes TEXT,
            PRIMARY KEY(task_id, checkpoint_sha256))""")
    with loop._connect() as db:
        columns = {row["name"] for row in db.execute("PRAGMA table_info(generated_practice_review)")}
        if "evaluation_json" not in columns:
            db.execute("ALTER TABLE generated_practice_review ADD COLUMN evaluation_json TEXT")
        if "evidence_verification_json" not in columns:
            db.execute("ALTER TABLE generated_practice_review ADD COLUMN evidence_verification_json TEXT")
    tasks = loop.next_tasks(limit=limit)
    records = []
    skipped = 0
    engine = engine_factory(checkpoint_path, device=device) if tasks else None
    for task in tasks:
        with loop._connect() as db:
            exists = db.execute(
                "SELECT 1 FROM generated_practice_attempts WHERE task_id=? AND checkpoint_sha256=?",
                (task["task_id"], checkpoint_hash),
            ).fetchone()
            source = db.execute(
                "SELECT m.text FROM study_tasks t JOIN study_material m USING(material_id) WHERE t.task_id=?",
                (task["task_id"],),
            ).fetchone()
            independent_sources = [dict(row) for row in db.execute("SELECT title,text,source_url FROM study_material ORDER BY material_id").fetchall()]
        if exists:
            skipped += 1
            continue
        prompt = (
            "You are NOVA original brain, attempting a study exercise. "
            "Answer carefully. If unsure, say what is uncertain.\n"
            f"Topic: {task['title']}\nQuestion: {task['question']}"
        )
        generated = engine.generate(prompt, max_new_tokens=192, temperature=0.35)
        answer = str(generated.get("text", "")).strip() or "[No answer generated]"
        tokens = int(generated.get("generated_tokens", 0))
        created = datetime.now(timezone.utc).isoformat()
        evidence_verification = verify_answer_evidence(source_text=source["text"] if source is not None else "", answer=answer)
        independent_reference_check = verify_against_independent_sources(answer=answer, sources=independent_sources)
        evaluation = None
        if evaluator is not None:
            if source is None:
                raise RuntimeError("approved source material for task is missing")
            evaluation = evaluator(
                title=task["title"], source_text=source["text"],
                question=task["question"], answer=answer,
            )
            if not isinstance(evaluation, dict) or evaluation.get("approved_for_training") is not False:
                raise ValueError("evaluator must return a review object that is not training-approved")
        record = {
            "task_id": task["task_id"], "objective": task["objective"],
            "question": task["question"], "student_answer": answer,
            "generated_tokens": tokens, "checkpoint": checkpoint_path.name,
            "checkpoint_sha256": checkpoint_hash, "source_url": task["source_url"],
            "created_at": created,
            "review_status": "pending_owner_review" if evaluation is not None else "pending_semantic_review",
            "semantic_evaluation": evaluation,
            "evidence_verification": evidence_verification,
            "independent_reference_check": independent_reference_check,
            "approved_for_training": False,
        }
        with loop._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO generated_practice_attempts VALUES(?,?,?,?,?)",
                (task["task_id"], checkpoint_hash, answer, tokens, created),
            )
            db.execute(
                "INSERT OR IGNORE INTO generated_practice_review(task_id,checkpoint_sha256,status,reviewer_score,reviewer_notes,evaluation_json,evidence_verification_json) VALUES(?,?,?,?,?,?,?)",
                (
                    task["task_id"], checkpoint_hash,
                    "pending_owner_review" if evaluation is not None else "pending_semantic_review",
                    evaluation.get("score") if evaluation is not None else None,
                    evaluation.get("feedback") if evaluation is not None else None,
                    json.dumps(evaluation, ensure_ascii=False) if evaluation is not None else None,
                    json.dumps(evidence_verification, ensure_ascii=False),
                ),
            )
        records.append(record)
    result = {
        "mode": "isolated_v2_practice_attempts",
        "attempted": len(records), "skipped_existing": skipped, "records": records,
        "evidence_verification_performed": True,
        "evidence_verification_is_semantic_proof": False,
        "independent_reference_check_performed": True,
        "independent_reference_check_is_semantic_proof": False,
        "semantic_grading_performed": evaluator is not None,
        "semantic_reviews_pending_owner": sum(1 for row in records if row["semantic_evaluation"] is not None),
        "keyword_score_written": False,
        "neural_training_started": False, "model_promoted": False,
        "production_changed": False,
        "warning": "A small or untrained V2 checkpoint may produce low-quality or nonsensical answers; generation is not evidence of learning.",
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result

__all__ = ["run_practice_attempts"]
