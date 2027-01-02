"""Run isolated V2 practice attempts and store them as untrusted review records."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from .inference_v2 import V2InferenceEngine
from .learning_loop import ContinuousLearningLoop

def run_practice_attempts(*, database: str | Path, checkpoint: str | Path,
                          output_path: str | Path, limit: int = 10,
                          device: str = "cpu",
                          engine_factory: Callable[..., object] = V2InferenceEngine) -> dict:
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
        record = {
            "task_id": task["task_id"], "objective": task["objective"],
            "question": task["question"], "student_answer": answer,
            "generated_tokens": tokens, "checkpoint": checkpoint_path.name,
            "checkpoint_sha256": checkpoint_hash, "source_url": task["source_url"],
            "created_at": created, "review_status": "pending_semantic_review",
            "approved_for_training": False,
        }
        with loop._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO generated_practice_attempts VALUES(?,?,?,?,?)",
                (task["task_id"], checkpoint_hash, answer, tokens, created),
            )
            db.execute(
                "INSERT OR IGNORE INTO generated_practice_review(task_id,checkpoint_sha256) VALUES(?,?)",
                (task["task_id"], checkpoint_hash),
            )
        records.append(record)
    result = {
        "mode": "isolated_v2_practice_attempts",
        "attempted": len(records), "skipped_existing": skipped, "records": records,
        "semantic_grading_performed": False, "keyword_score_written": False,
        "neural_training_started": False, "model_promoted": False,
        "production_changed": False,
        "warning": "A small or untrained V2 checkpoint may produce low-quality or nonsensical answers; generation is not evidence of learning.",
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result

__all__ = ["run_practice_attempts"]
