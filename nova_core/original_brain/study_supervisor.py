"""Supervise NOVA's isolated study preparation without crossing approval gates.

The supervisor repeatedly ingests owner-approved study material, creates
source-grounded practice tasks, and writes auditable cycle reports. An optional
Gemini teacher/student pass is available only with an explicit CLI flag and
separate isolated credentials. It never approves data, trains weights, promotes
checkpoints, or accesses production.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

from .learning_loop import ContinuousLearningLoop
from .practice_runner import run_practice_attempts
from .adaptive_exercises import generate_adaptive_exercises
from .practice_evaluator import evaluate_answer
from .teacher_student_cycle import GeminiTeacher, run_cycle

LOG = logging.getLogger("nova.study_supervisor")
_STOP = False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stop(_signum: int, _frame: object) -> None:
    global _STOP
    _STOP = True


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def run_supervisor(
    *, database: str | Path, approved_dir: str | Path, report_dir: str | Path,
    interval: int = 300, once: bool = False, checkpoint: str | Path | None = None,
    enable_gemini_teacher: bool = False, max_materials_per_cycle: int = 2,
) -> dict:
    if interval < 30:
        raise ValueError("interval must be at least 30 seconds")
    if not 1 <= max_materials_per_cycle <= 5:
        raise ValueError("max_materials_per_cycle must be between 1 and 5")
    if enable_gemini_teacher and not checkpoint:
        raise ValueError("a V2 student checkpoint is required when enabling the teacher")
    teacher = None
    if enable_gemini_teacher:
        key = os.environ.get("NOVA_ORIGINAL_BRAIN_GEMINI_API_KEY")
        model = os.environ.get("NOVA_ORIGINAL_BRAIN_GEMINI_MODEL")
        if not key or not model:
            raise ValueError("isolated Gemini credentials and model are required for explicit teacher opt-in")
        teacher = GeminiTeacher(key, model)

    approved = Path(approved_dir)
    reports = Path(report_dir)
    approved.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    loop = ContinuousLearningLoop(database)
    with loop._connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS supervisor_teacher_runs (
                file_name TEXT PRIMARY KEY,
                source_sha256 TEXT NOT NULL,
                checkpoint_sha256 TEXT NOT NULL,
                completed_at TEXT NOT NULL
            )
        """)
    cycle = 0
    last_state: dict = {}

    while not _STOP:
        started = _now()
        imports = []
        for source in sorted(approved.glob("*.jsonl")):
            try:
                imports.append({"file": source.name, **loop.ingest_approved_jsonl(source)})
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                LOG.exception("Material intake failed for %s", source.name)
                imports.append({"file": source.name, "error": str(exc)})

        practice = loop.build_practice()
        tasks = loop.next_tasks(limit=10)
        student_result = {"status": "skipped", "reason": "no V2 checkpoint configured"}
        if checkpoint is not None:
            try:
                student_result = run_practice_attempts(
                    database=database, checkpoint=checkpoint,
                    output_path=reports / f"practice-attempts-{cycle + 1}.json",
                    limit=10,
                    evaluator=(
                        (lambda **kwargs: evaluate_answer(teacher=teacher, **kwargs))
                        if teacher is not None else None
                    ),
                )
                student_result = {
                    "status": "completed",
                    "attempted": student_result["attempted"],
                    "skipped_existing": student_result["skipped_existing"],
                    "semantic_grading_performed": student_result["semantic_grading_performed"],
                    "semantic_reviews_pending_owner": student_result["semantic_reviews_pending_owner"],
                    "review_required": True,
                }
            except (OSError, ValueError, RuntimeError) as exc:
                LOG.exception("Local V2 practice attempts failed")
                student_result = {"status": "error", "error": str(exc)}
        try:
            adaptive_result = generate_adaptive_exercises(database=database, limit=20)
        except (OSError, ValueError, RuntimeError) as exc:
            LOG.exception("Adaptive exercise generation failed")
            adaptive_result = {"new_exercises": 0, "status": "error", "error": str(exc)}

        tutor_result = {"status": "skipped", "reason": "Gemini teacher is opt-in"}
        if teacher is not None:
            tutor_records = []
            checkpoint_path = Path(checkpoint)
            if not checkpoint_path.is_file():
                raise FileNotFoundError(checkpoint_path)
            checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
            for source in sorted(approved.glob("*.jsonl")):
                if _STOP:
                    break
                try:
                    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
                    with loop._connect() as db:
                        previous = db.execute(
                            "SELECT source_sha256,checkpoint_sha256 FROM supervisor_teacher_runs WHERE file_name=?",
                            (source.name,),
                        ).fetchone()
                    if previous and previous["source_sha256"] == source_hash and previous["checkpoint_sha256"] == checkpoint_hash:
                        tutor_records.append({"file": source.name, "status": "skipped_unchanged"})
                        continue
                    result = run_cycle(
                        checkpoint=checkpoint, materials_path=source,
                        output_path=reports / f"teacher-cycle-{cycle + 1}-{source.stem}.json",
                        teacher=teacher, max_materials=max_materials_per_cycle,
                    )
                    with loop._connect() as db:
                        db.execute(
                            "INSERT INTO supervisor_teacher_runs(file_name,source_sha256,checkpoint_sha256,completed_at) "
                            "VALUES(?,?,?,?) ON CONFLICT(file_name) DO UPDATE SET "
                            "source_sha256=excluded.source_sha256,checkpoint_sha256=excluded.checkpoint_sha256,"
                            "completed_at=excluded.completed_at",
                            (source.name, source_hash, checkpoint_hash, _now()),
                        )
                    tutor_records.append({"file": source.name, "status": "completed", **result})
                except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
                    LOG.exception("Teacher/student cycle failed for %s", source.name)
                    tutor_records.append({"file": source.name, "error": str(exc)})
            tutor_result = {"status": "opted_in", "runs": tutor_records}

        cycle += 1
        last_state = {
            "service": "nova-original-brain-study-supervisor",
            "cycle": cycle,
            "started_at": started,
            "completed_at": _now(),
            "imports": imports,
            "practice": practice,
            "next_tasks": tasks,
            "student_practice": student_result,
            "adaptive_exercises": adaptive_result,
            "teacher_student": tutor_result,
            "progress": loop.report(),
            "gates": {
                "source_approval_required": True,
                "teacher_output_owner_review_required": True,
                "neural_training_started": False,
                "candidate_promotion": False,
                "production_access": False,
                "production_changed": False,
            },
            "limitations": [
                "V2 practice answers are generated only when a checkpoint is supplied; they remain pending semantic review or owner review after opt-in teacher grading.",
                "Generated practice answers are not automatically graded or admitted to training.",
                "Progressively harder follow-up prompts are created only from owner-approved practice scores; they remain practice tasks, not verified learning evidence.",
                "Teacher output remains pending owner review and is never admitted to training automatically.",
                "Candidate training requires a separate owner-approved dataset manifest and manual pipeline invocation.",
            ],
        }
        _atomic_json(reports / "supervisor-latest.json", last_state)
        LOG.info("cycle=%s materials=%s tasks=%s", cycle, practice["materials"], practice["total_tasks"])
        if once:
            break
        for _ in range(interval):
            if _STOP:
                break
            time.sleep(1)

    last_state = {**last_state, "service_status": "stopped", "stopped_at": _now()}
    _atomic_json(reports / "supervisor-latest.json", last_state)
    return last_state


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NOVA's isolated study supervisor")
    parser.add_argument("--database", type=Path, default=Path("data/study.sqlite3"))
    parser.add_argument("--approved-dir", type=Path, default=Path("data/approved"))
    parser.add_argument("--report-dir", type=Path, default=Path("data/reports"))
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--enable-gemini-teacher", action="store_true",
                        help="explicitly allow external Gemini tutor API requests")
    parser.add_argument("--max-materials-per-cycle", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    result = run_supervisor(
        database=args.database, approved_dir=args.approved_dir, report_dir=args.report_dir,
        interval=args.interval, once=args.once, checkpoint=args.checkpoint,
        enable_gemini_teacher=args.enable_gemini_teacher,
        max_materials_per_cycle=args.max_materials_per_cycle,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
