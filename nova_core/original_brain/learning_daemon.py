"""Restart-safe 24/7 orchestration daemon for NOVA's isolated study engine.

This daemon imports explicitly approved JSONL files and prepares source-grounded
practice tasks. It does NOT generate answers, claim semantic understanding, train
weights, promote checkpoints, fetch arbitrary URLs, or touch production.
"""
from __future__ import annotations

import argparse
import json
import logging
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

from .learning_loop import ContinuousLearningLoop

_STOP = False
LOG = logging.getLogger("nova.learning_daemon")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stop(_signum: int, _frame: object) -> None:
    global _STOP
    _STOP = True


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(database: Path, approved_dir: Path, state_file: Path, interval: int, once: bool) -> int:
    if interval < 30:
        raise ValueError("poll interval must be at least 30 seconds")
    database.parent.mkdir(parents=True, exist_ok=True)
    approved_dir.mkdir(parents=True, exist_ok=True)
    state_file.parent.mkdir(parents=True, exist_ok=True)

    loop = ContinuousLearningLoop(database)
    cycles = 0
    while not _STOP:
        started = _utc()
        imports = []
        for source in sorted(approved_dir.glob("*.jsonl")):
            try:
                result = loop.ingest_approved_jsonl(source)
                imports.append({"file": source.name, **result})
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                LOG.exception("Could not process approved material file %s", source.name)
                imports.append({"file": source.name, "error": str(exc)})

        practice = loop.build_practice()
        state = {
            "service": "nova-original-brain-study-preparation",
            "status": "stopping" if _STOP else "running",
            "cycle": cycles + 1,
            "last_cycle_started_at": started,
            "last_heartbeat_at": _utc(),
            "imports": imports,
            "practice": practice,
            "progress": loop.report(),
            "capabilities": {
                "approved_material_ingestion": True,
                "practice_prompt_preparation": True,
                "automatic_answer_generation": False,
                "semantic_grading": False,
                "neural_training": False,
                "model_promotion": False,
                "production_access": False,
            },
        }
        _atomic_json(state_file, state)
        LOG.info("cycle=%s materials=%s tasks=%s attempts=%s",
                 cycles + 1, practice["materials"], practice["total_tasks"],
                 loop.stats()["attempts"])
        cycles += 1
        if once:
            break
        # Sleep in short increments so SIGTERM/SIGINT stops promptly.
        for _ in range(interval):
            if _STOP:
                break
            time.sleep(1)

    final = {
        "service": "nova-original-brain-study-preparation",
        "status": "stopped",
        "stopped_at": _utc(),
        "cycles_completed": cycles,
        "progress": loop.report(),
        "neural_training_started": False,
        "model_promoted": False,
        "production_changed": False,
    }
    _atomic_json(state_file, final)
    LOG.info("Stopped after %s cycles", cycles)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NOVA's restart-safe study preparation daemon")
    parser.add_argument("--database", type=Path, default=Path("data/study.sqlite3"))
    parser.add_argument("--approved-dir", type=Path, default=Path("data/approved"))
    parser.add_argument("--state-file", type=Path, default=Path("data/daemon-state.json"))
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--once", action="store_true", help="run one cycle and exit (for smoke tests)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    return run(args.database, args.approved_dir, args.state_file, args.interval, args.once)


if __name__ == "__main__":
    raise SystemExit(main())
