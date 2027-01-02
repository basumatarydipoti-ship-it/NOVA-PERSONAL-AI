"""Sequential curriculum training with per-stage retention gates."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from .corpus import validate_corpus
from .curriculum import CURRICULUM_STAGES
from .evaluation import evaluate_checkpoint
from .model import ModelConfig
from .model_registry import ModelRegistry
from .replay import build_rehearsal_batch
from .tokenizer import ByteTokenizer, BPETokenizer
from .training import TrainingConfig, train_model


def run_curriculum_pipeline(
    corpus_path: str | Path,
    checkpoint_path: str | Path,
    registry_path: str | Path,
    *,
    model_config: ModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    tokenizer: ByteTokenizer | BPETokenizer | None = None,
    label: str = "curriculum-candidate",
    max_regression: float = 0.05,
    replay_ratio: float = 0.25,
    replay_seed: int = 17,
) -> dict:
    """Train stage-by-stage; revert a stage if earlier-stage held-out loss regresses too far."""
    if max_regression < 0:
        raise ValueError("max_regression must be non-negative")
    validation = validate_corpus(corpus_path)
    if validation["errors"]:
        raise ValueError("corpus validation failed: " + "; ".join(validation["errors"]))

    with Path(corpus_path).open("r", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    train_rows = [
        row for row in rows
        if row.get("approved_for_training") is True and row.get("split") == "train"
    ]
    eval_rows = [
        row for row in rows
        if row.get("approved_for_training") is True and row.get("split") == "eval"
    ]
    valid_stages = {name for name, _ in CURRICULUM_STAGES}
    if any(row.get("stage") not in valid_stages for row in train_rows):
        raise ValueError("all approved training records must have a valid curriculum stage")
    if not train_rows:
        raise ValueError("curriculum has no approved staged training records")

    train_stages = {row["stage"] for row in train_rows}
    eval_stages = {row.get("stage") for row in eval_rows}
    missing_eval = sorted(train_stages - eval_stages)
    if missing_eval:
        raise ValueError("each trained stage needs its own approved held-out eval records: " + ", ".join(missing_eval))

    cfg = training_config or TrainingConfig()
    stages: list[dict] = []
    accepted_eval: dict[str, dict] = {}
    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="nova-curriculum-") as temporary:
        temporary_path = Path(temporary)
        for stage_name, description in CURRICULUM_STAGES:
            stage_rows = [row for row in train_rows if row.get("stage") == stage_name]
            if not stage_rows:
                stages.append({"stage": stage_name, "description": description, "skipped": True})
                continue

            rehearsal = build_rehearsal_batch(
                train_rows,
                current_stage=stage_name,
                stage_order=tuple(name for name, _ in CURRICULUM_STAGES),
                replay_ratio=replay_ratio,
                seed=replay_seed,
            )
            stage_file = temporary_path / f"{stage_name}-train.jsonl"
            with stage_file.open("w", encoding="utf-8") as stream:
                for row in rehearsal["records"] + eval_rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

            previous_checkpoint = temporary_path / "previous.pt"
            had_previous = destination.is_file()
            if had_previous:
                shutil.copy2(destination, previous_checkpoint)

            training = train_model(
                stage_file,
                destination,
                model_config=model_config,
                training_config=cfg,
                tokenizer=tokenizer,
                initial_checkpoint_path=previous_checkpoint if had_previous else None,
            )

            retention: dict[str, dict] = {}
            regression: list[dict] = []
            for checked_stage in list(accepted_eval) + [stage_name]:
                stage_eval = [row for row in eval_rows if row.get("stage") == checked_stage]
                eval_file = temporary_path / f"{stage_name}-eval-{checked_stage}.jsonl"
                with eval_file.open("w", encoding="utf-8") as stream:
                    for row in stage_eval:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                measured = evaluate_checkpoint(
                    eval_file, destination, batch_size=cfg.batch_size, device=cfg.device
                )
                retention[checked_stage] = measured
                if checked_stage in accepted_eval:
                    baseline = accepted_eval[checked_stage]["loss"]
                    if measured["loss"] > baseline * (1.0 + max_regression):
                        regression.append({
                            "stage": checked_stage,
                            "previous_loss": baseline,
                            "candidate_loss": measured["loss"],
                            "allowed_regression": max_regression,
                        })

            if regression:
                if had_previous:
                    shutil.copy2(previous_checkpoint, destination)
                else:
                    destination.unlink(missing_ok=True)
                stages.append({
                    "stage": stage_name,
                    "description": description,
                    "train_records": len(stage_rows),
                    "rehearsal": {
                        "current_records": rehearsal["current_records"],
                        "replay_records": rehearsal["replay_records"],
                        "replay_by_stage": rehearsal["replay_by_stage"],
                        "replay_ratio": rehearsal["replay_ratio"],
                        "future_records_excluded": rehearsal["future_records_excluded"],
                        "seed": rehearsal["seed"],
                    },
                    "training": training,
                    "retention_evaluation": retention,
                    "accepted": False,
                    "regressions": regression,
                    "skipped": False,
                })
                break

            accepted_eval = retention
            stages.append({
                "stage": stage_name,
                "description": description,
                "train_records": len(stage_rows),
                "rehearsal": {
                    "current_records": rehearsal["current_records"],
                    "replay_records": rehearsal["replay_records"],
                    "replay_by_stage": rehearsal["replay_by_stage"],
                    "replay_ratio": rehearsal["replay_ratio"],
                    "future_records_excluded": rehearsal["future_records_excluded"],
                    "seed": rehearsal["seed"],
                },
                "training": training,
                "retention_evaluation": retention,
                "accepted": True,
                "skipped": False,
            })

    if not accepted_eval or not destination.is_file():
        raise ValueError("no curriculum stage was accepted; no candidate was registered")

    final_evaluation = list(accepted_eval.values())[-1]
    registered = ModelRegistry(registry_path).register(
        destination, evaluation=final_evaluation, label=label
    )
    return {
        "corpus": validation,
        "stages": stages,
        "registered_model": registered,
        "promoted": False,
        "max_regression": max_regression,
        "replay_ratio": replay_ratio,
        "replay_seed": replay_seed,
        "note": "Each accepted stage continues the prior checkpoint and rehearses a deterministic, stage-balanced sample of earlier approved training records. Every learned stage is re-evaluated; a stage exceeding the regression threshold is reverted. Evaluation records are never used for gradient updates.",
    }


__all__ = ["run_curriculum_pipeline"]
