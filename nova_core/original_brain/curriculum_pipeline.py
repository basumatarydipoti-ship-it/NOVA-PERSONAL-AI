"""Sequential curriculum training with a fixed held-out evaluation set."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from .corpus import validate_corpus
from .curriculum import CURRICULUM_STAGES
from .evaluation import evaluate_checkpoint
from .model import ModelConfig
from .model_registry import ModelRegistry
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
) -> dict:
    """Train sequentially by stage, evaluate after each stage, then register only the final candidate."""
    validation = validate_corpus(corpus_path)
    if validation["errors"]:
        raise ValueError("corpus validation failed: " + "; ".join(validation["errors"]))

    rows: list[dict] = []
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
    unknown = [
        row for row in train_rows
        if row.get("stage") not in {name for name, _ in CURRICULUM_STAGES}
    ]
    if unknown:
        raise ValueError("all approved training records must have a valid curriculum stage")
    if not train_rows:
        raise ValueError("curriculum has no approved staged training records")

    cfg = training_config or TrainingConfig()
    stages: list[dict] = []
    previous_checkpoint: Path | None = None
    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="nova-curriculum-") as temporary:
        for stage_name, description in CURRICULUM_STAGES:
            stage_rows = [row for row in train_rows if row.get("stage") == stage_name]
            if not stage_rows:
                stages.append({"stage": stage_name, "description": description, "skipped": True})
                continue

            stage_file = Path(temporary) / f"{stage_name}.jsonl"
            with stage_file.open("w", encoding="utf-8") as stream:
                for row in stage_rows + eval_rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

            training = train_model(
                stage_file,
                destination,
                model_config=model_config,
                training_config=cfg,
                tokenizer=tokenizer,
                initial_checkpoint_path=previous_checkpoint,
            )
            evaluation = evaluate_checkpoint(
                stage_file,
                destination,
                batch_size=cfg.batch_size,
                device=cfg.device,
            )
            stages.append({
                "stage": stage_name,
                "description": description,
                "train_records": len(stage_rows),
                "training": training,
                "held_out_evaluation": evaluation,
                "skipped": False,
            })
            previous_checkpoint = destination

    if previous_checkpoint is None:
        raise ValueError("no curriculum stage contained approved training records")

    final_evaluation = stages[-1]["held_out_evaluation"]
    registry = ModelRegistry(registry_path)
    registered = registry.register(destination, evaluation=final_evaluation, label=label)
    return {
        "corpus": validation,
        "stages": stages,
        "registered_model": registered,
        "promoted": False,
        "note": "Each stage continues the preceding checkpoint. Held-out evaluation records are never used for gradient updates.",
    }


__all__ = ["run_curriculum_pipeline"]
