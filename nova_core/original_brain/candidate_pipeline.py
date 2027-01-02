"""Train, evaluate and compare one owner-approved isolated NOVA V2 candidate.

This orchestrator never promotes a model. It evaluates baseline and candidate
against the exact same held-out split and records the comparison.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .approved_training_runner import run_approved_candidate_training
from .candidate_validation import validate_candidate_across_benchmarks
from .experiment_tracker import ExperimentTracker
from .model_v2 import NovaLanguageModelV2, NovaV2Config
from .supervised_v2 import SupervisedTurnDataset
from .tokenizer import tokenizer_from_dict


def evaluate_v2_checkpoint(
    *, dataset: str | Path, checkpoint: str | Path, stage: str,
    batch_size: int = 4, device: str = "cpu",
) -> dict:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("architecture") != "nova_v2_rope_rmsnorm_swiglu":
        raise ValueError("checkpoint is not a NOVA V2 checkpoint")
    config_data, tokenizer_data = payload.get("config"), payload.get("tokenizer")
    if not isinstance(config_data, dict) or not isinstance(tokenizer_data, dict):
        raise ValueError("checkpoint config or tokenizer is missing")
    config = NovaV2Config(**config_data)
    tokenizer = tokenizer_from_dict(tokenizer_data)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer vocabulary mismatch")
    model = NovaLanguageModelV2(config).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    evaluation_data = SupervisedTurnDataset(
        dataset, tokenizer, sequence_length=config.max_sequence_length,
        split="eval", stage=stage,
    )
    loader = DataLoader(evaluation_data, batch_size=batch_size, shuffle=False)
    total_loss, total_tokens = 0.0, 0
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, loss = model(inputs, targets)
            count = int((targets != -100).sum().item())
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("candidate evaluation returned invalid loss")
            total_loss += float(loss) * count
            total_tokens += count
    if total_tokens < 1:
        raise ValueError("held-out split contains no supervised response tokens")
    mean_loss = total_loss / total_tokens
    return {
        "examples": evaluation_data.turn_count,
        "tokens": total_tokens,
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 80.0)),
    }


def train_evaluate_compare(
    *, dataset: str | Path, manifest: str | Path, base_checkpoint: str | Path,
    candidate_checkpoint: str | Path, training_report: str | Path,
    comparison_report: str | Path, tracker_db: str | Path,
    device: str = "cpu", epochs: int = 1, batch_size: int = 4,
) -> dict:
    approval = json.loads(Path(manifest).read_text(encoding="utf-8"))
    stage = approval.get("training_stage") if isinstance(approval, dict) else None
    if stage not in {"conversation", "instruction"}:
        raise ValueError("approved manifest must select conversation or instruction")
    training = run_approved_candidate_training(
        dataset=dataset, manifest=manifest, base_checkpoint=base_checkpoint,
        candidate_checkpoint=candidate_checkpoint, report_path=training_report,
        device=device, epochs=epochs, batch_size=batch_size,
    )
    baseline_metrics = evaluate_v2_checkpoint(
        dataset=dataset, checkpoint=base_checkpoint, stage=stage,
        batch_size=batch_size, device=device,
    )
    candidate_metrics = evaluate_v2_checkpoint(
        dataset=dataset, checkpoint=candidate_checkpoint, stage=stage,
        batch_size=batch_size, device=device,
    )
    tracker = ExperimentTracker(tracker_db)
    baseline = tracker.record_evaluation(
        label="baseline:" + Path(base_checkpoint).name,
        checkpoint_path=base_checkpoint, dataset_path=dataset, metrics=baseline_metrics,
    )
    candidate = tracker.record_evaluation(
        label="candidate:" + Path(candidate_checkpoint).name,
        checkpoint_path=candidate_checkpoint, dataset_path=dataset, metrics=candidate_metrics,
    )
    benchmark = "conversation" if stage == "conversation" else "instructions"
    validation = validate_candidate_across_benchmarks(
        tracker, {benchmark: (baseline["evaluation_id"], candidate["evaluation_id"])},
        required_benchmarks=(benchmark,),
    )
    report = {
        "training": training,
        "baseline": baseline_metrics,
        "candidate": candidate_metrics,
        "validation": validation.to_dict(),
        "eligible_for_human_review": validation.eligible_for_human_review,
        "promotion": "not_attempted",
        "production_changed": False,
        "note": "Single-stage held-out comparison only; this is not the full five-benchmark release gate.",
    }
    destination = Path(comparison_report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and compare one approved NOVA V2 candidate")
    for flag in ("dataset", "manifest", "base-checkpoint", "candidate-checkpoint",
                 "training-report", "comparison-report", "tracker-db"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    result = train_evaluate_compare(
        dataset=args.dataset, manifest=args.manifest, base_checkpoint=args.base_checkpoint,
        candidate_checkpoint=args.candidate_checkpoint, training_report=args.training_report,
        comparison_report=args.comparison_report, tracker_db=args.tracker_db,
        device=args.device, epochs=args.epochs, batch_size=args.batch_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
