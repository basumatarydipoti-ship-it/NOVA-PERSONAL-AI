"""Run a reproducible first NOVA V2 pretraining experiment on approved seed data.

This is an isolated research run. It never touches production or promotes a model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .corpus import validate_corpus
from .pretraining_v2 import PretrainingConfig, train_v2_pretraining
from .tokenizer import BPETokenizer
from .model_v2 import NovaV2Config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    dataset = Path(args.dataset)
    validation = validate_corpus(dataset)
    if validation["errors"]:
        raise ValueError("seed corpus validation failed: " + "; ".join(validation["errors"][:10]))
    train_texts = []
    train_records = 0
    with dataset.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("approved_for_training") is True and row.get("split") == "train":
                text = row.get("text")
                if isinstance(text, str) and text.strip():
                    train_texts.append(text)
                    train_records += 1
    if train_records < 100:
        raise ValueError(f"refusing tiny seed run: expected at least 100 approved train records, got {train_records}")

    tokenizer = BPETokenizer.train(train_texts, vocab_size=512, min_frequency=2)
    config = NovaV2Config(
        vocab_size=tokenizer.vocab_size,
        max_sequence_length=256,
        width=128,
        layers=4,
        heads=4,
        dropout=0.05,
    )
    metrics = train_v2_pretraining(
        dataset,
        args.output,
        model_config=config,
        tokenizer=tokenizer,
        training_config=PretrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=3e-4,
            weight_decay=0.1,
            max_grad_norm=1.0,
            seed=args.seed,
            device=args.device,
        ),
    )
    report = {
        "status": "completed",
        "experiment": "nova-v2-from-scratch-approved-seed",
        "dataset": str(dataset),
        "approved_train_records": train_records,
        "approved_eval_records": validation["eval_records"],
        "tokenizer": {"type": "byte_bpe", "vocab_size": tokenizer.vocab_size, "trained_on": "train split only"},
        "model": {
            "architecture": "nova_v2_rope_rmsnorm_swiglu",
            "width": config.width,
            "layers": config.layers,
            "heads": config.heads,
            "max_sequence_length": config.max_sequence_length,
            "parameters": sum(p.numel() for p in __import__("nova_core.original_brain.model_v2", fromlist=["NovaLanguageModelV2"]).NovaLanguageModelV2(config).parameters()),
        },
        "training": metrics,
        "trained_from_scratch": True,
        "production_changed": False,
        "promotion_attempted": False,
        "limitations": [
            "This is a small research model trained on a small conversation seed, not a Gemini replacement.",
            "Pretraining loss/perplexity do not prove conversational quality or factual correctness.",
            "A separate supervised instruction stage and independent held-out capability benchmarks are still required.",
        ],
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
