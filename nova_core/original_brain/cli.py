"""Command-line entry point for explicit NOVA research training and evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import run_benchmark\nfrom .evaluation import evaluate_checkpoint
from .model import ModelConfig
from .pipeline import run_training_pipeline
from .training import TrainingConfig, train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NOVA Original Brain research tools")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train from an approved JSONL corpus")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--device", default="cpu")
    train.add_argument("--context-length", type=int, default=256)
    train.add_argument("--width", type=int, default=128)
    train.add_argument("--layers", type=int, default=4)
    train.add_argument("--heads", type=int, default=4)

    evaluate = commands.add_parser("evaluate", help="evaluate a checkpoint on held-out approved data")
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--batch-size", type=int, default=8)
    evaluate.add_argument("--device", default="cpu")

    pipeline = commands.add_parser(
        "pipeline", help="validate corpus, train, evaluate and register a candidate"
    )
    pipeline.add_argument("--data", type=Path, required=True)
    pipeline.add_argument("--checkpoint", type=Path, required=True)
    pipeline.add_argument("--registry", type=Path, required=True)
    pipeline.add_argument("--label", default="candidate")
    pipeline.add_argument("--epochs", type=int, default=1)
    pipeline.add_argument("--batch-size", type=int, default=8)
    pipeline.add_argument("--learning-rate", type=float, default=3e-4)
    pipeline.add_argument("--seed", type=int, default=17)
    pipeline.add_argument("--device", default="cpu")
    pipeline.add_argument("--context-length", type=int, default=256)
    pipeline.add_argument("--width", type=int, default=128)
    pipeline.add_argument("--layers", type=int, default=4)
    pipeline.add_argument("--heads", type=int, default=4)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.data.is_file():
        raise SystemExit(f"dataset file does not exist: {args.data}")
    if args.command == "evaluate":
        if not args.checkpoint.is_file():
            raise SystemExit(f"checkpoint file does not exist: {args.checkpoint}")
        metrics = evaluate_checkpoint(
            args.data, args.checkpoint,
            batch_size=args.batch_size, device=args.device,
        )
    elif args.command in {"train", "pipeline"}:
        config = ModelConfig(
            max_sequence_length=args.context_length,
            width=args.width,
            layers=args.layers,
            heads=args.heads,
        )
        training = TrainingConfig(
            epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate, seed=args.seed,
            device=args.device,
        )
        if args.command == "train":
            metrics = train_model(
                args.data, args.checkpoint,
                model_config=config, training_config=training,
            )
        else:
            metrics = run_training_pipeline(
                args.data, args.checkpoint, args.registry,
                model_config=config, training_config=training, label=args.label,
            )
    else:
        raise SystemExit("unsupported command")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
