"""Command-line entry point for explicit NOVA research training and evaluation."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .benchmark import run_benchmark
from .curriculum import analyze_curriculum
from .curriculum_pipeline import run_curriculum_pipeline
from .dataset import approved_text_records
from .discovery import OERSIDiscovery
from .evaluation import evaluate_checkpoint
from .model import ModelConfig
from .pipeline import run_training_pipeline
from .preflight import run_training_preflight
from .tokenizer import BPETokenizer
from .training import TrainingConfig, train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NOVA Original Brain research tools")
    commands = parser.add_subparsers(dest="command", required=True)

    preflight = commands.add_parser("preflight", help="audit approved data and hardware before neural training")
    preflight.add_argument("--data", type=Path, required=True)
    preflight.add_argument("--device", default="cpu")
    preflight.add_argument("--context-length", type=int, default=256)
    preflight.add_argument("--width", type=int, default=128)
    preflight.add_argument("--layers", type=int, default=4)
    preflight.add_argument("--heads", type=int, default=4)
    preflight.add_argument("--bpe-vocab-size", type=int, default=0)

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
    train.add_argument("--bpe-vocab-size", type=int, default=0, help="learn BPE from approved train records; 0 keeps byte tokenizer")

    curriculum = commands.add_parser("curriculum", help="inspect approved records by learning stage")
    curriculum.add_argument("--data", type=Path, required=True)

    discover = commands.add_parser(
        "discover", help="search OERSI for unapproved Hindi/English learning-resource metadata"
    )
    discover.add_argument("--query", required=True)
    discover.add_argument("--language", choices=("hi", "en"))
    discover.add_argument("--limit", type=int, default=10)

    curriculum_train = commands.add_parser(
        "curriculum-train", help="train sequentially through approved curriculum stages"
    )
    curriculum_train.add_argument("--data", type=Path, required=True)
    curriculum_train.add_argument("--checkpoint", type=Path, required=True)
    curriculum_train.add_argument("--registry", type=Path, required=True)
    curriculum_train.add_argument("--label", default="curriculum-candidate")
    curriculum_train.add_argument("--epochs", type=int, default=1)
    curriculum_train.add_argument("--batch-size", type=int, default=8)
    curriculum_train.add_argument("--learning-rate", type=float, default=3e-4)
    curriculum_train.add_argument("--seed", type=int, default=17)
    curriculum_train.add_argument("--device", default="cpu")
    curriculum_train.add_argument("--context-length", type=int, default=256)
    curriculum_train.add_argument("--width", type=int, default=128)
    curriculum_train.add_argument("--layers", type=int, default=4)
    curriculum_train.add_argument("--heads", type=int, default=4)
    curriculum_train.add_argument("--bpe-vocab-size", type=int, default=0)
    curriculum_train.add_argument("--replay-ratio", type=float, default=0.25)
    curriculum_train.add_argument("--replay-seed", type=int, default=17)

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
    pipeline.add_argument("--bpe-vocab-size", type=int, default=0, help="learn BPE from approved train records; 0 keeps byte tokenizer")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "discover":
        results = OERSIDiscovery().search(
            args.query, language=args.language, limit=args.limit
        )
        print(json.dumps([asdict(item) for item in results], indent=2, sort_keys=True))
        return 0
    if not args.data.is_file():
        raise SystemExit(f"dataset file does not exist: {args.data}")
    if args.command == "preflight":
        tokenizer = None
        vocab_size = 260
        if args.bpe_vocab_size:
            if args.bpe_vocab_size < 260:
                raise SystemExit("--bpe-vocab-size must be 0 or at least 260")
            tokenizer = BPETokenizer.train(
                approved_text_records(args.data, split="train"),
                vocab_size=args.bpe_vocab_size,
            )
            vocab_size = tokenizer.vocab_size
        config = ModelConfig(
            vocab_size=vocab_size,
            max_sequence_length=args.context_length,
            width=args.width,
            layers=args.layers,
            heads=args.heads,
        )
        metrics = run_training_preflight(
            args.data, model_config=config, tokenizer=tokenizer, device=args.device
        )
    elif args.command == "curriculum":
        metrics = analyze_curriculum(args.data)
    elif args.command == "evaluate":
        if not args.checkpoint.is_file():
            raise SystemExit(f"checkpoint file does not exist: {args.checkpoint}")
        metrics = evaluate_checkpoint(
            args.data, args.checkpoint,
            batch_size=args.batch_size, device=args.device,
        )
    elif args.command in {"train", "pipeline", "curriculum-train"}:
        tokenizer = None
        vocab_size = 260
        if args.bpe_vocab_size:
            if args.bpe_vocab_size < 260:
                raise SystemExit("--bpe-vocab-size must be 0 or at least 260")
            tokenizer = BPETokenizer.train(
                approved_text_records(args.data, split="train"),
                vocab_size=args.bpe_vocab_size,
            )
            vocab_size = tokenizer.vocab_size
        config = ModelConfig(
            vocab_size=vocab_size,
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
        if args.command == "curriculum-train":
            metrics = run_curriculum_pipeline(
                args.data, args.checkpoint, args.registry,
                model_config=config, training_config=training, tokenizer=tokenizer,
                label=args.label, replay_ratio=args.replay_ratio, replay_seed=args.replay_seed,
            )
        elif args.command == "train":
            metrics = train_model(
                args.data, args.checkpoint,
                model_config=config, training_config=training, tokenizer=tokenizer,
            )
        else:
            metrics = run_training_pipeline(
                args.data, args.checkpoint, args.registry,
                model_config=config, training_config=training, tokenizer=tokenizer, label=args.label,
            )
    else:
        raise SystemExit("unsupported command")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
