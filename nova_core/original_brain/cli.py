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
from .model_v2 import NovaV2Config
from .pretraining_v2 import PretrainingConfig, train_v2_pretraining
from .supervised_v2 import SupervisedTrainingConfig, train_v2_supervised
from .pipeline import run_training_pipeline
from .preflight import run_training_preflight
from .tokenizer import BPETokenizer, tokenizer_from_dict
from .training import TrainingConfig, train_model
from .performance import PerformanceEvaluator
from .study_cycle import build_study_cycle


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

    v2_pretrain = commands.add_parser(
        "v2-pretrain", help="pretrain the isolated NOVA V2 model from approved text"
    )
    v2_pretrain.add_argument("--data", type=Path, required=True)
    v2_pretrain.add_argument("--checkpoint", type=Path, required=True)
    v2_pretrain.add_argument("--epochs", type=int, default=1)
    v2_pretrain.add_argument("--batch-size", type=int, default=4)
    v2_pretrain.add_argument("--learning-rate", type=float, default=3e-4)
    v2_pretrain.add_argument("--seed", type=int, default=17)
    v2_pretrain.add_argument("--device", default="cpu")
    v2_pretrain.add_argument("--context-length", type=int, default=512)
    v2_pretrain.add_argument("--width", type=int, default=256)
    v2_pretrain.add_argument("--layers", type=int, default=6)
    v2_pretrain.add_argument("--heads", type=int, default=8)
    v2_pretrain.add_argument("--bpe-vocab-size", type=int, default=0)

    v2_supervised = commands.add_parser(
        "v2-supervised", help="fine-tune a NOVA V2 checkpoint on conversation or instruction turns"
    )
    v2_supervised.add_argument("--data", type=Path, required=True)
    v2_supervised.add_argument("--initial-checkpoint", type=Path, required=True)
    v2_supervised.add_argument("--checkpoint", type=Path, required=True)
    v2_supervised.add_argument("--stage", choices=("conversation", "instruction"), required=True)
    v2_supervised.add_argument("--epochs", type=int, default=1)
    v2_supervised.add_argument("--batch-size", type=int, default=4)
    v2_supervised.add_argument("--learning-rate", type=float, default=1e-4)
    v2_supervised.add_argument("--seed", type=int, default=23)
    v2_supervised.add_argument("--device", default="cpu")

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

    study_cycle = commands.add_parser(
        "study-cycle", help="diagnose verified feedback and create an autonomous Hindi-English study plan"
    )
    study_cycle.add_argument("--feedback-db", type=Path, required=True)
    study_cycle.add_argument("--output", type=Path, required=True)
    study_cycle.add_argument("--minimum-observations", type=int, default=2)
    study_cycle.add_argument("--rating-threshold", type=float, default=3.5)
    study_cycle.add_argument("--repeated-weakness-threshold", type=int, default=2)
    study_cycle.add_argument("--resources-per-language", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "study-cycle":
        if not args.feedback_db.is_file():
            raise SystemExit(f"feedback database does not exist: {args.feedback_db}")
        plan = build_study_cycle(
            PerformanceEvaluator(args.feedback_db),
            destination=args.output,
            minimum_observations=args.minimum_observations,
            rating_threshold=args.rating_threshold,
            repeated_weakness_threshold=args.repeated_weakness_threshold,
            resources_per_language=args.resources_per_language,
        )
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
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
    elif args.command == "v2-pretrain":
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
        if tokenizer is None:
            from .tokenizer import ByteTokenizer
            tokenizer = ByteTokenizer()
        config = NovaV2Config(
            vocab_size=vocab_size,
            max_sequence_length=args.context_length,
            width=args.width, layers=args.layers, heads=args.heads,
        )
        metrics = train_v2_pretraining(
            args.data, args.checkpoint, model_config=config, tokenizer=tokenizer,
            training_config=PretrainingConfig(
                epochs=args.epochs, batch_size=args.batch_size,
                learning_rate=args.learning_rate, seed=args.seed, device=args.device,
            ),
        )
    elif args.command == "v2-supervised":
        if not args.initial_checkpoint.is_file():
            raise SystemExit(f"initial checkpoint file does not exist: {args.initial_checkpoint}")
        import torch
        from .tokenizer import ByteTokenizer
        payload = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("architecture") != "nova_v2_rope_rmsnorm_swiglu":
            raise SystemExit("initial checkpoint is not a NOVA V2 checkpoint")
        config = NovaV2Config(**payload["config"])
        tokenizer = tokenizer_from_dict(payload.get("tokenizer"))
        metrics = train_v2_supervised(
            args.data, args.checkpoint, model_config=config, tokenizer=tokenizer,
            stage=args.stage, initial_checkpoint_path=args.initial_checkpoint,
            training_config=SupervisedTrainingConfig(
                epochs=args.epochs, batch_size=args.batch_size,
                learning_rate=args.learning_rate, seed=args.seed, device=args.device,
            ),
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
