"""Owner-gated isolated V2 candidate training runner.

Training is only possible when an operator supplies a dataset plus a manifest
explicitly marked owner_approved=true and bound to the exact dataset SHA-256.
No production files, credentials, services, or registries are accessed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import fields
from pathlib import Path

import torch

from .model_v2 import NovaV2Config
from .supervised_v2 import SupervisedTrainingConfig, train_v2_supervised
from .tokenizer import tokenizer_from_dict


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_approved_candidate_training(
    *, dataset: str | Path, manifest: str | Path, base_checkpoint: str | Path,
    candidate_checkpoint: str | Path, report_path: str | Path,
    device: str = "cpu", epochs: int = 1, batch_size: int = 4,
) -> dict:
    dataset_path, manifest_path = Path(dataset), Path(manifest)
    base_path, candidate_path = Path(base_checkpoint), Path(candidate_checkpoint)
    if not dataset_path.is_file() or not manifest_path.is_file() or not base_path.is_file():
        raise FileNotFoundError("dataset, approval manifest, and base checkpoint must exist")
    if candidate_path.resolve() == base_path.resolve():
        raise ValueError("candidate checkpoint must not overwrite the base checkpoint")
    approval = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(approval, dict) or approval.get("owner_approved") is not True:
        raise PermissionError("owner_approved=true is required in the training manifest")
    if approval.get("dataset_sha256") != sha256_file(dataset_path):
        raise PermissionError("dataset SHA-256 does not match the approved manifest")
    if approval.get("training_stage") not in {"conversation", "instruction"}:
        raise ValueError("manifest training_stage must be conversation or instruction")

    base = torch.load(base_path, map_location="cpu", weights_only=True)
    if not isinstance(base, dict) or base.get("architecture") != "nova_v2_rope_rmsnorm_swiglu":
        raise ValueError("base checkpoint must be a NOVA V2 checkpoint")
    config_data, tokenizer_data = base.get("config"), base.get("tokenizer")
    if not isinstance(config_data, dict) or not isinstance(tokenizer_data, dict):
        raise ValueError("base checkpoint must contain model config and tokenizer metadata")
    allowed = {field.name for field in fields(NovaV2Config)}
    if set(config_data) != allowed:
        raise ValueError("base checkpoint model config fields are invalid")
    model_config = NovaV2Config(**config_data)
    tokenizer = tokenizer_from_dict(tokenizer_data)
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError("base checkpoint tokenizer vocabulary mismatch")

    training = train_v2_supervised(
        dataset_path, candidate_path, model_config=model_config, tokenizer=tokenizer,
        stage=approval["training_stage"],
        training_config=SupervisedTrainingConfig(
            epochs=epochs, batch_size=batch_size, device=device,
        ),
        initial_checkpoint_path=base_path,
    )
    report = {
        "status": "candidate_trained",
        "base_checkpoint": str(base_path),
        "candidate_checkpoint": str(candidate_path),
        "dataset_sha256": sha256_file(dataset_path),
        "approval_manifest_sha256": sha256_file(manifest_path),
        "training": training,
        "promotion": "not_attempted",
        "production_changed": False,
        "owner_approval_for_training": True,
        "owner_approval_for_promotion": "separate approval required",
    }
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train one owner-approved isolated NOVA V2 candidate")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    result = run_approved_candidate_training(
        dataset=args.dataset, manifest=args.manifest, base_checkpoint=args.base_checkpoint,
        candidate_checkpoint=args.candidate_checkpoint, report_path=args.report,
        device=args.device, epochs=args.epochs, batch_size=args.batch_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
