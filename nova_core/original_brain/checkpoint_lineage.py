"""V2.3 immutable lineage manifests for NOVA V2 model checkpoints.

Manifests bind a checkpoint to its exact dataset, tokenizer, training stage,
configuration, metrics and optional parent checkpoint. They are evidence files,
not a promotion or deployment mechanism.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch

MANIFEST_VERSION = 1
ARCHITECTURE = "nova_v2_rope_rmsnorm_swiglu"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _digest(value: str, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a 64-character SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{name} must be hexadecimal") from exc
    return value.lower()


def build_checkpoint_manifest(
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    *,
    stage: str,
    training_config: dict,
    metrics: dict,
    parent_checkpoint_path: str | Path | None = None,
) -> dict:
    """Create a deterministic sidecar manifest from verified checkpoint files."""
    checkpoint = Path(checkpoint_path)
    dataset = Path(dataset_path)
    if not checkpoint.is_file() or not dataset.is_file():
        raise FileNotFoundError("checkpoint and dataset files must both exist")
    if not isinstance(stage, str) or not stage.strip():
        raise ValueError("training stage is required")
    if not isinstance(training_config, dict) or not isinstance(metrics, dict):
        raise ValueError("training_config and metrics must be mappings")
    # Validate JSON serialisability and reject NaN/Infinity before persisting.
    json.dumps(training_config, sort_keys=True, allow_nan=False)
    json.dumps(metrics, sort_keys=True, allow_nan=False)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("architecture") != ARCHITECTURE:
        raise ValueError("checkpoint is not a supported NOVA V2 checkpoint")
    if not isinstance(payload.get("config"), dict) or not isinstance(payload.get("tokenizer"), dict):
        raise ValueError("checkpoint config and tokenizer metadata are required")
    tensors = [v for v in payload.get("state_dict", {}).values() if isinstance(v, torch.Tensor)] if isinstance(payload.get("state_dict"), dict) else []
    if not tensors or any(not torch.isfinite(t).all() for t in tensors):
        raise ValueError("checkpoint weights are missing or non-finite")
    parent_hash = None
    if parent_checkpoint_path is not None:
        parent = Path(parent_checkpoint_path)
        if not parent.is_file():
            raise FileNotFoundError(parent)
        parent_payload = torch.load(parent, map_location="cpu", weights_only=True)
        if not isinstance(parent_payload, dict) or parent_payload.get("architecture") != ARCHITECTURE:
            raise ValueError("parent is not a supported NOVA V2 checkpoint")
        parent_hash = sha256_file(parent)
    return {
        "manifest_version": MANIFEST_VERSION,
        "architecture": ARCHITECTURE,
        "stage": stage.strip(),
        "checkpoint": {"filename": checkpoint.name, "sha256": sha256_file(checkpoint)},
        "dataset": {"filename": dataset.name, "sha256": sha256_file(dataset)},
        "tokenizer_sha256": _canonical_hash(payload["tokenizer"]),
        "model_config": payload["config"],
        "training_config": training_config,
        "metrics": metrics,
        "parent_checkpoint_sha256": parent_hash,
    }


def write_checkpoint_manifest(path: str | Path, manifest: dict, *, overwrite: bool = False) -> dict:
    """Atomically write a validated manifest without replacing existing evidence by default."""
    validate_checkpoint_manifest(manifest)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite manifest: {destination}")
    fd, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if destination.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite manifest: {destination}")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {"path": str(destination), "manifest_sha256": sha256_file(destination), "written": True}


def validate_checkpoint_manifest(manifest: dict) -> dict:
    required = {"manifest_version", "architecture", "stage", "checkpoint", "dataset", "tokenizer_sha256", "model_config", "training_config", "metrics", "parent_checkpoint_sha256"}
    if not isinstance(manifest, dict) or set(manifest) != required:
        raise ValueError("manifest schema does not match V2.3")
    if manifest["manifest_version"] != MANIFEST_VERSION or manifest["architecture"] != ARCHITECTURE:
        raise ValueError("unsupported manifest version or architecture")
    if not isinstance(manifest["stage"], str) or not manifest["stage"].strip():
        raise ValueError("manifest stage is invalid")
    for key in ("checkpoint", "dataset"):
        item = manifest[key]
        if not isinstance(item, dict) or set(item) != {"filename", "sha256"} or not isinstance(item["filename"], str) or not item["filename"]:
            raise ValueError(f"manifest {key} reference is invalid")
        _digest(item["sha256"], f"{key}.sha256")
    _digest(manifest["tokenizer_sha256"], "tokenizer_sha256")
    if manifest["parent_checkpoint_sha256"] is not None:
        _digest(manifest["parent_checkpoint_sha256"], "parent_checkpoint_sha256")
    for key in ("model_config", "training_config", "metrics"):
        if not isinstance(manifest[key], dict):
            raise ValueError(f"manifest {key} must be a mapping")
        json.dumps(manifest[key], sort_keys=True, allow_nan=False)
    return {"valid": True, "stage": manifest["stage"], "has_parent": manifest["parent_checkpoint_sha256"] is not None}


def verify_checkpoint_manifest(
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    *,
    parent_checkpoint_path: str | Path | None = None,
) -> dict:
    """Verify exact artifact bytes and metadata against a stored sidecar."""
    with Path(manifest_path).open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    validate_checkpoint_manifest(manifest)
    checkpoint_hash = sha256_file(checkpoint_path)
    dataset_hash = sha256_file(dataset_path)
    checks = {
        "checkpoint_matches": checkpoint_hash == manifest["checkpoint"]["sha256"],
        "dataset_matches": dataset_hash == manifest["dataset"]["sha256"],
    }
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload is invalid")
    checks["architecture_matches"] = payload.get("architecture") == manifest["architecture"]
    checks["model_config_matches"] = payload.get("config") == manifest["model_config"]
    checks["tokenizer_matches"] = _canonical_hash(payload.get("tokenizer")) == manifest["tokenizer_sha256"]
    expected_parent = manifest["parent_checkpoint_sha256"]
    if expected_parent is None:
        checks["parent_matches"] = parent_checkpoint_path is None
    else:
        checks["parent_matches"] = parent_checkpoint_path is not None and Path(parent_checkpoint_path).is_file() and sha256_file(parent_checkpoint_path) == expected_parent
    return {
        "verified": all(checks.values()),
        "checks": checks,
        "checkpoint_sha256": checkpoint_hash,
        "dataset_sha256": dataset_hash,
        "stage": manifest["stage"],
    }


__all__ = ["build_checkpoint_manifest", "write_checkpoint_manifest", "validate_checkpoint_manifest", "verify_checkpoint_manifest", "sha256_file"]
