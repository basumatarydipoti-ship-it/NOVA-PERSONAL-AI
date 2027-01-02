"""V2.1 training operations: hardware plans, checkpoint integrity and run ledger."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sqlite3
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import torch


@dataclass(frozen=True)
class TrainingPlan:
    vocab_size: int = 4096
    context_length: int = 1024
    width: int = 256
    layers: int = 6
    heads: int = 8
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    device: str = "auto"
    precision: str = "auto"

    def __post_init__(self):
        if min(self.vocab_size, self.context_length, self.width, self.layers,
               self.heads, self.batch_size, self.gradient_accumulation_steps) <= 0:
            raise ValueError("model and batch dimensions must be positive")
        if self.width % self.heads or (self.width // self.heads) % 2:
            raise ValueError("width/heads must produce an even attention head dimension")
        if self.device not in {"auto", "cpu", "cuda"} and not self.device.startswith("cuda:"):
            raise ValueError("device must be auto, cpu, cuda or cuda:N")
        if self.precision not in {"auto", "fp32", "fp16", "bf16"}:
            raise ValueError("precision must be auto, fp32, fp16 or bf16")


def inspect_hardware() -> dict:
    cuda = torch.cuda.is_available()
    result = {
        "torch_version": torch.__version__,
        "cuda_available": cuda,
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count() if cuda else 0,
        "devices": [],
    }
    if cuda:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            result["devices"].append({
                "index": index, "name": props.name,
                "total_memory_bytes": int(props.total_memory),
                "major": props.major, "minor": props.minor,
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            })
    return result


def _parameter_estimate(plan: TrainingPlan) -> int:
    # Embedding + attention projections + SwiGLU + norms + output head.
    head = plan.width
    hidden = max(64, int((plan.width * (8.0 / 3.0) + 63) // 64 * 64))
    embedding = plan.vocab_size * plan.width
    attention = plan.layers * (4 * plan.width * plan.width)
    feed_forward = plan.layers * (3 * plan.width * hidden)
    norms = (2 * plan.layers + 1) * plan.width
    output = 0 if True else plan.vocab_size * plan.width
    return embedding + attention + feed_forward + norms + output


def build_training_plan(plan: TrainingPlan) -> dict:
    hardware = inspect_hardware()
    if plan.device == "auto":
        selected = "cuda:0" if hardware["cuda_available"] else "cpu"
    else:
        selected = plan.device
    if selected.startswith("cuda") and not hardware["cuda_available"]:
        raise RuntimeError("CUDA was requested but no CUDA device is available")
    if selected.startswith("cuda"):
        index = int(selected.split(":")[1]) if ":" in selected else 0
        if index >= hardware["device_count"]:
            raise ValueError("requested CUDA device index is unavailable")
        device = hardware["devices"][index]
    else:
        device = None
    precision = plan.precision
    if precision == "auto":
        precision = "bf16" if device and device["bf16_supported"] else "fp32"
    if selected == "cpu" and precision in {"fp16", "bf16"}:
        raise ValueError("CPU plan currently supports fp32 only")
    if precision == "bf16" and (not device or not device["bf16_supported"]):
        raise ValueError("bf16 requested but unsupported by selected device")
    parameters = _parameter_estimate(plan)
    return {
        "plan": asdict(plan),
        "selected_device": selected,
        "precision": precision,
        "estimated_parameters": parameters,
        "effective_batch_size": plan.batch_size * plan.gradient_accumulation_steps,
        "hardware": hardware,
        "memory_estimate_bytes_fp32_weights_only": parameters * 4,
        "memory_estimate_note": "Weights only; activations, gradients, optimiser states and allocator overhead require additional memory.",
        "training_started": False,
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_v2_checkpoint(path: str | Path) -> dict:
    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a mapping")
    required = {"architecture", "config", "state_dict", "tokenizer"}
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError("checkpoint is missing: " + ", ".join(missing))
    if payload["architecture"] != "nova_v2_rope_rmsnorm_swiglu":
        raise ValueError("unsupported checkpoint architecture")
    if not isinstance(payload["state_dict"], dict) or not payload["state_dict"]:
        raise ValueError("checkpoint state_dict is empty or invalid")
    tensors = [value for value in payload["state_dict"].values() if isinstance(value, torch.Tensor)]
    if not tensors or any(not torch.isfinite(t).all() for t in tensors):
        raise ValueError("checkpoint contains no weights or non-finite weights")
    return {
        "path": str(checkpoint),
        "sha256": sha256_file(checkpoint),
        "architecture": payload["architecture"],
        "config": payload["config"],
        "tensor_count": len(tensors),
        "parameter_count": sum(t.numel() for t in tensors),
        "training_metadata": payload.get("training", {}),
        "integrity_passed": True,
    }


class TrainingRunLedger:
    """Local SQLite ledger; records metadata only, never model weights or secrets."""
    _STATES = {"running", "completed", "failed"}

    def __init__(self, database_path: str | Path):
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS training_runs (
                run_id TEXT PRIMARY KEY, stage TEXT NOT NULL, status TEXT NOT NULL,
                dataset_sha256 TEXT NOT NULL, config_json TEXT NOT NULL,
                checkpoint_path TEXT, checkpoint_sha256 TEXT, metrics_json TEXT,
                error TEXT, started_at REAL NOT NULL, finished_at REAL
            )""")

    def start(self, *, stage: str, dataset_path: str | Path, config: dict) -> dict:
        if not isinstance(stage, str) or not stage.strip():
            raise ValueError("training stage is required")
        if not isinstance(config, dict):
            raise ValueError("config must be a mapping")
        run = {
            "run_id": str(uuid4()), "stage": stage.strip(), "status": "running",
            "dataset_sha256": sha256_file(dataset_path),
            "config_json": json.dumps(config, sort_keys=True, allow_nan=False),
            "started_at": time.time(),
        }
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT INTO training_runs (run_id,stage,status,dataset_sha256,config_json,started_at) VALUES (?,?,?,?,?,?)",
                       (run["run_id"], run["stage"], run["status"], run["dataset_sha256"], run["config_json"], run["started_at"]))
        return run

    def finish(self, run_id: str, *, checkpoint_path: str | Path, metrics: dict) -> dict:
        checkpoint = Path(checkpoint_path)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if not isinstance(metrics, dict):
            raise ValueError("metrics must be a mapping")
        encoded = json.dumps(metrics, sort_keys=True, allow_nan=False)
        digest = sha256_file(checkpoint)
        with sqlite3.connect(self.path) as db:
            cursor = db.execute("UPDATE training_runs SET status='completed',checkpoint_path=?,checkpoint_sha256=?,metrics_json=?,finished_at=? WHERE run_id=? AND status='running'",
                                (str(checkpoint), digest, encoded, time.time(), run_id))
            if cursor.rowcount != 1:
                raise ValueError("unknown run or run is no longer running")
        return self.get(run_id)

    def fail(self, run_id: str, error: str) -> dict:
        if not isinstance(error, str) or not error.strip():
            raise ValueError("failure reason is required")
        with sqlite3.connect(self.path) as db:
            cursor = db.execute("UPDATE training_runs SET status='failed',error=?,finished_at=? WHERE run_id=? AND status='running'",
                                (error[:2000], time.time(), run_id))
            if cursor.rowcount != 1:
                raise ValueError("unknown run or run is no longer running")
        return self.get(run_id)

    def get(self, run_id: str) -> dict | None:
        with sqlite3.connect(self.path) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM training_runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        for key in ("config_json", "metrics_json"):
            result[key.removesuffix("_json")] = json.loads(result.pop(key)) if result[key] else None
        return result


def save_training_snapshot(
    path: str | Path, *, model, optimizer, stage: str,
    dataset_sha256: str, step: int, config: dict, scheduler=None,
) -> dict:
    """Atomically save model/optimizer/scheduler/RNG state for exact-run resumption."""
    if not stage or not isinstance(stage, str):
        raise ValueError("snapshot stage is required")
    if not isinstance(dataset_sha256, str) or len(dataset_sha256) != 64:
        raise ValueError("dataset_sha256 must be a 64-character SHA-256 digest")
    try:
        int(dataset_sha256, 16)
    except ValueError as exc:
        raise ValueError("dataset_sha256 must be hexadecimal") from exc
    if step < 0 or not isinstance(config, dict):
        raise ValueError("step must be non-negative and config must be a mapping")
    payload = {
        "snapshot_version": 1, "stage": stage, "dataset_sha256": dataset_sha256,
        "step": step, "config": config, "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "python_rng_state": random.getstate(), "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        verified = torch.load(temporary, map_location="cpu", weights_only=True)
        if verified.get("snapshot_version") != 1 or verified.get("dataset_sha256") != dataset_sha256:
            raise RuntimeError("training snapshot verification failed")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {"path": str(destination), "dataset_sha256": dataset_sha256, "step": step,
            "snapshot_saved": True}


def restore_training_snapshot(
    path: str | Path, *, model, optimizer, expected_stage: str,
    expected_dataset_sha256: str, scheduler=None, map_location: str = "cpu",
) -> dict:
    """Restore only when stage and exact dataset hash match the saved run."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("snapshot_version") != 1:
        raise ValueError("unsupported or invalid training snapshot")
    if payload.get("stage") != expected_stage:
        raise ValueError("snapshot training stage does not match")
    if payload.get("dataset_sha256") != expected_dataset_sha256:
        raise ValueError("snapshot dataset hash does not match")
    if (payload.get("scheduler_state") is None) != (scheduler is None):
        raise ValueError("snapshot scheduler configuration does not match")
    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler_state"])
    random.setstate(payload["python_rng_state"])
    torch.set_rng_state(payload["torch_rng_state"].cpu())
    if torch.cuda.is_available() and payload.get("cuda_rng_state"):
        torch.cuda.set_rng_state_all(payload["cuda_rng_state"])
    return {"stage": payload["stage"], "step": payload["step"],
            "dataset_sha256": payload["dataset_sha256"], "resumed": True}


__all__ = ["TrainingPlan", "inspect_hardware", "build_training_plan",
           "sha256_file", "inspect_v2_checkpoint", "TrainingRunLedger", "save_training_snapshot", "restore_training_snapshot"]
