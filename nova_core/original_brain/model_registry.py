"""Local model registry with evaluation-gated, explicit promotion.

Promotion updates only this research registry. It never deploys or changes the
production NOVA service.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class ModelRegistry:
    def __init__(self, registry_path: str | Path) -> None:
        self.path = Path(registry_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._save({"schema_version": 1, "models": {}, "active_model_id": None, "previous_model_id": None})

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("model registry is unreadable") from exc
        if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("models"), dict):
            raise ValueError("invalid model registry structure")
        return data

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=self.path.name, suffix=".tmp", dir=str(self.path.parent))
        os.close(fd)
        try:
            Path(temporary).write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @staticmethod
    def _digest(checkpoint: Path) -> str:
        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def register(
        self,
        checkpoint_path: str | Path,
        *,
        evaluation: dict,
        label: str,
    ) -> dict:
        """Register an evaluated checkpoint; registration does not promote it."""
        checkpoint = Path(checkpoint_path).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if not isinstance(label, str) or not label.strip():
            raise ValueError("model label is required")
        try:
            loss = float(evaluation["loss"])
            perplexity = float(evaluation["perplexity"])
            tokens = int(evaluation["tokens"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("evaluation must contain loss, perplexity and tokens") from exc
        import math
        if not all(math.isfinite(value) and value > 0 for value in (loss, perplexity)) or tokens < 1:
            raise ValueError("evaluation metrics must be finite and positive")
        data = self._load()
        model_id = str(uuid4())
        record = {
            "model_id": model_id,
            "label": label.strip(),
            "checkpoint_path": str(checkpoint),
            "sha256": self._digest(checkpoint),
            "evaluation": {"loss": loss, "perplexity": perplexity, "tokens": tokens},
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        data["models"][model_id] = record
        self._save(data)
        return record

    def get(self, model_id: str) -> dict | None:
        return self._load()["models"].get(model_id)

    def list(self) -> list[dict]:
        return list(self._load()["models"].values())

    def compare(self, candidate_id: str, baseline_id: str | None = None) -> dict:
        data = self._load()
        baseline_id = baseline_id or data.get("active_model_id")
        if not baseline_id:
            raise ValueError("no active baseline model is registered")
        if candidate_id == baseline_id:
            raise ValueError("candidate and baseline must be different")
        try:
            candidate = data["models"][candidate_id]
            baseline = data["models"][baseline_id]
        except KeyError as exc:
            raise KeyError("unknown candidate or baseline model") from exc
        candidate_loss = candidate["evaluation"]["loss"]
        baseline_loss = baseline["evaluation"]["loss"]
        return {
            "candidate_id": candidate_id,
            "baseline_id": baseline_id,
            "candidate_loss": candidate_loss,
            "baseline_loss": baseline_loss,
            "improved": candidate_loss < baseline_loss,
            "loss_delta": candidate_loss - baseline_loss,
        }

    def promote(self, candidate_id: str, *, approved: bool = False) -> dict:
        """Promote only a better candidate after explicit human approval."""
        if approved is not True:
            raise PermissionError("explicit approval is required for model promotion")
        data = self._load()
        if candidate_id not in data["models"]:
            raise KeyError(candidate_id)
        active_id = data.get("active_model_id")
        if active_id:
            comparison = self.compare(candidate_id, active_id)
            if not comparison["improved"]:
                raise ValueError("candidate did not improve held-out loss")
        candidate = data["models"][candidate_id]
        checkpoint = Path(candidate["checkpoint_path"])
        if not checkpoint.is_file() or self._digest(checkpoint) != candidate["sha256"]:
            raise ValueError("checkpoint missing or changed since evaluation")
        data["previous_model_id"] = active_id
        data["active_model_id"] = candidate_id
        data["models"][candidate_id]["promoted_at"] = datetime.now(timezone.utc).isoformat()
        self._save(data)
        return data["models"][candidate_id]

    def rollback(self, *, approved: bool = False) -> str:
        """Restore the previous registry selection; no service is restarted."""
        if approved is not True:
            raise PermissionError("explicit approval is required for rollback")
        data = self._load()
        previous = data.get("previous_model_id")
        current = data.get("active_model_id")
        if not previous or previous not in data["models"]:
            raise ValueError("no previous model is available for rollback")
        data["active_model_id"] = previous
        data["previous_model_id"] = current
        self._save(data)
        return previous


__all__ = ["ModelRegistry"]
