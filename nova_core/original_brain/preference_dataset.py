"""V1.7: provenance-checked preference pairs for later preference optimisation."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import hashlib, json
from pathlib import Path
from .corpus import ALLOWED_LICENSES
from .semantic_features import normalize_text

@dataclass(frozen=True)
class PreferencePair:
    prompt: str
    chosen: str
    rejected: str
    language: str
    split: str
    source_url: str
    license: str
    license_url: str

def load_preference_pairs(path: str | Path, *, split: str | None = None) -> list[PreferencePair]:
    if split not in (None, "train", "eval"): raise ValueError("split must be train, eval, or None")
    rows, prompts = [], {}
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip(): continue
            try: row = json.loads(line)
            except json.JSONDecodeError as exc: raise ValueError(f"invalid JSON on line {line_no}") from exc
            if not isinstance(row, dict): raise ValueError(f"line {line_no} must be an object")
            if row.get("approved_for_training") is not True: raise ValueError(f"line {line_no} is not approved")
            current = row.get("split")
            if current not in ("train", "eval"): raise ValueError(f"line {line_no} has invalid split")
            if split and current != split: continue
            fields = ("prompt","chosen","rejected","language","source_url","license","license_url")
            if any(not isinstance(row.get(k), str) or not row[k].strip() for k in fields):
                raise ValueError(f"line {line_no} has missing preference metadata")
            if normalize_text(row["chosen"]) == normalize_text(row["rejected"]):
                raise ValueError(f"line {line_no} chosen and rejected responses are identical")
            if row["license"] not in ALLOWED_LICENSES: raise ValueError(f"line {line_no} has unsupported licence")
            for key in ("source_url","license_url"):
                if not row[key].startswith("https://"): raise ValueError(f"line {line_no} {key} must use HTTPS")
            fingerprint = normalize_text(row["prompt"])
            if fingerprint in prompts: raise ValueError(f"duplicate preference prompt on line {line_no}")
            prompts[fingerprint] = current
            rows.append(PreferencePair(row["prompt"],row["chosen"],row["rejected"],row["language"],current,row["source_url"],row["license"],row["license_url"]))
    return rows

def preference_dataset_manifest(path: str | Path) -> dict:
    raw = Path(path).read_bytes()
    train, evaluation = load_preference_pairs(path, split="train"), load_preference_pairs(path, split="eval")
    if not train or not evaluation: raise ValueError("preference data requires non-empty train and eval splits")
    train_prompts = {normalize_text(x.prompt) for x in train}
    eval_prompts = {normalize_text(x.prompt) for x in evaluation}
    if train_prompts & eval_prompts: raise ValueError("preference prompt leakage across splits")
    return {"dataset_sha256":hashlib.sha256(raw).hexdigest(),"train_pairs":len(train),"eval_pairs":len(evaluation),"training_performed":False}

__all__ = ["PreferencePair","load_preference_pairs","preference_dataset_manifest"]
