"""V2.2 deterministic, provenance-aware training dataset engineering.

Only already-approved records are exported. Source groups never cross splits.
This module prepares data; it does not discover, approve, license, or train on it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

from .corpus import ALLOWED_LICENSES, validate_corpus
from .curriculum import STAGE_ORDER
from .tokenizer import tokenizer_to_dict

LANGUAGES = {"hi", "en", "mixed"}
REQUIRED = ("text", "source_title", "source_url", "license", "license_url", "language")


def _normalise_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _valid_https(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.hostname) and not parsed.username and not parsed.password


def _read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"record on line {line_number} must be an object")
            rows.append(row)
    return rows


def _atomic_write(path: str | Path, content: str, *, overwrite: bool) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing file: {target}")
    fd, temporary = tempfile.mkstemp(prefix=target.name, suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if target.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite existing file: {target}")
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def prepare_training_dataset(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    eval_fraction: float = 0.1,
    seed: int = 42,
    overwrite: bool = False,
) -> dict:
    """Build a deterministic source-grouped train/eval corpus from approved rows."""
    if not math.isfinite(eval_fraction) or not 0.0 < eval_fraction < 1.0:
        raise ValueError("eval_fraction must be strictly between zero and one")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    rows = _read_jsonl(source_path)
    approved = [row for row in rows if row.get("approved_for_training") is True]
    excluded = len(rows) - len(approved)
    if not approved:
        raise ValueError("no explicitly approved records were found")

    seen_text: dict[str, int] = {}
    groups: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for index, row in enumerate(approved, 1):
        missing = [field for field in REQUIRED if not isinstance(row.get(field), str) or not row[field].strip()]
        if missing:
            raise ValueError(f"approved record {index} is missing: {', '.join(missing)}")
        if row["license"] not in ALLOWED_LICENSES:
            raise ValueError(f"approved record {index} has an unsupported licence label")
        if not _valid_https(row["source_url"]) or not _valid_https(row["license_url"]):
            raise ValueError(f"approved record {index} requires valid HTTPS source and licence URLs")
        if row["language"] not in LANGUAGES:
            raise ValueError(f"approved record {index} has unsupported language metadata")
        stage = row.get("stage", row.get("training_stage"))
        if stage not in STAGE_ORDER:
            raise ValueError(f"approved record {index} needs a valid curriculum stage")
        if len(row["text"].strip()) < 20:
            raise ValueError(f"approved record {index} is too short")
        fingerprint = hashlib.sha256(_normalise_text(row["text"]).encode("utf-8")).hexdigest()
        if fingerprint in seen_text:
            raise ValueError(f"duplicate approved text at records {seen_text[fingerprint]} and {index}")
        seen_text[fingerprint] = index
        clean = dict(row)
        clean["source_title"] = row["source_title"].strip()
        clean["source_url"] = row["source_url"].strip()
        clean["license_url"] = row["license_url"].strip()
        clean["stage"] = stage
        clean.pop("training_stage", None)
        groups[row["source_url"].strip()].append((index, clean))

    if len(groups) < 2:
        raise ValueError("at least two distinct source URLs are required for leakage-resistant train/eval splitting")

    total = len(approved)
    target_eval = max(1, min(total - 1, int(round(total * eval_fraction))))
    ordered_groups = sorted(
        groups,
        key=lambda source: hashlib.sha256(f"{seed}:{source}".encode("utf-8")).hexdigest(),
    )
    eval_sources: set[str] = set()
    eval_count = 0
    # Select complete source groups, never individual records, to approach the target.
    remaining = list(ordered_groups)
    while remaining and (not eval_sources or eval_count < target_eval):
        best = min(
            remaining,
            key=lambda source: (
                abs(target_eval - (eval_count + len(groups[source]))),
                hashlib.sha256(f"{seed}:{source}".encode("utf-8")).hexdigest(),
            ),
        )
        if eval_sources and abs(target_eval - eval_count) <= abs(target_eval - (eval_count + len(groups[best]))):
            break
        eval_sources.add(best)
        eval_count += len(groups[best])
        remaining.remove(best)
        if len(remaining) == 0:
            raise ValueError("source grouping cannot leave at least one training source")

    prepared = []
    for source in sorted(groups):
        split = "eval" if source in eval_sources else "train"
        for original_index, row in groups[source]:
            row["split"] = split
            row["preparation_seed"] = seed
            prepared.append((source, original_index, row))
    prepared.sort(key=lambda item: (item[0], hashlib.sha256(_normalise_text(item[2]["text"]).encode("utf-8")).hexdigest()))
    content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for _, _, row in prepared)
    _atomic_write(destination_path, content, overwrite=overwrite)

    validation = validate_corpus(destination_path)
    if validation["errors"]:
        raise RuntimeError("prepared corpus failed validation: " + "; ".join(validation["errors"][:8]))
    manifest = build_dataset_manifest(destination_path)
    manifest.update({
        "source_file_sha256": _sha256_file(source_path),
        "excluded_unapproved_records": excluded,
        "seed": seed,
        "requested_eval_fraction": eval_fraction,
        "actual_eval_fraction": manifest["splits"]["eval"]["records"] / total,
        "source_groups": len(groups),
        "train_source_groups": len(groups) - len(eval_sources),
        "eval_source_groups": len(eval_sources),
        "source_group_leakage": False,
        "prepared": True,
        "approval_performed": False,
        "training_performed": False,
    })
    return manifest


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_dataset_manifest(path: str | Path, tokenizer=None) -> dict:
    """Create reproducible corpus statistics and exact-byte fingerprints."""
    source = Path(path)
    validation = validate_corpus(source)
    if validation["errors"]:
        raise ValueError("dataset validation failed: " + "; ".join(validation["errors"][:8]))
    rows = _read_jsonl(source)
    split_counts = {name: Counter() for name in ("train", "eval")}
    language_counts = Counter()
    stage_counts = Counter()
    source_splits: dict[str, set[str]] = defaultdict(set)
    token_counts = Counter()
    for row in rows:
        split = row["split"]
        split_counts[split]["records"] += 1
        split_counts[split]["characters"] += len(row["text"])
        language_counts[row.get("language", "unassigned")] += 1
        stage_counts[row.get("stage", row.get("training_stage", "unassigned"))] += 1
        source_splits[row["source_url"]].add(split)
        if tokenizer is not None:
            token_counts[split] += len(tokenizer.encode(row["text"], add_special_tokens=False))
    leakage = sorted(source for source, splits in source_splits.items() if len(splits) > 1)
    return {
        "schema_version": 1,
        "dataset_sha256": _sha256_file(source),
        "bytes": source.stat().st_size,
        "records": len(rows),
        "splits": {
            name: {
                "records": split_counts[name]["records"],
                "characters": split_counts[name]["characters"],
                "tokens": token_counts[name] if tokenizer is not None else None,
            } for name in ("train", "eval")
        },
        "languages": dict(sorted(language_counts.items())),
        "stages": dict(sorted(stage_counts.items())),
        "source_groups": len(source_splits),
        "source_group_leakage": leakage,
        "validation_passed": True,
        "tokenizer_fingerprint": (
            hashlib.sha256(json.dumps(tokenizer_to_dict(tokenizer), sort_keys=True).encode("utf-8")).hexdigest()
            if tokenizer is not None and hasattr(tokenizer, "to_dict") else None
        ),
    }


def verify_dataset_manifest(path: str | Path, manifest: dict) -> dict:
    """Verify that a dataset still matches a previously generated manifest."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("unsupported dataset manifest")
    current = build_dataset_manifest(path)
    expected = manifest.get("dataset_sha256")
    matches = isinstance(expected, str) and expected == current["dataset_sha256"]
    return {
        "verified": matches,
        "expected_sha256": expected,
        "actual_sha256": current["dataset_sha256"],
        "record_count_matches": manifest.get("records") == current["records"],
    }


def write_dataset_manifest(path: str | Path, manifest: dict, *, overwrite: bool = False) -> None:
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("unsupported dataset manifest")
    _atomic_write(path, json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", overwrite=overwrite)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="NOVA V2.2 dataset engineering")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--eval-fraction", type=float, default=0.1)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--overwrite", action="store_true")
    manifest_parser = commands.add_parser("manifest")
    manifest_parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare_training_dataset(args.source, args.output, eval_fraction=args.eval_fraction, seed=args.seed, overwrite=args.overwrite)
    else:
        result = build_dataset_manifest(args.dataset)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result.get("prepared", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["prepare_training_dataset", "build_dataset_manifest", "verify_dataset_manifest", "write_dataset_manifest"]
