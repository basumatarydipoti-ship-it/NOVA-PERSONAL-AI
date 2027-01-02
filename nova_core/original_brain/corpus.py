"""Validate provenance and report language/data quality for NOVA corpora."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

ALLOWED_LICENSES = {
    "Public Domain",
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "NOVA-PRIVATE-OWNER-APPROVED",
}
REQUIRED_FIELDS = ("text", "source_title", "source_url", "license", "license_url", "split")


def _normalise_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _script_profile(text: str) -> str:
    devanagari = bool(re.search(r"[\u0900-\u097F]", text))
    latin = bool(re.search(r"[A-Za-z]", text))
    if devanagari and latin:
        return "mixed"
    if devanagari:
        return "devanagari"
    if latin:
        return "latin"
    return "other"


def validate_corpus(path: str | Path) -> dict[str, int | list[str]]:
    """Validate metadata, explicit approval, duplicates and split leakage."""
    errors: list[str] = []
    seen: dict[str, tuple[int, str]] = {}
    source_splits: dict[str, set[str]] = {}
    counts = {"train": 0, "validation": 0, "eval": 0}
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                errors.append(f"line {line_no}: invalid JSON")
                continue
            if not isinstance(row, dict):
                errors.append(f"line {line_no}: record must be an object")
                continue
            missing = [key for key in REQUIRED_FIELDS if not row.get(key)]
            if missing:
                errors.append("line " + str(line_no) + ": missing " + ", ".join(missing))
                continue
            if row.get("approved_for_training") is not True:
                errors.append(f"line {line_no}: approval flag must be true")
            if row["license"] not in ALLOWED_LICENSES:
                errors.append(f"line {line_no}: unsupported or unverified license label")
            for field in ("source_url", "license_url"):
                parsed = urlparse(str(row[field]))
                if parsed.scheme != "https" or not parsed.netloc:
                    errors.append(f"line {line_no}: {field} must be an HTTPS URL")
            split = row["split"]
            if split not in counts:
                errors.append(f"line {line_no}: split must be train, validation, or eval")
            else:
                counts[split] += 1
                source_splits.setdefault(str(row["source_url"]), set()).add(split)
            text = row["text"]
            if not isinstance(text, str) or not text.strip():
                errors.append(f"line {line_no}: text must be non-empty")
                continue
            fingerprint = _normalise_text(text)
            if fingerprint in seen:
                previous_line, previous_split = seen[fingerprint]
                errors.append(
                    f"line {line_no}: duplicate text detected (first seen on line {previous_line}, split {previous_split})"
                )
            else:
                seen[fingerprint] = (line_no, str(split))
    for source_url, splits in source_splits.items():
        if len(splits) > 1:
            errors.append(f"source URL appears across multiple data splits: {source_url}")
    # Keep identical user prompts out of both sides of the split.
    prompt_splits: dict[str, set[str]] = {}
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            split = row.get("split") if isinstance(row, dict) else None
            messages = row.get("messages") if isinstance(row, dict) else None
            if split not in counts or not isinstance(messages, list):
                continue
            for message in messages:
                if not isinstance(message, dict) or message.get("role") != "user":
                    continue
                content = message.get("content")
                if not isinstance(content, str) or not content.strip():
                    continue
                fingerprint = re.sub(r"[^\w\s]", " ", content.casefold(), flags=re.UNICODE)
                fingerprint = " ".join(fingerprint.split())
                if fingerprint:
                    prompt_splits.setdefault(fingerprint, set()).add(split)
    leaked_prompts = sum(1 for splits in prompt_splits.values() if len(splits) > 1)
    if leaked_prompts:
        errors.append(f"{leaked_prompts} normalized user prompt(s) appear across multiple data splits")
    if counts["train"] == 0:
        errors.append("corpus has no training records")
    if counts["eval"] == 0:
        errors.append("corpus has no held-out evaluation records")
    return {"train_records": counts["train"], "eval_records": counts["eval"], "errors": errors}


def analyze_corpus(path: str | Path) -> dict:
    """Return transparent size and script statistics; not a language certification."""
    counts = Counter()
    split_scripts: dict[str, Counter] = {"train": Counter(), "validation": Counter(), "eval": Counter()}
    total_characters = 0
    total_words = 0
    total_bytes = 0
    min_chars: int | None = None
    max_chars = 0
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_no}") from exc
            if not isinstance(row, dict) or row.get("approved_for_training") is not True:
                continue
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            split = row.get("split", "train")
            if split not in split_scripts:
                continue
            length = len(text)
            counts["records"] += 1
            total_characters += length
            total_words += len(text.split())
            total_bytes += len(text.encode("utf-8"))
            min_chars = length if min_chars is None else min(min_chars, length)
            max_chars = max(max_chars, length)
            profile = _script_profile(text)
            counts[profile] += 1
            split_scripts[split][profile] += 1
    return {
        "approved_records": counts["records"],
        "characters": total_characters,
        "utf8_bytes": total_bytes,
        "whitespace_words": total_words,
        "average_characters_per_record": (
            total_characters / counts["records"] if counts["records"] else 0.0
        ),
        "min_characters": min_chars or 0,
        "max_characters": max_chars,
        "script_profiles": {
            key: counts[key] for key in ("devanagari", "latin", "mixed", "other")
        },
        "split_script_profiles": {
            split: {key: split_scripts[split][key] for key in ("devanagari", "latin", "mixed", "other")}
            for split in ("train", "validation", "eval")
        },
        "note": "Script heuristics only; they do not verify language, quality, factuality or licensing.",
    }


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Validate and inspect NOVA training corpus")
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    validation = validate_corpus(args.dataset)
    report = {"validation": validation, "quality_report": analyze_corpus(args.dataset)}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if validation["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
