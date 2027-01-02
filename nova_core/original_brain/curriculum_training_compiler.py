"""Compile individually owner-approved teacher lessons into a V2 instruction corpus.

This tool never grants approval. Every source lesson must already carry an
explicit owner_approved=true decision, verified source/licence metadata, and
an owner-assigned train/validation/eval split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from .corpus import ALLOWED_LICENSES, validate_corpus


def _https(value: object) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.hostname) and not parsed.username and not parsed.password


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compile_approved_lessons(
    source_paths: list[str | Path],
    destination_path: str | Path,
    manifest_path: str | Path,
    *,
    owner_approved: bool = False,
    overwrite: bool = False,
) -> dict:
    if owner_approved is not True:
        raise PermissionError("explicit --owner-approved confirmation is required")
    rows: list[dict] = []
    seen_ids: set[str] = set()
    for source_path in source_paths:
        with Path(source_path).open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    lesson = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{source_path}:{line_number}: invalid JSON") from exc
                where = f"{source_path}:{line_number}"
                if not isinstance(lesson, dict):
                    raise ValueError(f"{where}: lesson must be an object")
                if lesson.get("owner_approved") is not True:
                    raise PermissionError(f"{where}: lesson is not explicitly owner-approved")
                if lesson.get("approved_for_training") is not True:
                    raise PermissionError(f"{where}: approved_for_training must be true after review")
                if lesson.get("split") not in {"train", "validation", "eval"}:
                    raise ValueError(f"{where}: owner must assign train, validation, or eval split")
                if lesson.get("language") not in {"en", "hi"}:
                    raise ValueError(f"{where}: language must be en or hi")
                lesson_id = lesson.get("lesson_id")
                if not isinstance(lesson_id, str) or not lesson_id.strip() or lesson_id in seen_ids:
                    raise ValueError(f"{where}: missing or duplicate lesson_id")
                seen_ids.add(lesson_id)
                for field in ("concept_explanation", "worked_example", "practice_prompt", "reference_answer"):
                    if not isinstance(lesson.get(field), str) or not lesson[field].strip():
                        raise ValueError(f"{where}: missing {field}")
                if lesson.get("license") not in ALLOWED_LICENSES:
                    raise ValueError(f"{where}: licence label is not on the approved allowlist")
                if not _https(lesson.get("source_url")) or not _https(lesson.get("license_url")):
                    raise ValueError(f"{where}: verified HTTPS source_url and license_url are required")
                title = str(lesson.get("title") or lesson_id).strip()
                prompt = (
                    f"विषय: {title}\n\n"
                    f"अवधारणा: {lesson['concept_explanation']}\n\n"
                    f"उदाहरण: {lesson['worked_example']}\n\n"
                    f"प्रश्न: {lesson['practice_prompt']}"
                    if lesson["language"] == "hi"
                    else f"Topic: {title}\n\nConcept: {lesson['concept_explanation']}\n\nWorked example: {lesson['worked_example']}\n\nTask: {lesson['practice_prompt']}"
                )
                response = lesson["reference_answer"].strip()
                text = prompt + "\n\nAssistant: " + response
                rows.append({
                    "text": text,
                    "prompt": prompt,
                    "response": response,
                    "source_title": title,
                    "source_url": lesson["source_url"],
                    "license": lesson["license"],
                    "license_url": lesson["license_url"],
                    "language": lesson["language"],
                    "domain": lesson.get("domain", "general"),
                    "lesson_id": lesson_id,
                    "training_stage": "instruction",
                    "split": lesson["split"],
                    "approved_for_training": True,
                    "owner_approved": True,
                })
    if not rows:
        raise ValueError("no approved lessons were supplied")
    counts = {split: sum(row["split"] == split for row in rows) for split in ("train", "validation", "eval")}
    if any(counts[split] == 0 for split in counts):
        raise ValueError("approved lessons must include non-empty train, validation, and eval splits")
    content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    destination = Path(destination_path)
    manifest_file = Path(manifest_path)
    for path in (destination, manifest_file):
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite {path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    def atomic_write(path: Path, value: str) -> None:
        fd, temp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(value)
                handle.flush()
                os.fsync(handle.fileno())
            if path.exists() and not overwrite:
                raise FileExistsError(f"refusing to overwrite {path}")
            os.replace(temp_name, path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
    atomic_write(destination, content)
    validation = validate_corpus(destination)
    if validation["errors"]:
        destination.unlink(missing_ok=True)
        raise ValueError("compiled dataset failed corpus validation: " + "; ".join(validation["errors"][:10]))
    manifest = {
        "owner_approved": True,
        "training_stage": "instruction",
        "dataset_sha256": _sha256(destination),
        "records": len(rows),
        "splits": counts,
        "languages": {language: sum(row["language"] == language for row in rows) for language in ("en", "hi")},
        "source_files": [str(path) for path in source_paths],
        "source_file_sha256": {str(path): _sha256(path) for path in source_paths},
        "validation": validation,
        "training_performed": False,
        "candidate_created": False,
        "promotion_attempted": False,
        "production_changed": False,
        "note": "Manifest is created only after explicit owner approval and exact source/licence/split checks. It authorizes this exact dataset for the separate candidate-training runner; it does not itself start training.",
    }
    atomic_write(manifest_file, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, help="Reviewed lesson JSONL; may be repeated")
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--owner-approved", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    report = compile_approved_lessons(
        args.source, args.output, args.manifest,
        owner_approved=args.owner_approved, overwrite=args.overwrite,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
