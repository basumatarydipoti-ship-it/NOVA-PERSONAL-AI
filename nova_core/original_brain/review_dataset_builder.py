"""Convert explicitly owner-approved semantic reviews into a bound dataset.

This is a manual export gate. It never infers approval from a score, never
creates missing validation/eval examples, and never starts training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_reviewed_dataset(*, reviews_path: str | Path, output_path: str | Path,
                           manifest_path: str | Path, owner_approved: bool = False) -> dict:
    if owner_approved is not True:
        raise PermissionError("explicit --owner-approved confirmation is required")
    reviews_file = Path(reviews_path)
    if not reviews_file.is_file():
        raise FileNotFoundError(reviews_file)
    rows: list[dict] = []
    seen: set[str] = set()
    with reviews_file.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_no}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"review on line {line_no} must be an object")
            if item.get("owner_approved") is not True or item.get("review_status") != "approved":
                raise PermissionError(f"review on line {line_no} lacks explicit owner approval")
            required = ("attempt_id", "task_id", "prompt", "corrected_answer",
                        "source_url", "license", "checkpoint_sha256", "split")
            if any(not isinstance(item.get(key), str) or not item[key].strip() for key in required):
                raise ValueError(f"review on line {line_no} is missing required fields")
            if not item["source_url"].startswith("https://"):
                raise ValueError(f"review on line {line_no} has invalid source URL")
            if item["license"] not in {"Public Domain", "CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"}:
                raise ValueError(f"review on line {line_no} has unsupported licence")
            if len(item["checkpoint_sha256"]) != 64 or any(
                char not in "0123456789abcdef" for char in item["checkpoint_sha256"].lower()
            ):
                raise ValueError(f"review on line {line_no} has invalid checkpoint fingerprint")
            if item["split"] not in {"train", "validation", "eval"}:
                raise ValueError(f"review on line {line_no} has invalid split")
            if item["attempt_id"] in seen:
                raise ValueError(f"duplicate attempt_id on line {line_no}")
            seen.add(item["attempt_id"])
            rows.append({
                "approved_for_training": True,
                "split": item["split"],
                "prompt": item["prompt"].strip(),
                "response": item["corrected_answer"].strip(),
                "source_url": item["source_url"],
                "license": item["license"],
                "review_provenance": {
                    "attempt_id": item["attempt_id"],
                    "task_id": item["task_id"],
                    "student_checkpoint_sha256": item["checkpoint_sha256"],
                    "owner_review_status": "approved",
                    "owner_approved": True,
                },
            })
    counts = {split: sum(row["split"] == split for row in rows)
              for split in ("train", "validation", "eval")}
    if not all(counts.values()):
        raise ValueError("approved reviews must include non-empty train, validation and eval splits")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\\n")
    manifest = {
        "owner_approved": True,
        "dataset_sha256": sha256_file(output),
        "training_stage": "instruction",
        "records": len(rows),
        "split_counts": counts,
        "source_reviews_sha256": sha256_file(reviews_file),
        "note": "Generated only from individually owner-approved semantic reviews. Recheck content, licence and split independence before training.",
    }
    manifest_file = Path(manifest_path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Export owner-approved semantic reviews as a training candidate dataset")
    parser.add_argument("--reviews", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--owner-approved", action="store_true",
                        help="explicitly confirm that the owner approved this export")
    args = parser.parse_args()
    result = build_reviewed_dataset(
        reviews_path=args.reviews, output_path=args.output,
        manifest_path=args.manifest, owner_approved=args.owner_approved,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
