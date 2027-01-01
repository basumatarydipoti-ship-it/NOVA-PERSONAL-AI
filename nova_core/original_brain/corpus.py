"""Validate provenance and licensing metadata before corpus ingestion."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

ALLOWED_LICENSES = {
    "Public Domain",
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
}
REQUIRED_FIELDS = ("text", "source_title", "source_url", "license", "license_url", "split")


def validate_corpus(path: str | Path) -> dict[str, int | list[str]]:
    """Validate JSONL source metadata; never fetch or certify a source license."""
    errors: list[str] = []
    seen: set[str] = set()
    counts = {"train": 0, "eval": 0}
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
            if row["split"] not in counts:
                errors.append(f"line {line_no}: split must be train or eval")
            else:
                counts[row["split"]] += 1
            text = row["text"]
            if not isinstance(text, str) or not text.strip():
                errors.append(f"line {line_no}: text must be non-empty")
                continue
            fingerprint = " ".join(text.casefold().split())
            if fingerprint in seen:
                errors.append(f"line {line_no}: duplicate text detected")
            seen.add(fingerprint)
    if counts["train"] == 0:
        errors.append("corpus has no training records")
    if counts["eval"] == 0:
        errors.append("corpus has no held-out evaluation records")
    return {"train_records": counts["train"], "eval_records": counts["eval"], "errors": errors}


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Validate NOVA training corpus provenance")
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    result = validate_corpus(args.dataset)
    print(json.dumps(result, indent=2))
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())