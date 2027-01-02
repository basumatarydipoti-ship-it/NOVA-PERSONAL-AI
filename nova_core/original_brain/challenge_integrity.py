"""Detect exact prompt overlap between held-out challenge and other datasets."""
from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path


def _normalise_prompt(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _load_prompts(path: str | Path) -> tuple[set[str], str]:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    prompts = set()
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: record must be an object")
        for field in ("prompt", "instruction"):
            value = row.get(field)
            if isinstance(value, str) and value.strip():
                prompts.add(_normalise_prompt(value))
    return prompts, digest


def audit_heldout_isolation(*, challenge_path: str | Path,
                            comparison_dataset_paths: list[str | Path]) -> dict:
    """Fail closed on identical files or exact normalized prompt overlap."""
    if not isinstance(comparison_dataset_paths, list):
        raise ValueError("comparison_dataset_paths must be a list")
    challenge_prompts, challenge_hash = _load_prompts(challenge_path)
    overlaps = []
    comparisons = []
    seen_paths = set()
    for path in comparison_dataset_paths:
        resolved = str(Path(path).resolve())
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        prompts, digest = _load_prompts(path)
        exact_file_match = digest == challenge_hash
        shared = sorted(challenge_prompts.intersection(prompts))
        comparisons.append({
            "dataset": Path(path).name,
            "dataset_sha256": digest,
            "exact_file_match": exact_file_match,
            "shared_prompt_count": len(shared),
        })
        if exact_file_match or shared:
            overlaps.append({
                "dataset": Path(path).name,
                "exact_file_match": exact_file_match,
                "shared_prompts": shared[:20],
                "shared_prompt_count": len(shared),
            })
    return {
        "passed": not overlaps,
        "challenge_sha256": challenge_hash,
        "comparison_dataset_count": len(comparisons),
        "comparisons": comparisons,
        "overlaps": overlaps,
        "method": "exact_normalized_prompt_and_file_hash",
        "limitations": [
            "This detects exact prompt reuse, not paraphrased or semantically similar leakage.",
            "No overlap does not prove the evaluation set is statistically independent.",
            "Manual dataset provenance review is still required.",
        ],
    }


__all__ = ["audit_heldout_isolation"]
