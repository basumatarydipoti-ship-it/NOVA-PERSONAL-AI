"""V3.1 architecture and data-contract freeze for NOVA's isolated brain.

This module creates deterministic, reviewable freeze manifests. It does not
claim a trained checkpoint exists and does not change production.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from .model_v2 import NovaV2Config
from .tokenizer import (
    BOS_ID, EOS_ID, PAD_ID, UNK_ID, BPETokenizer, ByteTokenizer,
    tokenizer_from_dict, tokenizer_to_dict,
)

FREEZE_SCHEMA_VERSION = 1
ARCHITECTURE_ID = "nova_v2_rope_rmsnorm_swiglu"
TOKENIZER_POLICY_VERSION = "nova-tokenizer-contract-v1"
DATA_CONTRACT_VERSION = "nova-corpus-contract-v1"
SUPPORTED_LANGUAGES = ("en", "hi", "mixed")
REQUIRED_DATA_FIELDS = (
    "text", "source_title", "source_url", "license", "license_url", "split",
    "approved_for_training",
)
ALLOWED_SPLITS = ("train", "eval")
ALLOWED_LICENSES = ("Public Domain", "CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0")


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _tokenizer_policy(tokenizer: ByteTokenizer | BPETokenizer) -> dict:
    if isinstance(tokenizer, BPETokenizer):
        kind = "nova-byte-bpe-v1"
    elif isinstance(tokenizer, ByteTokenizer):
        kind = "nova-byte-v1"
    else:
        raise TypeError("unsupported tokenizer implementation")
    return {
        "policy_version": TOKENIZER_POLICY_VERSION,
        "format": kind,
        "special_token_ids": {
            "pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID, "unk": UNK_ID,
        },
        "base_byte_offset": 4,
        "utf8_byte_fallback": True,
        "bpe_training_scope": "approved training split only",
        "evaluation_text_used_for_tokenizer_training": False,
    }


def build_architecture_freeze(
    model_config: NovaV2Config,
    tokenizer: ByteTokenizer | BPETokenizer,
    *,
    profile_name: str = "research_reference_v2",
) -> dict:
    """Build a deterministic freeze for the selected architecture/config/tokenizer."""
    if not isinstance(model_config, NovaV2Config):
        raise TypeError("model_config must be NovaV2Config")
    if not isinstance(tokenizer, (ByteTokenizer, BPETokenizer)):
        raise TypeError("unsupported tokenizer implementation")
    if model_config.vocab_size != tokenizer.vocab_size:
        raise ValueError("model vocabulary size must equal tokenizer vocabulary size")
    if not isinstance(profile_name, str) or not profile_name.strip():
        raise ValueError("profile_name is required")
    config = asdict(model_config)
    tokenizer_definition = tokenizer_to_dict(tokenizer)
    policy = _tokenizer_policy(tokenizer)
    data_contract = {
        "version": DATA_CONTRACT_VERSION,
        "required_fields": list(REQUIRED_DATA_FIELDS),
        "allowed_languages": list(SUPPORTED_LANGUAGES),
        "allowed_splits": list(ALLOWED_SPLITS),
        "allowed_licenses": list(ALLOWED_LICENSES),
        "approval_required": True,
        "source_and_license_urls_require_https": True,
        "duplicate_text_across_splits_forbidden": True,
        "source_url_cross_split_leakage_forbidden": True,
        "private_conversations_approved_by_default": False,
    }
    payload = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "profile_name": profile_name.strip(),
        "architecture_id": ARCHITECTURE_ID,
        "model_config": config,
        "model_config_sha256": canonical_sha256(config),
        "tokenizer_definition": tokenizer_definition,
        "tokenizer_sha256": canonical_sha256(tokenizer_definition),
        "tokenizer_policy": policy,
        "tokenizer_policy_sha256": canonical_sha256(policy),
        "data_contract": data_contract,
        "data_contract_sha256": canonical_sha256(data_contract),
        "language_scope": list(SUPPORTED_LANGUAGES),
        "production_mutation_allowed": False,
    }
    payload["freeze_sha256"] = canonical_sha256(payload)
    return payload


def validate_architecture_freeze(freeze: Mapping[str, Any]) -> dict:
    """Validate schema, fingerprints, model/tokenizer compatibility and invariants."""
    if not isinstance(freeze, Mapping):
        raise TypeError("freeze must be a mapping")
    required = {
        "schema_version", "profile_name", "architecture_id", "model_config",
        "model_config_sha256", "tokenizer_definition", "tokenizer_sha256",
        "tokenizer_policy", "tokenizer_policy_sha256", "data_contract",
        "data_contract_sha256", "language_scope", "production_mutation_allowed",
        "freeze_sha256",
    }
    if set(freeze) != required:
        raise ValueError("architecture freeze schema has missing or extra fields")
    if freeze["schema_version"] != FREEZE_SCHEMA_VERSION:
        raise ValueError("unsupported freeze schema version")
    if freeze["architecture_id"] != ARCHITECTURE_ID:
        raise ValueError("unsupported architecture identifier")
    if freeze["production_mutation_allowed"] is not False:
        raise ValueError("architecture freeze cannot authorize production changes")
    for value_key, digest_key in (
        ("model_config", "model_config_sha256"),
        ("tokenizer_definition", "tokenizer_sha256"),
        ("tokenizer_policy", "tokenizer_policy_sha256"),
        ("data_contract", "data_contract_sha256"),
    ):
        if canonical_sha256(freeze[value_key]) != freeze[digest_key]:
            raise ValueError(f"{value_key} fingerprint mismatch")
    without_digest = dict(freeze)
    claimed = without_digest.pop("freeze_sha256")
    if canonical_sha256(without_digest) != claimed:
        raise ValueError("freeze fingerprint mismatch")
    try:
        config = NovaV2Config(**dict(freeze["model_config"]))
        tokenizer = tokenizer_from_dict(dict(freeze["tokenizer_definition"]))
    except (TypeError, ValueError) as exc:
        raise ValueError("frozen model/tokenizer configuration is invalid") from exc
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("frozen model and tokenizer vocabularies differ")
    if freeze["language_scope"] != list(SUPPORTED_LANGUAGES):
        raise ValueError("language scope differs from the frozen Hindi-English contract")
    policy = freeze["tokenizer_policy"]
    if not isinstance(policy, Mapping):
        raise ValueError("tokenizer policy must be a mapping")
    if policy.get("evaluation_text_used_for_tokenizer_training") is not False:
        raise ValueError("evaluation data cannot train the tokenizer")
    contract = freeze["data_contract"]
    if not isinstance(contract, Mapping):
        raise ValueError("data contract must be a mapping")
    if contract.get("approval_required") is not True:
        raise ValueError("explicit corpus approval is required")
    if contract.get("private_conversations_approved_by_default") is not False:
        raise ValueError("private conversations cannot be approved by default")
    return {
        "valid": True,
        "architecture_id": ARCHITECTURE_ID,
        "profile_name": freeze["profile_name"],
        "freeze_sha256": claimed,
        "vocab_size": config.vocab_size,
        "language_scope": tuple(freeze["language_scope"]),
    }


def write_architecture_freeze(
    path: str | Path, freeze: Mapping[str, Any], *, overwrite: bool = False,
) -> dict:
    """Atomically persist a validated freeze manifest; refuses overwrite by default."""
    validate_architecture_freeze(freeze)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite architecture freeze: {destination}")
    fd, temporary = tempfile.mkstemp(
        prefix=destination.name, suffix=".tmp", dir=destination.parent,
    )
    os.close(fd)
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(dict(freeze), stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if destination.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite architecture freeze: {destination}")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {
        "path": str(destination),
        "freeze_sha256": freeze["freeze_sha256"],
        "written": True,
    }


def load_architecture_freeze(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        freeze = json.load(stream)
    validate_architecture_freeze(freeze)
    return freeze


def verify_checkpoint_against_freeze(
    checkpoint_path: str | Path, freeze: Mapping[str, Any],
) -> dict:
    """Verify a real checkpoint's architecture/config/tokenizer against the freeze."""
    validate_architecture_freeze(freeze)
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint payload must be a mapping")
    checks = {
        "architecture_matches": checkpoint.get("architecture") == freeze["architecture_id"],
        "model_config_matches": checkpoint.get("config") == freeze["model_config"],
        "tokenizer_matches": canonical_sha256(checkpoint.get("tokenizer")) == freeze["tokenizer_sha256"],
    }
    return {
        "verified": all(checks.values()),
        "checks": checks,
        "freeze_sha256": freeze["freeze_sha256"],
    }


__all__ = [
    "ARCHITECTURE_ID", "DATA_CONTRACT_VERSION", "FREEZE_SCHEMA_VERSION",
    "SUPPORTED_LANGUAGES", "build_architecture_freeze",
    "validate_architecture_freeze", "write_architecture_freeze",
    "load_architecture_freeze", "verify_checkpoint_against_freeze",
    "canonical_sha256",
]
