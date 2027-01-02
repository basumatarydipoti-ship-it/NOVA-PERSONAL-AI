"""Deterministic multilingual lexical/subword feature hashing for semantic experiments."""
from __future__ import annotations
import hashlib
import math
import re
import unicodedata
from collections import Counter
import torch
from torch.nn import functional as F

_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?|[^\w\s]", re.UNICODE)
_NEGATIONS = {"not", "no", "never", "without", "n't", "नहीं", "नही", "मत", "बिना"}

def normalize_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

def extract_features(text: str, *, word_ngram_max: int = 2,
                     char_ngram_min: int = 2, char_ngram_max: int = 5,
                     skip_distance: int = 2) -> Counter[str]:
    if not isinstance(word_ngram_max, int) or isinstance(word_ngram_max, bool) or word_ngram_max < 1:
        raise ValueError("word_ngram_max must be a positive integer")
    if (not isinstance(char_ngram_min, int) or isinstance(char_ngram_min, bool)
        or not isinstance(char_ngram_max, int) or isinstance(char_ngram_max, bool)
        or char_ngram_min < 1 or char_ngram_max < char_ngram_min):
        raise ValueError("invalid character n-gram range")
    if not isinstance(skip_distance, int) or isinstance(skip_distance, bool) or skip_distance < 0:
        raise ValueError("skip_distance must be a non-negative integer")
    normalized = normalize_text(text)
    tokens = _WORD_RE.findall(normalized)
    features: Counter[str] = Counter()
    for size in range(1, min(word_ngram_max, len(tokens)) + 1):
        for start in range(len(tokens) - size + 1):
            gram = tokens[start:start + size]
            features["w:" + " ".join(gram)] += 1
    for gap in range(1, skip_distance + 1):
        for start in range(max(0, len(tokens) - gap - 1)):
            features["skip:" + tokens[start] + " … " + tokens[start + gap + 1]] += 1
    for index, token in enumerate(tokens):
        if token in _NEGATIONS:
            for distance, following in enumerate(tokens[index + 1:index + 4], start=1):
                features[f"neg{distance}:" + token + " " + following] += 2.0 / distance
                if distance == 1:
                    features["neg:" + token + " " + following] += 2.0
    padded = "^" + normalized + "$"
    for size in range(char_ngram_min, char_ngram_max + 1):
        for start in range(max(0, len(padded) - size + 1)):
            features["c:" + padded[start:start + size]] += 1
    scripts = set()
    for char in normalized:
        name = unicodedata.name(char, "")
        if "DEVANAGARI" in name:
            scripts.add("hi")
        elif "LATIN" in name:
            scripts.add("en")
    for script in scripts:
        features["script:" + script] += 1
    return features

def fit_feature_idf(texts: list[str]) -> dict[str, float]:
    if not isinstance(texts, list) or not texts:
        raise ValueError("texts must be a non-empty list")
    document_frequency: Counter[str] = Counter()
    for text in texts:
        document_frequency.update(extract_features(text).keys())
    total = len(texts)
    return {feature: math.log((1 + total) / (1 + count)) + 1.0
            for feature, count in sorted(document_frequency.items())}

def hashed_feature_vector(text: str, size: int, *, word_weight: float = 1.0,
                          char_weight: float = 0.5, script_weight: float = 0.25,
                          idf_weights: dict[str, float] | None = None) -> torch.Tensor:
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("feature vector size must be a positive integer")
    weights = (word_weight, char_weight, script_weight)
    if any(not isinstance(w, (int, float)) or isinstance(w, bool) or not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("feature weights must be finite and non-negative")
    if idf_weights is not None and (not isinstance(idf_weights, dict) or any(
        not isinstance(k, str) or not isinstance(v, (int, float)) or isinstance(v, bool)
        or not math.isfinite(v) or v < 0 for k, v in idf_weights.items()
    )):
        raise ValueError("idf_weights must map feature strings to finite non-negative numbers")
    vector = torch.zeros(size, dtype=torch.float32)
    for feature, count in extract_features(text).items():
        if feature.startswith("w:") or feature.startswith("skip:") or feature.startswith("neg"):
            weight = float(word_weight)
        elif feature.startswith("script:"):
            weight = float(script_weight)
        else:
            weight = float(char_weight)
        idf = 1.0 if idf_weights is None else float(idf_weights.get(feature, 1.0))
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        vector[value % size] += (1.0 if (value >> 8) & 1 else -1.0) * count * weight * idf
    norm = torch.linalg.vector_norm(vector)
    return F.normalize(vector, dim=0) if norm > 0 else vector

def explain_feature_overlap(left: str, right: str, *, limit: int = 12) -> dict[str, object]:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a positive integer")
    a, b = extract_features(left), extract_features(right)
    shared = sorted(set(a) & set(b), key=lambda key: (
        0 if key.startswith(("w:", "skip:", "neg")) else 1,
        -min(a[key], b[key]), key
    ))
    return {"shared_features": shared[:limit], "shared_count": len(shared),
            "left_only_count": len(set(a) - set(b)),
            "right_only_count": len(set(b) - set(a))}

def feature_collision_report(texts: list[str], size: int) -> dict[str, int]:
    if not isinstance(texts, list) or not texts:
        raise ValueError("texts must be a non-empty list")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("size must be a positive integer")
    buckets: dict[int, set[str]] = {}
    for text in texts:
        for feature in extract_features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            buckets.setdefault(int.from_bytes(digest, "little") % size, set()).add(feature)
    return {"occupied_buckets": len(buckets),
            "collision_buckets": sum(len(v) > 1 for v in buckets.values()),
            "distinct_features": sum(len(v) for v in buckets.values()),
            "excess_collisions": sum(max(0, len(v) - 1) for v in buckets.values())}

def feature_report(text: str) -> dict[str, int]:
    features = extract_features(text)
    return {"total_features": len(features),
            "word_features": sum(key.startswith(("w:", "skip:", "neg")) for key in features),
            "character_features": sum(key.startswith("c:") for key in features),
            "script_features": sum(key.startswith("script:") for key in features)}

__all__ = ["normalize_text", "extract_features", "hashed_feature_vector", "feature_report",
           "fit_feature_idf", "explain_feature_overlap", "feature_collision_report"]
