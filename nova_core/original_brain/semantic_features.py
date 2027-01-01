"""Deterministic multilingual lexical/subword feature hashing for semantic experiments."""
from __future__ import annotations
import hashlib
import math
import re
import unicodedata
from collections import Counter
import torch
from torch.nn import functional as F

_WORD_RE = re.compile(r"[^\\W_]+(?:['’][^\\W_]+)?|[^\\w\\s]", re.UNICODE)
_NEGATIONS = {"not", "no", "never", "without", "n't", "नहीं", "नही", "मत", "बिना"}

def normalize_text(text: str) -> str:
    """Canonicalise Unicode and whitespace without dropping meaningful symbols."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

def extract_features(text: str, *, word_ngram_max: int = 2,
                     char_ngram_min: int = 2, char_ngram_max: int = 5) -> Counter[str]:
    """Extract word, local-order, character and negation-aware features."""
    if not isinstance(word_ngram_max, int) or isinstance(word_ngram_max, bool) or word_ngram_max < 1:
        raise ValueError("word_ngram_max must be a positive integer")
    if (not isinstance(char_ngram_min, int) or isinstance(char_ngram_min, bool)
        or not isinstance(char_ngram_max, int) or isinstance(char_ngram_max, bool)
        or char_ngram_min < 1 or char_ngram_max < char_ngram_min):
        raise ValueError("invalid character n-gram range")
    normalized = normalize_text(text)
    tokens = _WORD_RE.findall(normalized)
    features: Counter[str] = Counter()
    for size in range(1, min(word_ngram_max, len(tokens)) + 1):
        for start in range(len(tokens) - size + 1):
            gram = tokens[start:start + size]
            features["w:" + " ".join(gram)] += 1
            if size == 2 and gram[0] in _NEGATIONS:
                features["neg:" + " ".join(gram)] += 2
    padded = "^" + normalized + "$"
    for size in range(char_ngram_min, char_ngram_max + 1):
        for start in range(max(0, len(padded) - size + 1)):
            features["c:" + padded[start:start + size]] += 1
    # Script markers preserve a small amount of Hindi/English script identity.
    scripts = set()
    for char in normalized:
        if "DEVANAGARI" in unicodedata.name(char, ""):
            scripts.add("hi")
        elif "LATIN" in unicodedata.name(char, ""):
            scripts.add("en")
    for script in scripts:
        features["script:" + script] += 1
    return features

def hashed_feature_vector(text: str, size: int, *, word_weight: float = 1.0,
                          char_weight: float = 0.5, script_weight: float = 0.25) -> torch.Tensor:
    """Map features into a stable signed hash vector and L2-normalise it."""
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("feature vector size must be a positive integer")
    weights = (word_weight, char_weight, script_weight)
    if any(not isinstance(w, (int, float)) or isinstance(w, bool) or not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("feature weights must be finite and non-negative")
    vector = torch.zeros(size, dtype=torch.float32)
    for feature, count in extract_features(text).items():
        if feature.startswith("w:") or feature.startswith("neg:"):
            weight = float(word_weight)
        elif feature.startswith("script:"):
            weight = float(script_weight)
        else:
            weight = float(char_weight)
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        vector[value % size] += (1.0 if (value >> 8) & 1 else -1.0) * count * weight
    norm = torch.linalg.vector_norm(vector)
    return F.normalize(vector, dim=0) if norm > 0 else vector

def feature_report(text: str) -> dict[str, int]:
    """Return safe, deterministic counts for inspecting feature extraction."""
    features = extract_features(text)
    return {
        "total_features": len(features),
        "word_features": sum(key.startswith(("w:", "neg:")) for key in features),
        "character_features": sum(key.startswith("c:") for key in features),
        "script_features": sum(key.startswith("script:") for key in features),
    }

__all__ = ["normalize_text", "extract_features", "hashed_feature_vector", "feature_report"]
