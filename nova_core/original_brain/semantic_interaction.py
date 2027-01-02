"""Pairwise interaction model for semantic matching.

The model learns from approved Hindi/English pair labels and combines
lexical, character, ordering, negation, numeric and script interaction signals.
It is an experimental reranker, not a pretrained language model.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .semantic_memory import SemanticPair


_WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_NUMBERS = re.compile(r"\d+(?:[.,]\d+)?")
_NEGATIONS = {"not", "no", "never", "without", "don't", "doesn't", "didn't",
              "नहीं", "नही", "मत", "बिना"}
_STOP = {"the", "a", "an", "is", "are", "was", "were", "to", "of", "in",
         "का", "की", "के", "है", "हैं", "को", "में", "से"}


def _normalise(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("pair text must be a non-empty string")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _tokens(text: str) -> list[str]:
    return _WORDS.findall(_normalise(text))


def _set_similarity(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _ngrams(text: str, n: int = 3) -> set[str]:
    value = " " + _normalise(text) + " "
    return {value[index:index + n] for index in range(max(0, len(value) - n + 1))}


def _lcs_ratio(left: Sequence[str], right: Sequence[str]) -> float:
    if not left or not right:
        return 0.0
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, 1):
            current.append(previous[index - 1] + 1 if token == other
                           else max(previous[index], current[-1]))
        previous = current
    return previous[-1] / max(len(left), len(right))


def pair_interaction_features(left: str, right: str) -> tuple[float, ...]:
    """Return 20 bounded, deterministic cross-text interaction features."""
    a, b = _normalise(left), _normalise(right)
    ta, tb = _tokens(a), _tokens(b)
    sa, sb = set(ta), set(tb)
    content_a, content_b = sa - _STOP, sb - _STOP
    ga, gb = set(zip(ta, ta[1:])), set(zip(tb, tb[1:]))
    ca, cb = _ngrams(a), _ngrams(b)
    na, nb = set(_NUMBERS.findall(a)), set(_NUMBERS.findall(b))
    neg_a, neg_b = bool(sa & _NEGATIONS) or any(x in a for x in ("नहीं", "नही", "मत", "बिना")), bool(sb & _NEGATIONS) or any(x in b for x in ("नहीं", "नही", "मत", "बिना"))
    scripts_a = {"dev" if "DEVANAGARI" in unicodedata.name(ch, "") else "lat"
                 for ch in a if ch.isalpha() and ("DEVANAGARI" in unicodedata.name(ch, "") or "LATIN" in unicodedata.name(ch, ""))}
    scripts_b = {"dev" if "DEVANAGARI" in unicodedata.name(ch, "") else "lat"
                 for ch in b if ch.isalpha() and ("DEVANAGARI" in unicodedata.name(ch, "") or "LATIN" in unicodedata.name(ch, ""))}
    intersection = len(sa & sb)
    denominator = max(len(sa), len(sb), 1)
    prefix = 0
    for x, y in zip(ta, tb):
        if x != y: break
        prefix += 1
    suffix = 0
    for x, y in zip(reversed(ta), reversed(tb)):
        if x != y: break
        suffix += 1
    # 1-20: overlap, coverage, order, character, structure and contradiction cues.
    values = (
        _set_similarity(sa, sb),                                      # 1 token Jaccard
        intersection / max(len(sa), 1),                               # 2 left coverage
        intersection / max(len(sb), 1),                               # 3 right coverage
        2 * intersection / max(len(sa) + len(sb), 1),                 # 4 token Dice
        _set_similarity(content_a, content_b),                        # 5 content-word Jaccard
        _set_similarity(ga, gb),                                      # 6 ordered bigram overlap
        _lcs_ratio(ta, tb),                                           # 7 token order alignment
        min(prefix / max(len(ta), 1), 1.0),                           # 8 common prefix
        min(suffix / max(len(tb), 1), 1.0),                           # 9 common suffix
        _set_similarity(ca, cb),                                      # 10 character trigram overlap
        min(len(ta), len(tb)) / max(len(ta), len(tb), 1),             # 11 length ratio
        min(len(a), len(b)) / max(len(a), len(b), 1),                 # 12 character length ratio
        float(neg_a == neg_b),                                        # 13 negation agreement
        float(neg_a != neg_b),                                        # 14 negation conflict
        _set_similarity(na, nb),                                      # 15 numeric agreement
        float(bool(na) == bool(nb)),                                  # 16 number presence agreement
        _set_similarity(scripts_a, scripts_b),                        # 17 script overlap
        float(("?" in a or "?" in b) and ("?" in a) == ("?" in b)),   # 18 question form agreement
        float(("!" in a) == ("!" in b)),                              # 19 emphasis agreement
        float(bool(sa) and bool(sb) and (sa <= sb or sb <= sa)),      # 20 containment
    )
    return tuple(float(max(0.0, min(1.0, value))) for value in values)


@dataclass(frozen=True)
class PairInteractionConfig:
    hidden_dim: int = 32
    epochs: int = 40
    batch_size: int = 32
    learning_rate: float = 0.003
    weight_decay: float = 0.01
    patience: int = 6
    min_delta: float = 1e-5
    seed: int = 29

    def __post_init__(self) -> None:
        for name in ("hidden_dim", "epochs", "batch_size", "patience", "seed"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
        if min(self.hidden_dim, self.epochs, self.batch_size) < 1 or self.patience < 0:
            raise ValueError("invalid pair-interaction training dimensions")
        for name in ("learning_rate", "weight_decay", "min_delta"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.min_delta < 0:
            raise ValueError("invalid pair-interaction optimization settings")


class _PairNetwork(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(20, hidden_dim), nn.GELU(),
                                    nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values).squeeze(-1)


class PairInteractionModel:
    """Approved-label-trained pair classifier with held-out early stopping."""
    FORMAT_VERSION = 1

    def __init__(self, config: PairInteractionConfig | None = None):
        self.config = config or PairInteractionConfig()
        self.model = _PairNetwork(self.config.hidden_dim)
        self.is_trained = False
        self.training_report: dict[str, object] | None = None

    @staticmethod
    def _matrix(rows: Sequence[SemanticPair]) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor([pair_interaction_features(row.left, row.right) for row in rows], dtype=torch.float32)
        y = torch.tensor([1.0 if row.related else 0.0 for row in rows], dtype=torch.float32)
        return x, y

    def fit(self, pairs: Iterable[SemanticPair], *,
            validation_pairs: Iterable[SemanticPair] | None = None) -> list[float]:
        rows = list(pairs)
        validation = list(validation_pairs) if validation_pairs is not None else []
        if not rows or any(not isinstance(row, SemanticPair) for row in rows):
            raise ValueError("training requires non-empty SemanticPair records")
        if any(not row.approved for row in rows):
            raise ValueError("unapproved semantic pairs cannot be trained")
        if {row.related for row in rows} != {True, False}:
            raise ValueError("training requires positive and negative pairs")
        if any(not isinstance(row, SemanticPair) or not row.approved for row in validation):
            raise ValueError("validation pairs must be approved SemanticPair records")
        if validation and {row.related for row in validation} != {True, False}:
            raise ValueError("validation requires positive and negative pairs")
        canon = lambda value: unicodedata.normalize("NFKC", value).casefold().strip()
        train_texts = {canon(t) for row in rows for t in (row.left, row.right)}
        val_texts = {canon(t) for row in validation for t in (row.left, row.right)}
        if train_texts & val_texts:
            raise ValueError("training and validation text overlap")
        x, y = self._matrix(rows)
        val = self._matrix(validation) if validation else None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            candidate = _PairNetwork(self.config.hidden_dim)
            optimizer = torch.optim.AdamW(candidate.parameters(), lr=self.config.learning_rate,
                                          weight_decay=self.config.weight_decay)
            rng = torch.Generator().manual_seed(self.config.seed)
            best, best_state, stale = float("inf"), None, 0
            history, val_history = [], []
            for _ in range(self.config.epochs):
                candidate.train()
                order = torch.randperm(len(rows), generator=rng)
                epoch_loss = 0.0
                for start in range(0, len(rows), self.config.batch_size):
                    idx = order[start:start + self.config.batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    logits = candidate(x[idx])
                    loss = F.binary_cross_entropy_with_logits(logits, y[idx])
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite pair-interaction loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1.0)
                    optimizer.step()
                    if any(not torch.isfinite(p).all() for p in candidate.parameters()):
                        raise RuntimeError("non-finite pair-interaction parameters")
                    epoch_loss += float(loss.detach()) * len(idx)
                history.append(epoch_loss / len(rows))
                candidate.eval()
                with torch.no_grad():
                    score = (float(F.binary_cross_entropy_with_logits(candidate(val[0]), val[1]))
                             if val is not None else history[-1])
                if val is not None:
                    val_history.append(score)
                if best - score > self.config.min_delta:
                    best, stale = score, 0
                    best_state = {k: v.detach().clone() for k, v in candidate.state_dict().items()}
                else:
                    stale += 1
                if self.config.patience and stale >= self.config.patience:
                    break
            if best_state is None:
                raise RuntimeError("pair-interaction training produced no checkpoint")
            candidate.load_state_dict(best_state, strict=True)
        self.model, self.is_trained = candidate.eval(), True
        self.training_report = {"training_pairs": len(rows), "validation_pairs": len(validation),
                                "epochs_completed": len(history), "training_losses": history,
                                "validation_losses": val_history, "best_loss": best,
                                "selection_metric": "validation_loss" if val else "training_loss"}
        return history

    def predict_proba(self, left: str, right: str) -> float:
        if not self.is_trained:
            raise RuntimeError("pair-interaction model must be trained first")
        values = torch.tensor([pair_interaction_features(left, right)], dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            return float(torch.sigmoid(self.model(values))[0])

    def rank(self, query: str, candidates: Sequence[str], *, limit: int = 5) -> list[tuple[int, float]]:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
            raise TypeError("candidates must be a sequence")
        scores = [(index, self.predict_proba(query, value)) for index, value in enumerate(candidates)]
        return sorted(scores, key=lambda item: (-item[1], item[0]))[:limit]

    def evaluate(self, pairs: Sequence[SemanticPair], *, threshold: float = 0.5) -> dict[str, float | int]:
        if not self.is_trained:
            raise RuntimeError("pair-interaction model must be trained first")
        if not isinstance(pairs, Sequence) or not pairs or any(not isinstance(row, SemanticPair) for row in pairs):
            raise ValueError("evaluation requires non-empty SemanticPair records")
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between zero and one")
        tp = tn = fp = fn = 0
        for row in pairs:
            predicted = self.predict_proba(row.left, row.right) >= threshold
            if row.related and predicted: tp += 1
            elif row.related: fn += 1
            elif predicted: fp += 1
            else: tn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        return {"count": len(pairs), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
                "accuracy": (tp + tn) / len(pairs), "precision": precision, "recall": recall,
                "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}

    def fingerprint(self) -> str:
        digest = hashlib.sha256(repr(self.config).encode())
        for name, value in sorted(self.model.state_dict().items()):
            digest.update(name.encode())
            digest.update(bytes(value.detach().cpu().contiguous().view(torch.uint8).flatten().tolist()))
        return digest.hexdigest()

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": self.FORMAT_VERSION,
                   "config": {name: getattr(self.config, name) for name in self.config.__dataclass_fields__},
                   "state_dict": self.model.state_dict(), "is_trained": self.is_trained,
                   "training_report": self.training_report, "fingerprint": self.fingerprint()}
        fd, temporary = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
        os.close(fd)
        try:
            torch.save(payload, temporary)
            verified = torch.load(temporary, map_location="cpu", weights_only=True)
            if verified.get("fingerprint") != self.fingerprint():
                raise ValueError("pair-interaction checkpoint verification failed")
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path: str | Path) -> "PairInteractionModel":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported pair-interaction checkpoint format")
        result = cls(PairInteractionConfig(**payload["config"]))
        try:
            result.model.load_state_dict(payload["state_dict"], strict=True)
        except (RuntimeError, TypeError) as exc:
            raise ValueError("invalid pair-interaction checkpoint weights") from exc
        if not isinstance(payload.get("is_trained"), bool):
            raise ValueError("invalid pair-interaction trained flag")
        result.is_trained = payload["is_trained"]
        result.training_report = payload.get("training_report")
        if payload.get("fingerprint") != result.fingerprint():
            raise ValueError("pair-interaction checkpoint checksum mismatch")
        result.model.eval()
        return result


__all__ = ["PairInteractionConfig", "PairInteractionModel", "pair_interaction_features"]
