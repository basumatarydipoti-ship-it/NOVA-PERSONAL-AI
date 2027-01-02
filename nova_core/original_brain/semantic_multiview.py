"""Experimental multi-view semantic encoder for Hindi/English text.

Three independently hashed views (lexical, character and structural) are
projected into a shared space and combined with learned view weights. This is
a small trainable research encoder, not a pretrained language model.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
import tempfile
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .semantic_memory import SemanticPair


_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?|[^\w\s]", re.UNICODE)
_NEGATIONS = {"not", "no", "never", "without", "n't", "नहीं", "नही", "मत", "बिना"}
_CONTRAST = {"but", "however", "although", "लेकिन", "मगर", "परन्तु"}
_QUESTION = {"what", "why", "how", "when", "where", "who", "which", "क्या", "क्यों", "कैसे", "कब", "कहाँ", "कौन"}


def _normalise(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _script(char: str) -> str:
    name = unicodedata.name(char, "")
    if "DEVANAGARI" in name:
        return "dev"
    if "LATIN" in name:
        return "lat"
    if char.isdigit():
        return "digit"
    return "other"


def _tokenize(text: str) -> list[str]:
    """Tokenize Unicode letters/numbers while keeping combining marks attached.

    Python's standard-library word class omits many Unicode combining marks,
    including Devanagari vowel signs. Keeping marks with their base character
    prevents Hindi words from being split into fragments.
    """
    tokens: list[str] = []
    current: list[str] = []
    chars = list(text)
    for index, char in enumerate(chars):
        category = unicodedata.category(char)
        if category[0] in {"L", "N"}:
            current.append(char)
        elif category[0] == "M" and current:
            current.append(char)
        elif char in {"'", "’"} and current and index + 1 < len(chars) and unicodedata.category(chars[index + 1])[0] in {"L", "N"}:
            current.append(char)
        else:
            if current:
                tokens.append("".join(current))
                current = []
            if not char.isspace() and category[0] in {"P", "S"}:
                tokens.append(char)
    if current:
        tokens.append("".join(current))
    return tokens


def extract_multiview_features(text: str) -> dict[str, tuple[str, ...]]:
    """Extract lexical, character and structural features without external models."""
    normalized = _normalise(text)
    tokens = _tokenize(normalized)
    lexical: list[str] = []
    for token in tokens:
        if re.search(r"[^\W_]", token, re.UNICODE):
            lexical.append("u:" + token)
    lexical.extend("b:" + " ".join(tokens[i:i + 2]) for i in range(len(tokens) - 1))
    lexical.extend("t:" + " ".join(tokens[i:i + 3]) for i in range(len(tokens) - 2))
    for i, token in enumerate(tokens):
        if token in _NEGATIONS:
            for distance, following in enumerate(tokens[i + 1:i + 4], 1):
                lexical.append(f"neg{distance}:{token}:{following}")
        if token in _CONTRAST:
            lexical.append("contrast:" + token)
        if token in _QUESTION:
            lexical.append("question:" + token)

    padded = "^" + normalized + "$"
    character: list[str] = []
    for size in (2, 3, 4, 5):
        character.extend(f"c{size}:" + padded[i:i + size] for i in range(max(0, len(padded) - size + 1)))
    for token in tokens:
        if re.search(r"[^\W_]", token, re.UNICODE):
            for size in (2, 3, 4):
                character.extend(f"sub{size}:" + token[i:i + size] for i in range(max(0, len(token) - size + 1)))

    structural: list[str] = []
    structural.extend((f"length:{min(len(tokens) // 5, 10)}",
                       f"chars:{min(len(normalized) // 20, 10)}",
                       f"sentences:{min(max(1, len(re.findall(r'[.!?।]+', normalized))), 8)}",
                       f"questions:{int('?' in normalized or 'क्या' in normalized)}",
                       f"exclamation:{int('!' in normalized)}",
                       f"has_number:{int(any(ch.isdigit() for ch in normalized))}",
                       f"has_url:{int('http://' in normalized or 'https://' in normalized)}",
                       f"has_email:{int(bool(re.search(r'[^\s@]+@[^\s@]+', normalized)))}"))
    scripts = {_script(char) for char in normalized if char.isalpha()}
    for script in sorted(scripts):
        structural.append("script:" + script)
    if len(scripts) > 1:
        structural.append("code_switch:mixed")
    else:
        structural.append("code_switch:single")
    for index, token in enumerate(tokens):
        if token in _NEGATIONS:
            structural.append("negation_present")
            structural.append(f"negation_position:{min(index, 5)}")
        if token in _CONTRAST:
            structural.append("contrast_present")
        if token in _QUESTION:
            structural.append("question_word_present")
    if tokens:
        structural.extend((f"first:{tokens[0]}", f"last:{tokens[-1]}"))
    structural.extend(f"position:{min(index * 5 // max(len(tokens), 1), 4)}:{token}"
                      for index, token in enumerate(tokens) if index < 40 and re.search(r"[^\W_]", token, re.UNICODE))
    return {"lexical": tuple(lexical), "character": tuple(character), "structural": tuple(structural)}


def _hash_view(features: Sequence[str], size: int) -> torch.Tensor:
    vector = torch.zeros(size, dtype=torch.float32)
    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16, person=b"NOVA-MULTIVIEW").digest()
        index = int.from_bytes(digest[:8], "little") % size
        sign = 1.0 if digest[8] & 1 else -1.0
        vector[index] += sign
    return F.normalize(vector, dim=0) if torch.linalg.vector_norm(vector) > 0 else vector


def multiview_vector(text: str, size: int = 1024) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(size, int) or isinstance(size, bool) or size < 8:
        raise ValueError("view size must be an integer of at least 8")
    features = extract_multiview_features(text)
    return tuple(_hash_view(features[name], size) for name in ("lexical", "character", "structural"))


@dataclass(frozen=True)
class MultiViewConfig:
    view_dim: int = 1024
    embedding_dim: int = 96
    hidden_dim: int = 128
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 0.003
    weight_decay: float = 0.01
    margin: float = 0.25
    seed: int = 23
    patience: int = 5
    min_delta: float = 1e-5
    max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        for name in ("view_dim", "embedding_dim", "hidden_dim", "epochs", "batch_size", "seed", "patience"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
        if min(self.view_dim, self.embedding_dim, self.hidden_dim, self.epochs, self.batch_size) < 1 or self.view_dim < 8 or self.patience < 0:
            raise ValueError("invalid multi-view dimensions or training limits")
        for name in ("learning_rate", "weight_decay", "margin", "min_delta", "max_grad_norm"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0 or self.weight_decay < 0 or not 0 <= self.margin <= 2 or self.min_delta < 0 or self.max_grad_norm <= 0:
            raise ValueError("invalid multi-view optimization settings")


class _MultiViewNetwork(nn.Module):
    def __init__(self, config: MultiViewConfig):
        super().__init__()
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Linear(config.view_dim, config.hidden_dim), nn.GELU(),
                          nn.Linear(config.hidden_dim, config.embedding_dim))
            for _ in range(3)
        ])
        self.view_logits = nn.Parameter(torch.zeros(3))

    def forward(self, views: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        encoded = [F.normalize(layer(view), dim=-1) for layer, view in zip(self.projections, views)]
        weights = torch.softmax(self.view_logits, dim=0)
        combined = sum(weight * vector for weight, vector in zip(weights, encoded))
        return F.normalize(combined, dim=-1)


class MultiViewSemanticEncoder:
    """Trainable three-view encoder with transactional fit and validation selection."""
    FORMAT_VERSION = 1

    def __init__(self, config: MultiViewConfig | None = None):
        self.config = config or MultiViewConfig()
        self.model = _MultiViewNetwork(self.config)
        self.is_trained = False
        self.last_training_report: dict[str, object] | None = None

    def encode(self, text: str) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            return self.model(tuple(view.unsqueeze(0) for view in multiview_vector(text, self.config.view_dim)))[0]

    def similarity(self, left: str, right: str) -> float:
        return float(torch.dot(self.encode(left), self.encode(right)).clamp(-1, 1))

    def encode_many(self, texts: Sequence[str]) -> torch.Tensor:
        """Encode a sequence in one model call while preserving input order."""
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence) or not texts:
            raise ValueError("texts must be a non-empty sequence")
        views = [multiview_vector(text, self.config.view_dim) for text in texts]
        batched = tuple(torch.stack([row[index] for row in views]) for index in range(3))
        self.model.eval()
        with torch.no_grad():
            return self.model(batched)

    def rank(self, query: str, candidates: Sequence[str], *, limit: int = 5) -> list[tuple[int, float]]:
        """Rank candidate strings by cosine similarity with stable index tie-breaking."""
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
            raise TypeError("candidates must be a sequence")
        if not candidates:
            return []
        query_vector = self.encode(query)
        matrix = self.encode_many(candidates)
        scores = torch.mv(matrix, query_vector).clamp(-1, 1).tolist()
        return sorted(enumerate(float(score) for score in scores),
                      key=lambda item: (-item[1], item[0]))[:limit]

    def evaluate_triplets(self, triplets: Sequence[tuple[str, str, str]], *, margin: float = 0.0) -> dict[str, float | int]:
        """Evaluate whether each anchor is closer to its positive than its negative."""
        if not self.is_trained:
            raise RuntimeError("encoder must be trained before evaluation")
        if isinstance(triplets, (str, bytes)) or not isinstance(triplets, Sequence) or not triplets:
            raise ValueError("triplets must be a non-empty sequence")
        if not isinstance(margin, (int, float)) or isinstance(margin, bool) or not math.isfinite(margin) or not 0 <= margin <= 2:
            raise ValueError("margin must be finite and between zero and two")
        if any(not isinstance(row, (tuple, list)) or len(row) != 3 or
               any(not isinstance(value, str) or not value.strip() for value in row) for row in triplets):
            raise ValueError("each triplet must contain three non-empty strings")
        anchors = self.encode_many([row[0] for row in triplets])
        positives = self.encode_many([row[1] for row in triplets])
        negatives = self.encode_many([row[2] for row in triplets])
        positive_scores = (anchors * positives).sum(dim=-1)
        negative_scores = (anchors * negatives).sum(dim=-1)
        differences = positive_scores - negative_scores
        correct = int((differences > 0).sum())
        ties = int((differences == 0).sum())
        violations = int((differences < margin).sum())
        count = len(triplets)
        return {"count": count, "accuracy": correct / count, "ties": ties,
                "mean_positive_similarity": float(positive_scores.mean()),
                "mean_negative_similarity": float(negative_scores.mean()),
                "mean_margin": float(differences.mean()),
                "margin_violation_rate": violations / count}

    def view_weights(self) -> dict[str, float]:
        weights = torch.softmax(self.model.view_logits.detach(), dim=0).tolist()
        return dict(zip(("lexical", "character", "structural"), (float(value) for value in weights)))

    def fit(self, pairs: Iterable[SemanticPair], *,
            validation_pairs: Iterable[SemanticPair] | None = None) -> list[float]:
        rows = list(pairs)
        validation = list(validation_pairs) if validation_pairs is not None else []
        if not rows or any(not isinstance(row, SemanticPair) for row in rows):
            raise ValueError("training requires non-empty SemanticPair records")
        if any(not row.approved for row in rows):
            raise ValueError("unapproved semantic pairs cannot be trained")
        if not any(row.related for row in rows) or not any(not row.related for row in rows):
            raise ValueError("training requires positive and negative pairs")
        if any(not isinstance(row, SemanticPair) or not row.approved for row in validation):
            raise ValueError("validation pairs must be approved SemanticPair records")
        if validation and (not any(row.related for row in validation) or not any(not row.related for row in validation)):
            raise ValueError("validation requires positive and negative pairs")
        canonical = lambda value: unicodedata.normalize("NFKC", value).casefold().strip()
        train_texts = {canonical(text) for row in rows for text in (row.left, row.right)}
        validation_texts = {canonical(text) for row in validation for text in (row.left, row.right)}
        if train_texts & validation_texts:
            raise ValueError("training and validation text overlap")

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            candidate = _MultiViewNetwork(self.config)
            def batch(records: Sequence[SemanticPair]) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], torch.Tensor]:
                left_views = [[], [], []]
                right_views = [[], [], []]
                for row in records:
                    lv, rv = multiview_vector(row.left, self.config.view_dim), multiview_vector(row.right, self.config.view_dim)
                    for index in range(3):
                        left_views[index].append(lv[index])
                        right_views[index].append(rv[index])
                return (tuple(torch.stack(items) for items in left_views),
                        tuple(torch.stack(items) for items in right_views),
                        torch.tensor([1.0 if row.related else -1.0 for row in records]))
            left, right, labels = batch(rows)
            val = batch(validation) if validation else None
            optimizer = torch.optim.AdamW(candidate.parameters(), lr=self.config.learning_rate,
                                          weight_decay=self.config.weight_decay)
            rng = torch.Generator(device="cpu").manual_seed(self.config.seed)
            best_loss = float("inf")
            best_state = None
            stale = 0
            history: list[float] = []
            validation_history: list[float] = []
            for _ in range(self.config.epochs):
                candidate.train()
                permutation = torch.randperm(len(rows), generator=rng)
                epoch_total = 0.0
                for offset in range(0, len(rows), self.config.batch_size):
                    indices = permutation[offset:offset + self.config.batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    lvec = candidate(tuple(view[indices] for view in left))
                    rvec = candidate(tuple(view[indices] for view in right))
                    batch_labels = labels[indices]
                    losses = F.cosine_embedding_loss(lvec, rvec, batch_labels,
                                                     margin=self.config.margin, reduction="none")
                    classes = [losses[batch_labels == label].mean()
                               for label in (1.0, -1.0) if bool((batch_labels == label).any())]
                    loss = torch.stack(classes).mean()
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite multi-view training loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(candidate.parameters(), self.config.max_grad_norm)
                    optimizer.step()
                    if any(not torch.isfinite(parameter).all() for parameter in candidate.parameters()):
                        raise RuntimeError("non-finite multi-view model parameters")
                    epoch_total += float(loss.detach()) * len(indices)
                train_loss = epoch_total / len(rows)
                history.append(train_loss)
                selection_loss = train_loss
                if val is not None:
                    candidate.eval()
                    with torch.no_grad():
                        selection_loss = float(F.cosine_embedding_loss(
                            candidate(val[0]), candidate(val[1]), val[2], margin=self.config.margin))
                    validation_history.append(selection_loss)
                if best_loss - selection_loss > self.config.min_delta:
                    best_loss = selection_loss
                    best_state = {key: value.detach().clone() for key, value in candidate.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                if self.config.patience and stale >= self.config.patience:
                    break
            if best_state is None:
                raise RuntimeError("multi-view training did not produce a valid checkpoint")
            candidate.load_state_dict(best_state, strict=True)
        candidate.eval()
        self.model = candidate
        self.is_trained = True
        self.last_training_report = {
            "training_pairs": len(rows), "validation_pairs": len(validation),
            "epochs_completed": len(history), "training_losses": history,
            "validation_losses": validation_history, "best_selection_loss": best_loss,
            "selection_metric": "validation_loss" if validation else "training_loss",
            "view_weights": self.view_weights(), "early_stopped": len(history) < self.config.epochs,
        }
        return history

    def evaluate_pairs(self, pairs: Sequence[SemanticPair], *, threshold: float = 0.0) -> dict[str, float | int]:
        if not self.is_trained:
            raise RuntimeError("encoder must be trained before evaluation")
        if not isinstance(pairs, Sequence) or not pairs or any(not isinstance(row, SemanticPair) for row in pairs):
            raise ValueError("evaluation requires non-empty SemanticPair records")
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not math.isfinite(threshold) or not -1 <= threshold <= 1:
            raise ValueError("threshold must be finite and between -1 and 1")
        tp = tn = fp = fn = 0
        positive_scores: list[float] = []
        negative_scores: list[float] = []
        for row in pairs:
            score = self.similarity(row.left, row.right)
            prediction = score >= threshold
            if row.related:
                positive_scores.append(score)
                if prediction: tp += 1
                else: fn += 1
            else:
                negative_scores.append(score)
                if prediction: fp += 1
                else: tn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"count": len(pairs), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
                "accuracy": (tp + tn) / len(pairs), "precision": precision, "recall": recall, "f1": f1,
                "mean_positive_similarity": sum(positive_scores) / len(positive_scores) if positive_scores else 0.0,
                "mean_negative_similarity": sum(negative_scores) / len(negative_scores) if negative_scores else 0.0}

    def save(self, path: str | Path) -> None:
        """Atomically save a checksum-verified research checkpoint."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
        payload = {"format_version": self.FORMAT_VERSION, "config": {
            name: getattr(self.config, name) for name in self.config.__dataclass_fields__
        }, "state_dict": state, "is_trained": self.is_trained,
            "last_training_report": self.last_training_report,
            "fingerprint": self.fingerprint()}
        fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                         dir=str(destination.parent))
        os.close(fd)
        try:
            torch.save(payload, temporary)
            with open(temporary, "rb") as handle:
                os.fsync(handle.fileno())
            verified = torch.load(temporary, map_location="cpu", weights_only=True)
            if verified.get("fingerprint") != payload["fingerprint"]:
                raise ValueError("multi-view checkpoint verification failed")
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path: str | Path) -> "MultiViewSemanticEncoder":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported multi-view checkpoint format")
        if not isinstance(payload.get("config"), dict) or not isinstance(payload.get("state_dict"), dict):
            raise ValueError("invalid multi-view checkpoint payload")
        config = MultiViewConfig(**payload["config"])
        encoder = cls(config)
        try:
            encoder.model.load_state_dict(payload["state_dict"], strict=True)
        except (RuntimeError, TypeError) as exc:
            raise ValueError("invalid multi-view checkpoint weights") from exc
        if not isinstance(payload.get("is_trained"), bool):
            raise ValueError("invalid multi-view trained flag")
        report = payload.get("last_training_report")
        if report is not None and not isinstance(report, dict):
            raise ValueError("invalid multi-view training report")
        encoder.is_trained = payload["is_trained"]
        encoder.last_training_report = report
        if payload.get("fingerprint") != encoder.fingerprint():
            raise ValueError("multi-view checkpoint checksum mismatch")
        encoder.model.eval()
        return encoder

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(repr(self.config).encode("utf-8"))
        for name, tensor in sorted(self.model.state_dict().items()):
            digest.update(name.encode("utf-8"))
            digest.update(bytes(tensor.detach().cpu().contiguous().view(torch.uint8).flatten().tolist()))
        return digest.hexdigest()


__all__ = ["MultiViewConfig", "MultiViewSemanticEncoder", "extract_multiview_features", "multiview_vector"]
