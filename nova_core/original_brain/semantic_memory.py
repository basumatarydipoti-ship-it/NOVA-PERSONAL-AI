"""Experimental local trainable semantic-memory encoder for NOVA."""
from __future__ import annotations
from dataclasses import dataclass
import copy, hashlib, math, os, tempfile
from pathlib import Path
from typing import Iterable, Sequence
import torch
from torch import nn
from torch.nn import functional as F
from .semantic_features import hashed_feature_vector

@dataclass(frozen=True)
class SemanticPair:
    left: str
    right: str
    related: bool
    approved: bool
    source: str
    def __post_init__(self):
        if not isinstance(self.left,str) or not self.left.strip(): raise ValueError("left text must be non-empty")
        if not isinstance(self.right,str) or not self.right.strip(): raise ValueError("right text must be non-empty")
        if not isinstance(self.related,bool) or not isinstance(self.approved,bool): raise ValueError("labels must be booleans")
        if not isinstance(self.source,str) or not self.source.strip(): raise ValueError("pair provenance source is required")

@dataclass(frozen=True)
class SemanticTriplet:
    anchor: str
    positive: str
    negative: str
    approved: bool
    source: str

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip() for value in (self.anchor, self.positive, self.negative)):
            raise ValueError("triplet texts must be non-empty strings")
        if len({" ".join(value.casefold().split()) for value in (self.anchor, self.positive, self.negative)}) != 3:
            raise ValueError("anchor, positive and negative texts must be distinct")
        if not isinstance(self.approved, bool):
            raise ValueError("approved must be a boolean")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("triplet provenance source is required")

@dataclass(frozen=True)
class SemanticTrainingConfig:
    input_dim: int = 2048
    embedding_dim: int = 64
    epochs: int = 25
    learning_rate: float = 0.01
    margin: float = 0.35
    triplet_margin: float = 0.25
    seed: int = 17
    batch_size: int = 32
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 0
    min_delta: float = 1e-5
    validation_patience: int = 0
    validation_min_delta: float = 1e-5
    def __post_init__(self):
        integer_values = (self.input_dim, self.embedding_dim, self.epochs, self.seed, self.batch_size, self.early_stopping_patience, self.validation_patience)
        if any(not isinstance(value, int) or isinstance(value, bool) for value in integer_values):
            raise ValueError("semantic dimensions, epochs, seed and batch settings must be integers")
        if min(self.input_dim,self.embedding_dim,self.epochs,self.batch_size)<1 or self.embedding_dim>self.input_dim or self.early_stopping_patience<0 or self.validation_patience<0:
            raise ValueError("invalid encoder dimensions, epochs or batch settings")
        if not math.isfinite(self.learning_rate) or self.learning_rate<=0: raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.margin) or not 0<=self.margin<=2: raise ValueError("margin must be between zero and two")
        if not math.isfinite(self.triplet_margin) or not 0<=self.triplet_margin<=2: raise ValueError("triplet_margin must be finite and between zero and two")
        if not math.isfinite(self.weight_decay) or self.weight_decay<0: raise ValueError("weight_decay must be finite and non-negative")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm<=0: raise ValueError("max_grad_norm must be finite and positive")
        if not math.isfinite(self.min_delta) or self.min_delta<0: raise ValueError("min_delta must be finite and non-negative")
        if not math.isfinite(self.validation_min_delta) or self.validation_min_delta<0: raise ValueError("validation_min_delta must be finite and non-negative")

def _features(text: str, size: int) -> torch.Tensor:
    return hashed_feature_vector(text, size)

class _Encoder(nn.Module):
    def __init__(self, input_dim:int, embedding_dim:int):
        super().__init__(); self.projection=nn.Linear(input_dim,embedding_dim,bias=False)
    def forward(self,x): return F.normalize(self.projection(x),p=2,dim=-1)

class SemanticMemoryEncoder:
    """Small learned projection over deterministic local word/character features."""
    FORMAT_VERSION=3
    def __init__(self,config:SemanticTrainingConfig|None=None):
        self.config=config or SemanticTrainingConfig()
        self.model=_Encoder(self.config.input_dim,self.config.embedding_dim)
        self.is_trained = False
        self.last_training_report = None
    def encode(self,text:str)->torch.Tensor:
        if not isinstance(text,str) or not text.strip(): raise ValueError("text must be non-empty")
        self.model.eval()
        with torch.no_grad(): return self.model(_features(text,self.config.input_dim).unsqueeze(0))[0]
    def similarity(self,left:str,right:str)->float:
        return float(F.cosine_similarity(self.encode(left),self.encode(right),dim=0))
    def fit(self,pairs:Iterable[SemanticPair],*,validation_pairs:Iterable[SemanticPair]|None=None)->list[float]:
        rows=list(pairs)
        validation=list(validation_pairs) if validation_pairs is not None else []
        if any(not isinstance(p,SemanticPair) for p in rows): raise TypeError("pairs must be SemanticPair records")
        if any(not p.approved for p in rows): raise ValueError("unapproved semantic pairs cannot be trained")
        if not any(p.related for p in rows) or not any(not p.related for p in rows): raise ValueError("positive and negative pairs are both required")
        if any(not isinstance(p,SemanticPair) or not p.approved for p in validation): raise ValueError("validation pairs must be approved SemanticPair records")
        if validation and (not any(p.related for p in validation) or not any(not p.related for p in validation)): raise ValueError("validation pairs must contain positive and negative examples")
        train_texts={" ".join(value.casefold().split()) for p in rows for value in (p.left,p.right)}
        validation_texts={" ".join(value.casefold().split()) for p in validation for value in (p.left,p.right)}
        if train_texts & validation_texts: raise ValueError("training and validation text overlap")
        # Isolate deterministic initialization and shuffling from the caller's
        # global PyTorch random stream, and keep the old model until success.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            candidate=_Encoder(self.config.input_dim,self.config.embedding_dim)
            left=torch.stack([_features(p.left,self.config.input_dim) for p in rows])
            right=torch.stack([_features(p.right,self.config.input_dim) for p in rows])
            labels=torch.tensor([1.0 if p.related else -1.0 for p in rows])
            val_left=torch.stack([_features(p.left,self.config.input_dim) for p in validation]) if validation else None
            val_right=torch.stack([_features(p.right,self.config.input_dim) for p in validation]) if validation else None
            val_labels=torch.tensor([1.0 if p.related else -1.0 for p in validation]) if validation else None
            optimizer=torch.optim.AdamW(candidate.parameters(),lr=self.config.learning_rate,weight_decay=self.config.weight_decay)
            generator=torch.Generator(device="cpu").manual_seed(self.config.seed)
            history=[]; validation_history=[]; best_loss=float("inf"); best_state=None; stale_epochs=0; validation_best=float("inf"); validation_stale=0
            candidate.train()
            for _ in range(self.config.epochs):
                permutation=torch.randperm(len(rows),generator=generator)
                total_loss=0.0
                for offset in range(0,len(rows),self.config.batch_size):
                    indices=permutation[offset:offset+self.config.batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    batch_left=candidate(left[indices]); batch_right=candidate(right[indices]); batch_labels=labels[indices]
                    per_pair=F.cosine_embedding_loss(batch_left,batch_right,batch_labels,margin=self.config.margin,reduction="none")
                    class_losses=[per_pair[batch_labels==label].mean() for label in (1.0,-1.0) if bool((batch_labels==label).any())]
                    loss=torch.stack(class_losses).mean()
                    if not torch.isfinite(loss): raise RuntimeError("non-finite semantic loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(candidate.parameters(),self.config.max_grad_norm)
                    optimizer.step()
                    if not all(torch.isfinite(parameter).all() for parameter in candidate.parameters()):
                        raise RuntimeError("non-finite semantic parameters")
                    total_loss += float(loss.detach()) * len(indices)
                epoch_loss=total_loss/len(rows)
                history.append(epoch_loss)
                validation_loss=None
                if validation:
                    candidate.eval()
                    with torch.no_grad():
                        validation_loss=float(F.cosine_embedding_loss(candidate(val_left),candidate(val_right),val_labels,margin=self.config.margin))
                    candidate.train(); validation_history.append(validation_loss)
                    if validation_best-validation_loss>self.config.validation_min_delta:
                        validation_best=validation_loss; validation_stale=0
                    else:
                        validation_stale+=1
                selection_loss=validation_loss if validation_loss is not None else epoch_loss
                improvement=self.config.validation_min_delta if validation_loss is not None else self.config.min_delta
                if best_loss-selection_loss>improvement:
                    best_loss=selection_loss; best_state=copy.deepcopy(candidate.state_dict()); stale_epochs=0
                else:
                    stale_epochs += 1
                if self.config.early_stopping_patience and stale_epochs>=self.config.early_stopping_patience:
                    break
                if validation and self.config.validation_patience and validation_stale>=self.config.validation_patience:
                    break
            if best_state is not None:
                candidate.load_state_dict(best_state,strict=True)
        candidate.eval()
        self.model=candidate
        self.is_trained=True
        self.last_training_report={
            "training_pairs":len(rows),"epochs_completed":len(history),
            "batch_size":self.config.batch_size,"best_loss":best_loss,
            "positive_pairs":sum(p.related for p in rows),"negative_pairs":sum(not p.related for p in rows),
            "validation_pairs":len(validation),"validation_losses":validation_history,
            "selection_metric":"validation_loss" if validation else "training_loss",
            "early_stopped":len(history)<self.config.epochs,
        }
        return history
    def fit_triplets(self, triplets: Iterable[SemanticTriplet], *, validation_triplets: Iterable[SemanticTriplet] | None = None) -> list[float]:
        """Train a candidate projection with anchor-positive-negative ranking constraints."""
        rows = list(triplets)
        validation = list(validation_triplets) if validation_triplets is not None else []
        if not rows or any(not isinstance(row, SemanticTriplet) for row in rows):
            raise ValueError("training requires non-empty SemanticTriplet records")
        if any(not row.approved for row in rows):
            raise ValueError("unapproved semantic triplets cannot be trained")
        if any(not isinstance(row, SemanticTriplet) or not row.approved for row in validation):
            raise ValueError("validation triplets must be approved SemanticTriplet records")
        train_texts = {" ".join(value.casefold().split()) for row in rows for value in (row.anchor, row.positive, row.negative)}
        validation_texts = {" ".join(value.casefold().split()) for row in validation for value in (row.anchor, row.positive, row.negative)}
        if train_texts & validation_texts:
            raise ValueError("training and validation triplet text overlap")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            candidate = _Encoder(self.config.input_dim, self.config.embedding_dim)
            anchors = torch.stack([_features(row.anchor, self.config.input_dim) for row in rows])
            positives = torch.stack([_features(row.positive, self.config.input_dim) for row in rows])
            negatives = torch.stack([_features(row.negative, self.config.input_dim) for row in rows])
            val = None
            if validation:
                val = tuple(torch.stack([_features(getattr(row, field), self.config.input_dim) for row in validation]) for field in ("anchor", "positive", "negative"))
            optimizer = torch.optim.AdamW(candidate.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
            generator = torch.Generator(device="cpu").manual_seed(self.config.seed)
            best_loss = float("inf"); best_state = None; stale = 0; history = []; validation_history = []; validation_stale = 0
            for _ in range(self.config.epochs):
                candidate.train()
                order = torch.randperm(len(rows), generator=generator)
                total = 0.0
                for offset in range(0, len(rows), self.config.batch_size):
                    indices = order[offset:offset + self.config.batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    a, p, n = candidate(anchors[indices]), candidate(positives[indices]), candidate(negatives[indices])
                    loss = F.triplet_margin_with_distance_loss(a, p, n, distance_function=lambda x, y: 1.0 - F.cosine_similarity(x, y), margin=self.config.triplet_margin)
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite semantic triplet loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(candidate.parameters(), self.config.max_grad_norm)
                    optimizer.step()
                    if not all(torch.isfinite(parameter).all() for parameter in candidate.parameters()):
                        raise RuntimeError("non-finite semantic triplet parameters")
                    total += float(loss.detach()) * len(indices)
                train_loss = total / len(rows)
                if val:
                    candidate.eval()
                    with torch.no_grad():
                        va, vp, vn = (candidate(tensor) for tensor in val)
                        selected_loss = float(F.triplet_margin_with_distance_loss(va, vp, vn, distance_function=lambda x, y: 1.0 - F.cosine_similarity(x, y), margin=self.config.triplet_margin))
                    validation_history.append(selected_loss)
                    if not math.isfinite(selected_loss):
                        raise RuntimeError("non-finite semantic validation loss")
                    if len(validation_history) == 1 or validation_history[-2] - selected_loss > self.config.validation_min_delta:
                        validation_stale = 0
                    else:
                        validation_stale += 1
                    candidate.train()
                else:
                    selected_loss = train_loss
                history.append(train_loss)
                minimum_delta = self.config.validation_min_delta if val else self.config.min_delta
                if best_loss - selected_loss > minimum_delta:
                    best_loss = selected_loss; best_state = copy.deepcopy(candidate.state_dict()); stale = 0
                else:
                    stale += 1
                if self.config.early_stopping_patience and stale >= self.config.early_stopping_patience:
                    break
                if val and self.config.validation_patience and validation_stale >= self.config.validation_patience:
                    break
            if best_state is None:
                raise RuntimeError("semantic triplet training produced no valid checkpoint")
            candidate.load_state_dict(best_state, strict=True)
        candidate.eval()
        self.model = candidate
        self.is_trained = True
        self.last_training_report = {
            "training_triplets": len(rows), "validation_triplets": len(validation),
            "epochs_completed": len(history), "best_loss": best_loss,
            "validation_losses": validation_history,
            "validation_patience": self.config.validation_patience,
            "selection_metric": "validation_triplet_loss" if validation else "training_triplet_loss",
            "early_stopped": len(history) < self.config.epochs,
        }
        return history

    def evaluate_triplets(self, triplets: Sequence[SemanticTriplet]) -> dict[str, float | int]:
        """Measure whether the positive is closer to the anchor than the negative."""
        if not self.is_trained:
            raise ValueError("semantic encoder must be trained before triplet evaluation")
        if not isinstance(triplets, Sequence) or isinstance(triplets, (str, bytes)) or not triplets:
            raise ValueError("evaluation requires a non-empty sequence of triplets")
        if any(not isinstance(row, SemanticTriplet) or not row.approved for row in triplets):
            raise ValueError("evaluation requires approved SemanticTriplet records")
        anchors = self.encode_many([row.anchor for row in triplets])
        positives = self.encode_many([row.positive for row in triplets])
        negatives = self.encode_many([row.negative for row in triplets])
        positive_scores = F.cosine_similarity(anchors, positives, dim=-1)
        negative_scores = F.cosine_similarity(anchors, negatives, dim=-1)
        margins = positive_scores - negative_scores
        return {
            "count": len(triplets),
            "accuracy": float((margins > 0).float().mean()),
            "tie_rate": float((margins == 0).float().mean()),
            "mean_positive_similarity": float(positive_scores.mean()),
            "mean_negative_similarity": float(negative_scores.mean()),
            "mean_margin": float(margins.mean()),
            "margin_violation_rate": float((margins < self.config.triplet_margin).float().mean()),
        }

    def encode_many(self, texts: Sequence[str]) -> torch.Tensor:
        """Encode a batch in one forward pass; output rows are L2-normalized."""
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence of strings")
        if not texts:
            return torch.empty((0, self.config.embedding_dim), dtype=torch.float32)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("all texts must be non-empty strings")
        features = torch.stack([_features(text, self.config.input_dim) for text in texts])
        self.model.eval()
        with torch.no_grad():
            return self.model(features)

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return cosine scores for aligned text pairs, preserving input order."""
        if isinstance(pairs, (str, bytes)) or not isinstance(pairs, Sequence):
            raise TypeError("pairs must be a sequence of two-text pairs")
        if not pairs:
            return []
        if any(not isinstance(pair, (tuple, list)) or len(pair) != 2 or any(not isinstance(value, str) or not value.strip() for value in pair) for pair in pairs):
            raise ValueError("each pair must contain exactly two non-empty texts")
        left = self.encode_many([pair[0] for pair in pairs])
        right = self.encode_many([pair[1] for pair in pairs])
        return [float(value) for value in F.cosine_similarity(left, right, dim=-1)]

    def evaluate_ranking(
        self, queries: Sequence[str], candidates: Sequence[str],
        relevant: Sequence[set[int]], *, k: int = 5,
    ) -> dict[str, float]:
        """Compute Recall@k, Precision@k, MRR and nDCG@k on labelled queries."""
        if not isinstance(queries, Sequence) or isinstance(queries, (str, bytes)) or not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)) or not isinstance(relevant, Sequence):
            raise TypeError("queries, candidates and relevance labels must be sequences")
        if not queries or not candidates or len(queries) != len(relevant):
            raise ValueError("queries, candidates and relevance labels must align")
        if any(not isinstance(query, str) or not query.strip() for query in queries) or any(not isinstance(candidate, str) or not candidate.strip() for candidate in candidates):
            raise ValueError("queries and candidates must be non-empty strings")
        if any(not isinstance(group, set) or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= len(candidates) for i in group) for group in relevant):
            raise ValueError("relevance labels must be sets of valid candidate indices")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer")
        recalls, precisions, reciprocal_ranks, ndcgs, average_precisions = [], [], [], [], []
        import math as _math
        for query, truth in zip(queries, relevant):
            if not truth:
                continue
            ranked = self.rank(query, candidates, limit=min(k, len(candidates)))
            indices = [index for index, _ in ranked]
            hits = len(set(indices) & truth)
            recalls.append(hits / len(truth))
            precisions.append(hits / min(k, len(candidates)))
            first_rank = next((position for position, index in enumerate(indices, 1) if index in truth), None)
            reciprocal_ranks.append(0.0 if first_rank is None else 1.0 / first_rank)
            dcg = sum(1.0 / _math.log2(position + 1) for position, index in enumerate(indices, 1) if index in truth)
            ideal_hits = min(len(truth), k)
            idcg = sum(1.0 / _math.log2(position + 1) for position in range(1, ideal_hits + 1))
            ndcgs.append(dcg / idcg if idcg else 0.0)
            hits_so_far=0; precision_sum=0.0
            for position,index in enumerate(indices,1):
                if index in truth:
                    hits_so_far+=1; precision_sum+=hits_so_far/position
            average_precisions.append(precision_sum/min(len(truth),k))
        if not recalls:
            raise ValueError("at least one query needs relevant candidates")
        return {
            "recall_at_k": sum(recalls) / len(recalls),
            "precision_at_k": sum(precisions) / len(precisions),
            "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
            "ndcg_at_k": sum(ndcgs) / len(ndcgs),
            "map_at_k": sum(average_precisions) / len(average_precisions),
            "queries_evaluated": len(recalls),
        }

    def evaluate_pairs(
        self, pairs: Sequence[SemanticPair], *, threshold: float = 0.0,
    ) -> dict[str, float | int]:
        """Evaluate labelled pair classification at a fixed cosine threshold."""
        if not self.is_trained:
            raise ValueError("semantic encoder must be trained before evaluation")
        if not pairs or any(not isinstance(pair, SemanticPair) for pair in pairs):
            raise ValueError("evaluation requires non-empty SemanticPair records")
        if any(not pair.approved for pair in pairs):
            raise ValueError("unapproved semantic pairs cannot be evaluated")
        if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
            raise ValueError("threshold must be finite and between -1 and one")
        scores = self.score_pairs([(pair.left, pair.right) for pair in pairs])
        truth = [pair.related for pair in pairs]
        predicted = [score >= threshold for score in scores]
        tp = sum(actual and guess for actual, guess in zip(truth, predicted))
        tn = sum(not actual and not guess for actual, guess in zip(truth, predicted))
        fp = sum(not actual and guess for actual, guess in zip(truth, predicted))
        fn = sum(actual and not guess for actual, guess in zip(truth, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        positives = [score for score, label in zip(scores, truth) if label]
        negatives = [score for score, label in zip(scores, truth) if not label]
        return {
            "threshold": float(threshold),
            "count": len(pairs),
            "true_positive": tp, "true_negative": tn,
            "false_positive": fp, "false_negative": fn,
            "accuracy": (tp + tn) / len(pairs),
            "precision": precision, "recall": recall, "f1": f1,
            "mean_positive_similarity": sum(positives) / len(positives) if positives else 0.0,
            "mean_negative_similarity": sum(negatives) / len(negatives) if negatives else 0.0,
        }

    def calibrate_threshold(self, pairs: Sequence[SemanticPair]) -> dict[str, float | int]:
        """Choose an F1-maximising threshold on a separately held-out calibration set."""
        if not self.is_trained:
            raise ValueError("semantic encoder must be trained before calibration")
        if not pairs or any(not isinstance(pair, SemanticPair) for pair in pairs):
            raise ValueError("calibration requires non-empty SemanticPair records")
        if not any(pair.related for pair in pairs) or not any(not pair.related for pair in pairs):
            raise ValueError("calibration requires positive and negative examples")
        if any(not pair.approved for pair in pairs):
            raise ValueError("unapproved semantic pairs cannot be used for calibration")
        scores = self.score_pairs([(pair.left, pair.right) for pair in pairs])
        candidates = {-1.0, 0.0, 1.0}
        ordered = sorted(set(scores))
        candidates.update(ordered)
        candidates.update((left + right) / 2.0 for left, right in zip(ordered, ordered[1:]))
        results = [self.evaluate_pairs(pairs, threshold=value) for value in sorted(candidates)]
        return max(results, key=lambda item: (float(item["f1"]), float(item["accuracy"]), -float(item["threshold"])))

    def rank(self,query:str,candidates:Sequence[str],*,limit:int=5)->list[tuple[int,float]]:
        if not isinstance(query,str) or not query.strip(): raise ValueError("query must be a non-empty string")
        if not isinstance(candidates,Sequence) or isinstance(candidates,(str,bytes)): raise TypeError("candidates must be a sequence of strings")
        if not isinstance(limit,int) or isinstance(limit,bool) or limit<1: raise ValueError("limit must be a positive integer")
        if not self.is_trained: raise ValueError("semantic encoder must be trained before ranking")
        if any(not isinstance(candidate, str) or not candidate.strip() for candidate in candidates):
            raise ValueError("all candidates must be non-empty strings")
        if not candidates:
            return []
        vectors = self.encode_many([query, *candidates])
        scores = F.cosine_similarity(vectors[0].unsqueeze(0), vectors[1:], dim=-1)
        result=[(i,float(score)) for i,score in enumerate(scores)]
        return sorted(result,key=lambda x:(-x[1],x[0]))[:limit]
    def evaluate_recall_at_k(self,queries:Sequence[str],candidates:Sequence[str],relevant:Sequence[set[int]],*,k:int=3)->float:
        if not queries or not candidates or len(queries)!=len(relevant) or k<1: raise ValueError("queries, candidates and relevance labels must align")
        if any(i<0 or i>=len(candidates) for group in relevant for i in group): raise ValueError("invalid relevant candidate index")
        scores=[]
        for query,truth in zip(queries,relevant):
            if truth: scores.append(len({i for i,_ in self.rank(query,candidates,limit=k)}&truth)/len(truth))
        if not scores: raise ValueError("at least one query needs a relevant candidate")
        return sum(scores)/len(scores)
    @staticmethod
    def _state_digest(state_dict)->str:
        digest=hashlib.sha256()
        for name,tensor in sorted(state_dict.items()):
            digest.update(name.encode("utf-8"))
            digest.update(bytes(tensor.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist()))
        return digest.hexdigest()

    def save(self,path:str|Path)->None:
        target=Path(path); target.parent.mkdir(parents=True,exist_ok=True)
        state={name:tensor.detach().cpu().clone() for name,tensor in self.model.state_dict().items()}
        payload={"format_version":self.FORMAT_VERSION,"config":self.config.__dict__,"state_dict":state,"state_sha256":self._state_digest(state),"is_trained":self.is_trained,"training_report":self.last_training_report}
        fd,tmp=tempfile.mkstemp(prefix=target.name+".",suffix=".tmp",dir=target.parent); os.close(fd)
        try:
            torch.save(payload,tmp); check=torch.load(tmp,map_location="cpu",weights_only=True)
            probe=_Encoder(self.config.input_dim,self.config.embedding_dim)
            if check.get("format_version")!=self.FORMAT_VERSION or check.get("config")!=self.config.__dict__: raise ValueError("semantic checkpoint verification failed")
            if check.get("state_sha256")!=self._state_digest(check["state_dict"]): raise ValueError("semantic checkpoint state checksum mismatch")
            probe.load_state_dict(check["state_dict"],strict=True)
            if not all(torch.isfinite(parameter).all() for parameter in probe.parameters()): raise ValueError("semantic checkpoint contains non-finite parameters")
            os.replace(tmp,target)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    @classmethod
    def load(cls,path:str|Path)->"SemanticMemoryEncoder":
        data=torch.load(path,map_location="cpu",weights_only=True)
        if not isinstance(data,dict) or data.get("format_version")!=cls.FORMAT_VERSION: raise ValueError("unsupported semantic checkpoint")
        if not isinstance(data.get("is_trained"), bool): raise ValueError("semantic checkpoint trained-state flag is invalid")
        if data.get("state_sha256")!=cls._state_digest(data.get("state_dict",{})): raise ValueError("semantic checkpoint state checksum mismatch")
        instance=cls(SemanticTrainingConfig(**data["config"]))
        instance.model.load_state_dict(data["state_dict"],strict=True)
        if not all(torch.isfinite(parameter).all() for parameter in instance.model.parameters()): raise ValueError("semantic checkpoint contains non-finite parameters")
        instance.model.eval(); instance.is_trained=data["is_trained"]; instance.last_training_report=data.get("training_report")
        return instance

__all__=["SemanticPair","SemanticTriplet","SemanticTrainingConfig","SemanticMemoryEncoder"]
