"""Experimental local trainable semantic-memory encoder for NOVA."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, math, os, tempfile
from pathlib import Path
from typing import Iterable, Sequence
import torch
from torch import nn
from torch.nn import functional as F
from .memory import _unicode_tokens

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
class SemanticTrainingConfig:
    input_dim: int = 2048
    embedding_dim: int = 64
    epochs: int = 25
    learning_rate: float = 0.01
    margin: float = 0.35
    seed: int = 17
    def __post_init__(self):
        if min(self.input_dim,self.embedding_dim,self.epochs)<1 or self.embedding_dim>self.input_dim: raise ValueError("invalid encoder dimensions or epochs")
        if not math.isfinite(self.learning_rate) or self.learning_rate<=0: raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.margin) or not 0<=self.margin<=2: raise ValueError("margin must be between zero and two")

def _features(text: str, size: int) -> torch.Tensor:
    normalized=" ".join(text.casefold().split())
    pieces=set(_unicode_tokens(normalized))
    padded=f"^{normalized}$"
    pieces.update(padded[i:i+n] for n in (2,3,4) for i in range(max(0,len(padded)-n+1)))
    vector=torch.zeros(size,dtype=torch.float32)
    for piece in pieces:
        value=int.from_bytes(hashlib.blake2b(piece.encode("utf-8"),digest_size=8).digest(),"little")
        vector[value%size] += 1.0 if (value>>8)&1 else -1.0
    return F.normalize(vector,dim=0) if torch.linalg.vector_norm(vector)>0 else vector

class _Encoder(nn.Module):
    def __init__(self, input_dim:int, embedding_dim:int):
        super().__init__(); self.projection=nn.Linear(input_dim,embedding_dim,bias=False)
    def forward(self,x): return F.normalize(self.projection(x),p=2,dim=-1)

class SemanticMemoryEncoder:
    """Small learned projection over deterministic local word/character features."""
    FORMAT_VERSION=2
    def __init__(self,config:SemanticTrainingConfig|None=None):
        self.config=config or SemanticTrainingConfig()
        self.model=_Encoder(self.config.input_dim,self.config.embedding_dim)
        self.is_trained = False
    def encode(self,text:str)->torch.Tensor:
        if not isinstance(text,str) or not text.strip(): raise ValueError("text must be non-empty")
        self.model.eval()
        with torch.no_grad(): return self.model(_features(text,self.config.input_dim).unsqueeze(0))[0]
    def similarity(self,left:str,right:str)->float:
        return float(F.cosine_similarity(self.encode(left),self.encode(right),dim=0))
    def fit(self,pairs:Iterable[SemanticPair])->list[float]:
        rows=list(pairs)
        if any(not isinstance(p,SemanticPair) for p in rows): raise TypeError("pairs must be SemanticPair records")
        if any(not p.approved for p in rows): raise ValueError("unapproved semantic pairs cannot be trained")
        if not any(p.related for p in rows) or not any(not p.related for p in rows): raise ValueError("positive and negative pairs are both required")
        torch.manual_seed(self.config.seed)
        self.model=_Encoder(self.config.input_dim,self.config.embedding_dim)
        left=torch.stack([_features(p.left,self.config.input_dim) for p in rows])
        right=torch.stack([_features(p.right,self.config.input_dim) for p in rows])
        labels=torch.tensor([1.0 if p.related else -1.0 for p in rows])
        optimizer=torch.optim.AdamW(self.model.parameters(),lr=self.config.learning_rate)
        history=[]; self.model.train()
        for _ in range(self.config.epochs):
            optimizer.zero_grad(set_to_none=True)
            loss=F.cosine_embedding_loss(self.model(left),self.model(right),labels,margin=self.config.margin)
            if not torch.isfinite(loss): raise RuntimeError("non-finite semantic loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0); optimizer.step()
            if not all(torch.isfinite(p).all() for p in self.model.parameters()): raise RuntimeError("non-finite semantic parameters")
            history.append(float(loss.detach()))
        self.model.eval(); self.is_trained = True; return history
    def encode_many(self, texts: Sequence[str]) -> torch.Tensor:
        """Encode a batch in one forward pass; output rows are L2-normalized."""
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
        if not pairs:
            return []
        if any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in pairs):
            raise ValueError("each pair must contain exactly two texts")
        left = self.encode_many([pair[0] for pair in pairs])
        right = self.encode_many([pair[1] for pair in pairs])
        return [float(value) for value in F.cosine_similarity(left, right, dim=-1)]

    def evaluate_ranking(
        self, queries: Sequence[str], candidates: Sequence[str],
        relevant: Sequence[set[int]], *, k: int = 5,
    ) -> dict[str, float]:
        """Compute Recall@k, Precision@k, MRR and nDCG@k on labelled queries."""
        if not queries or not candidates or len(queries) != len(relevant):
            raise ValueError("queries, candidates and relevance labels must align")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1 or any(i < 0 or i >= len(candidates) for group in relevant for i in group):
            raise ValueError("invalid k or relevant candidate index")
        recalls, precisions, reciprocal_ranks, ndcgs = [], [], [], []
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
        if not recalls:
            raise ValueError("at least one query needs relevant candidates")
        return {
            "recall_at_k": sum(recalls) / len(recalls),
            "precision_at_k": sum(precisions) / len(precisions),
            "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
            "ndcg_at_k": sum(ndcgs) / len(ndcgs),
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
        if limit<1: raise ValueError("limit must be positive")
        if not self.is_trained: raise ValueError("semantic encoder must be trained before ranking")
        if any(not isinstance(candidate, str) or not candidate.strip() for candidate in candidates):
            raise ValueError("all candidates must be non-empty strings")
        if not candidates:
            return []
        vectors = self.encode_many([query, *candidates])
        scores = F.cosine_similarity(vectors[0].unsqueeze(0), vectors[1:], dim=-1)
        result=[(i,float(score)) for i,score in enumerate(scores)]
        return sorted(result,key=lambda x:x[1],reverse=True)[:limit]
    def evaluate_recall_at_k(self,queries:Sequence[str],candidates:Sequence[str],relevant:Sequence[set[int]],*,k:int=3)->float:
        if not queries or not candidates or len(queries)!=len(relevant) or k<1: raise ValueError("queries, candidates and relevance labels must align")
        if any(i<0 or i>=len(candidates) for group in relevant for i in group): raise ValueError("invalid relevant candidate index")
        scores=[]
        for query,truth in zip(queries,relevant):
            if truth: scores.append(len({i for i,_ in self.rank(query,candidates,limit=k)}&truth)/len(truth))
        if not scores: raise ValueError("at least one query needs a relevant candidate")
        return sum(scores)/len(scores)
    def save(self,path:str|Path)->None:
        target=Path(path); target.parent.mkdir(parents=True,exist_ok=True)
        payload={"format_version":self.FORMAT_VERSION,"config":self.config.__dict__,"state_dict":self.model.state_dict(),"is_trained":self.is_trained}
        fd,tmp=tempfile.mkstemp(prefix=target.name+".",suffix=".tmp",dir=target.parent); os.close(fd)
        try:
            torch.save(payload,tmp); check=torch.load(tmp,map_location="cpu",weights_only=True)
            probe=_Encoder(self.config.input_dim,self.config.embedding_dim)
            if check.get("format_version")!=self.FORMAT_VERSION or check.get("config")!=self.config.__dict__: raise ValueError("semantic checkpoint verification failed")
            probe.load_state_dict(check["state_dict"],strict=True); os.replace(tmp,target)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    @classmethod
    def load(cls,path:str|Path)->"SemanticMemoryEncoder":
        data=torch.load(path,map_location="cpu",weights_only=True)
        if not isinstance(data,dict) or data.get("format_version")!=cls.FORMAT_VERSION: raise ValueError("unsupported semantic checkpoint")
        if not isinstance(data.get("is_trained"), bool): raise ValueError("semantic checkpoint trained-state flag is invalid")
        instance=cls(SemanticTrainingConfig(**data["config"])); instance.model.load_state_dict(data["state_dict"],strict=True); instance.model.eval(); instance.is_trained = data["is_trained"]; return instance

__all__=["SemanticPair","SemanticTrainingConfig","SemanticMemoryEncoder"]
