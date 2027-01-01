"""Approval-gated semantic-memory training and held-out evaluation."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from .semantic_dataset import SemanticDataset
from .semantic_memory import SemanticMemoryEncoder, SemanticTrainingConfig

@dataclass(frozen=True)
class SemanticTrainingReport:
    checkpoint_path:str
    checkpoint_sha256:str
    dataset_sha256:str
    training_losses:tuple[float,...]
    evaluation_metrics:dict[str,float|int]
    train_pairs:int
    evaluation_pairs:int

def train_semantic_candidate(dataset:SemanticDataset,checkpoint_path:str|Path,*,approved:bool=False,config:SemanticTrainingConfig|None=None,threshold:float=0.0)->SemanticTrainingReport:
    if approved is not True: raise PermissionError("explicit approval is required for semantic training")
    if not isinstance(dataset,SemanticDataset): raise TypeError("dataset must be a SemanticDataset")
    if not dataset.train or not dataset.evaluation: raise ValueError("both training and held-out evaluation pairs are required")
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and between -1 and one")
    target=Path(checkpoint_path)
    if target.exists(): raise FileExistsError(f"refusing to overwrite semantic checkpoint: {target}")
    encoder=SemanticMemoryEncoder(config); losses=encoder.fit(dataset.train)
    metrics=encoder.evaluate_pairs(dataset.evaluation,threshold=threshold)
    encoder.save(target); digest=hashlib.sha256(target.read_bytes()).hexdigest()
    return SemanticTrainingReport(str(target),digest,dataset.dataset_sha256,tuple(losses),metrics,len(dataset.train),len(dataset.evaluation))

__all__=["SemanticTrainingReport","train_semantic_candidate"]
