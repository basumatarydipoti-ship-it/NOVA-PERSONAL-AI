"""Validated, leakage-aware datasets for NOVA semantic-memory training."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, json, os, random, tempfile
from pathlib import Path
from typing import Iterable
from .semantic_memory import SemanticPair

@dataclass(frozen=True)
class SemanticDataset:
    train: tuple[SemanticPair,...]
    evaluation: tuple[SemanticPair,...]
    dataset_sha256: str
    @property
    def train_positive(self): return sum(p.related for p in self.train)
    @property
    def train_negative(self): return len(self.train)-self.train_positive
    @property
    def evaluation_positive(self): return sum(p.related for p in self.evaluation)
    @property
    def evaluation_negative(self): return len(self.evaluation)-self.evaluation_positive
    def summary(self):
        return {"dataset_sha256":self.dataset_sha256,"train_pairs":len(self.train),"evaluation_pairs":len(self.evaluation),"train_positive":self.train_positive,"train_negative":self.train_negative,"evaluation_positive":self.evaluation_positive,"evaluation_negative":self.evaluation_negative}

def _normal(value:str)->str: return " ".join(value.casefold().split())
def _canonical(pair:SemanticPair): return tuple(sorted((_normal(pair.left),_normal(pair.right))))

def semantic_dataset_digest(pairs:Iterable[SemanticPair])->str:
    rows=list(pairs)
    canonical=[{"left":_canonical(p)[0],"right":_canonical(p)[1],"related":p.related,"source":p.source} for p in sorted(rows,key=lambda p:(_canonical(p),p.related,p.source))]
    return hashlib.sha256(json.dumps(canonical,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def validate_semantic_dataset(dataset:SemanticDataset)->None:
    if not isinstance(dataset,SemanticDataset): raise TypeError("dataset must be a SemanticDataset")
    if not dataset.train or not dataset.evaluation: raise ValueError("training and evaluation partitions must be non-empty")
    rows=dataset.train+dataset.evaluation
    if any(not isinstance(pair,SemanticPair) or not pair.approved for pair in rows): raise ValueError("all dataset pairs must be approved SemanticPair records")
    train_texts={_normal(text) for pair in dataset.train for text in (pair.left,pair.right)}
    evaluation_texts={_normal(text) for pair in dataset.evaluation for text in (pair.left,pair.right)}
    if train_texts & evaluation_texts: raise ValueError("training and evaluation text overlap")
    if not any(pair.related for pair in dataset.train) or not any(not pair.related for pair in dataset.train): raise ValueError("training partition must contain positive and negative examples")
    if not any(pair.related for pair in dataset.evaluation) or not any(not pair.related for pair in dataset.evaluation): raise ValueError("evaluation partition must contain positive and negative examples")
    canonical_seen={}
    for pair in rows:
        key=_canonical(pair)
        if key in canonical_seen and canonical_seen[key]!=pair.related: raise ValueError("conflicting labels found for the same text pair")
        canonical_seen[key]=pair.related
    expected=semantic_dataset_digest(rows)
    if not isinstance(dataset.dataset_sha256,str) or dataset.dataset_sha256!=expected: raise ValueError("semantic dataset checksum mismatch")

def build_semantic_dataset(pairs:Iterable[SemanticPair],*,evaluation_fraction:float=.2,seed:int=17)->SemanticDataset:
    if not isinstance(evaluation_fraction,(int,float)) or isinstance(evaluation_fraction,bool) or not 0<evaluation_fraction<1: raise ValueError("evaluation_fraction must be between zero and one")
    if not isinstance(seed,int) or isinstance(seed,bool): raise ValueError("seed must be an integer")
    rows=list(pairs)
    if any(not isinstance(p,SemanticPair) for p in rows): raise TypeError("dataset must contain SemanticPair records")
    if any(not p.approved for p in rows): raise ValueError("unapproved semantic pairs cannot enter a dataset")
    unique={}
    for p in rows:
        key=_canonical(p); old=unique.get(key)
        if old is not None and old.related!=p.related: raise ValueError("conflicting labels found for the same text pair")
        unique.setdefault(key,p)
    if len(unique)<4: raise ValueError("at least four unique approved pairs are required")
    parent={}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    for a,b in unique: union(a,b)
    groups={}
    for key,p in unique.items(): groups.setdefault(find(key[0]),[]).append(p)
    components=list(groups.values())
    if len(components)<2: raise ValueError("at least two disjoint text components are required for leakage-free evaluation")
    random.Random(seed).shuffle(components)
    count=max(1,min(len(components)-1,round(len(components)*evaluation_fraction)))
    evaluation=tuple(sorted((p for group in components[:count] for p in group),key=lambda p:(_canonical(p),p.related)))
    train=tuple(sorted((p for group in components[count:] for p in group),key=lambda p:(_canonical(p),p.related)))
    if not any(p.related for p in train) or not any(not p.related for p in train): raise ValueError("training split must contain positive and negative pairs")
    if not any(p.related for p in evaluation) or not any(not p.related for p in evaluation): raise ValueError("evaluation split must contain positive and negative pairs")
    digest=semantic_dataset_digest(unique.values())
    dataset=SemanticDataset(train,evaluation,digest)
    validate_semantic_dataset(dataset)
    return dataset

def write_semantic_pairs(path:str|Path,pairs:Iterable[SemanticPair])->None:
    rows=list(pairs)
    if any(not isinstance(p,SemanticPair) for p in rows): raise TypeError("pairs must contain SemanticPair records")
    target=Path(path); target.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=target.name+".",suffix=".tmp",dir=target.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as stream:
            for p in rows: stream.write(json.dumps({"left":p.left,"right":p.right,"related":p.related,"approved":p.approved,"source":p.source},ensure_ascii=False,sort_keys=True)+"\n")
            stream.flush(); os.fsync(stream.fileno())
        os.replace(tmp,target)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def load_semantic_pairs(path:str|Path)->list[SemanticPair]:
    rows=[]
    with Path(path).open("r",encoding="utf-8") as stream:
        for number,line in enumerate(stream,1):
            if not line.strip(): continue
            try:
                data=json.loads(line)
                if not isinstance(data,dict) or set(data)!={"left","right","related","approved","source"}: raise ValueError("record fields do not match schema")
                rows.append(SemanticPair(**data))
            except (json.JSONDecodeError,TypeError,ValueError) as exc: raise ValueError(f"invalid semantic pair at line {number}: {exc}") from exc
    return rows

__all__=["SemanticDataset","build_semantic_dataset","validate_semantic_dataset","semantic_dataset_digest","load_semantic_pairs","write_semantic_pairs"]
