"""Versioned in-memory semantic index for active NOVA memories."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, os, tempfile
from pathlib import Path
import torch
from torch.nn import functional as F
from .memory import MemoryMatch, MemoryStore
from .semantic_memory import SemanticMemoryEncoder

@dataclass(frozen=True)
class SemanticIndexEntry:
    memory_id: str
    content_sha256: str

class SemanticMemoryIndex:
    FORMAT_VERSION=1
    def __init__(self,encoder_fingerprint:str,entries:tuple[SemanticIndexEntry,...],vectors:torch.Tensor):
        if vectors.ndim!=2 or vectors.shape[0]!=len(entries): raise ValueError("index vectors and entries must align")
        if not torch.isfinite(vectors).all(): raise ValueError("index vectors must be finite")
        self.encoder_fingerprint=encoder_fingerprint
        self.entries=entries
        self.vectors=F.normalize(vectors.detach().cpu().float(),p=2,dim=-1) if len(entries) else vectors.detach().cpu().float()

    @staticmethod
    def _fingerprint(encoder:SemanticMemoryEncoder)->str:
        digest=hashlib.sha256(repr(encoder.config).encode())
        for name,tensor in sorted(encoder.model.state_dict().items()):
            digest.update(name.encode()); digest.update(bytes(tensor.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist()))
        return digest.hexdigest()

    @classmethod
    def build(cls,store:MemoryStore,encoder:SemanticMemoryEncoder)->"SemanticMemoryIndex":
        if not isinstance(store,MemoryStore): raise TypeError("store must be a MemoryStore")
        if not isinstance(encoder,SemanticMemoryEncoder) or not encoder.is_trained: raise ValueError("a trained semantic encoder is required")
        memories=store.list()
        texts=[item.content+" "+" ".join(item.tags) for item in memories]
        vectors=encoder.encode_many(texts) if texts else torch.empty((0,encoder.config.embedding_dim))
        entries=tuple(SemanticIndexEntry(item.memory_id,hashlib.sha256(text.encode()).hexdigest()) for item,text in zip(memories,texts))
        return cls(cls._fingerprint(encoder),entries,vectors)

    def search(self,query:str,store:MemoryStore,encoder:SemanticMemoryEncoder,*,limit:int=5,minimum_score:float=-1.0)->list[MemoryMatch]:
        if not isinstance(encoder,SemanticMemoryEncoder) or not encoder.is_trained: raise ValueError("a trained semantic encoder is required")
        if self.encoder_fingerprint!=self._fingerprint(encoder): raise ValueError("semantic index was built with a different encoder")
        if not isinstance(query,str) or not query.strip(): raise ValueError("query must be non-empty")
        if limit<1 or not -1<=minimum_score<=1: raise ValueError("invalid limit or minimum_score")
        active={item.memory_id:item for item in store.list()}
        if set(active)!={entry.memory_id for entry in self.entries}: raise RuntimeError("semantic index is stale; rebuild after memory additions or archives")
        for entry in self.entries:
            memory=active[entry.memory_id]; text=memory.content+" "+" ".join(memory.tags)
            if hashlib.sha256(text.encode()).hexdigest()!=entry.content_sha256: raise RuntimeError("semantic index is stale; rebuild after memory edits")
        if not self.entries: return []
        query_vector=encoder.encode(query)
        scores=F.cosine_similarity(query_vector.unsqueeze(0),self.vectors,dim=-1)
        ranked=sorted(enumerate(scores.tolist()),key=lambda item:item[1],reverse=True)[:limit]
        results=[MemoryMatch(active[self.entries[i].memory_id],round(float(score),4),("semantic:index",)) for i,score in ranked if score>=minimum_score]
        if results:
            with store._connect() as db:
                db.executemany("UPDATE memories SET access_count=access_count+1 WHERE memory_id=?",[(item.memory.memory_id,) for item in results])
        return results

    def save(self,path:str|Path)->None:
        target=Path(path); target.parent.mkdir(parents=True,exist_ok=True)
        payload={"format_version":self.FORMAT_VERSION,"encoder_fingerprint":self.encoder_fingerprint,"entries":[{"memory_id":e.memory_id,"content_sha256":e.content_sha256} for e in self.entries],"vectors":self.vectors}
        fd,tmp=tempfile.mkstemp(prefix=target.name+".",suffix=".tmp",dir=target.parent); os.close(fd)
        try:
            torch.save(payload,tmp); checked=torch.load(tmp,map_location="cpu",weights_only=True)
            if checked.get("format_version")!=self.FORMAT_VERSION or len(checked["entries"])!=checked["vectors"].shape[0]: raise ValueError("semantic index verification failed")
            os.replace(tmp,target)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)

    @classmethod
    def load(cls,path:str|Path)->"SemanticMemoryIndex":
        data=torch.load(path,map_location="cpu",weights_only=True)
        if not isinstance(data,dict) or data.get("format_version")!=cls.FORMAT_VERSION: raise ValueError("unsupported semantic index")
        entries=tuple(SemanticIndexEntry(**item) for item in data["entries"])
        return cls(data["encoder_fingerprint"],entries,data["vectors"])

__all__=["SemanticIndexEntry","SemanticMemoryIndex"]
