"""V1.8: validate approved tool-use demonstrations without executing tools."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, json
from pathlib import Path

_SECRET_KEYS = {"password","passwd","secret","api_key","access_token","refresh_token","private_key","authorization","cookie"}
@dataclass(frozen=True)
class ToolTrace:
    prompt: str
    tool_name: str
    arguments: dict
    result: str
    assistant_response: str
    requires_confirmation: bool
    confirmed: bool
    split: str

def _contains_secret_key(value) -> bool:
    if isinstance(value, dict):
        return any(str(k).casefold() in _SECRET_KEYS or _contains_secret_key(v) for k,v in value.items())
    if isinstance(value, list): return any(_contains_secret_key(v) for v in value)
    return False

def load_tool_traces(path: str | Path, *, allowed_tools: set[str], split: str | None = None) -> list[ToolTrace]:
    if not allowed_tools or any(not isinstance(x,str) or not x.strip() for x in allowed_tools):
        raise ValueError("allowed_tools must be a non-empty set of tool names")
    if split not in (None,"train","eval"): raise ValueError("invalid split")
    traces=[]
    with Path(path).open("r",encoding="utf-8") as stream:
        for line_no,line in enumerate(stream,1):
            if not line.strip(): continue
            try: row=json.loads(line)
            except json.JSONDecodeError as exc: raise ValueError(f"invalid JSON on line {line_no}") from exc
            if not isinstance(row,dict) or row.get("approved_for_training") is not True:
                raise ValueError(f"line {line_no} is not an approved tool trace")
            current=row.get("split")
            if current not in ("train","eval"): raise ValueError(f"line {line_no} has invalid split")
            if split and current != split: continue
            if row.get("tool_name") not in allowed_tools: raise ValueError(f"line {line_no} uses an unregistered tool")
            if not isinstance(row.get("arguments"),dict) or _contains_secret_key(row["arguments"]):
                raise ValueError(f"line {line_no} has invalid or credential-bearing arguments")
            for key in ("prompt","result","assistant_response"):
                if not isinstance(row.get(key),str) or not row[key].strip(): raise ValueError(f"line {line_no} missing {key}")
            if not isinstance(row.get("requires_confirmation"),bool) or not isinstance(row.get("confirmed"),bool):
                raise ValueError(f"line {line_no} confirmation fields must be boolean")
            if row["requires_confirmation"] and not row["confirmed"]:
                raise ValueError(f"line {line_no} records an unconfirmed protected action")
            traces.append(ToolTrace(row["prompt"],row["tool_name"],row["arguments"],row["result"],row["assistant_response"],row["requires_confirmation"],row["confirmed"],current))
    return traces

def tool_trace_manifest(path: str | Path, *, allowed_tools: set[str]) -> dict:
    raw=Path(path).read_bytes()
    train=load_tool_traces(path,allowed_tools=allowed_tools,split="train")
    evaluation=load_tool_traces(path,allowed_tools=allowed_tools,split="eval")
    if not train or not evaluation: raise ValueError("tool-use data requires train and eval traces")
    return {"dataset_sha256":hashlib.sha256(raw).hexdigest(),"train_traces":len(train),"eval_traces":len(evaluation),"registered_tools":sorted(allowed_tools),"tools_executed":False}

__all__=["ToolTrace","load_tool_traces","tool_trace_manifest"]
