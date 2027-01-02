"""Docker-isolated execution for owner-approved Python coding challenges.

Requires a preloaded immutable image digest. Never runs submissions on the host,
never mounts host paths, and disables networking and Linux capabilities.
"""
from __future__ import annotations

import json
import re
import subprocess
from typing import Any, Callable


_IMAGE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:+-]*@sha256:[0-9a-f]{64}$")
_WRAPPER = r'''
import contextlib, io, json, resource, sys, traceback

class LimitedWriter:
    def __init__(self, limit):
        self.limit = limit
        self.parts = []
        self.used = 0
        self.truncated = False
    def write(self, value):
        value = str(value)
        remaining = self.limit - self.used
        if remaining > 0:
            piece = value[:remaining]
            self.parts.append(piece)
            self.used += len(piece)
        if len(value) > max(remaining, 0):
            self.truncated = True
        return len(value)
    def flush(self):
        pass
    def getvalue(self):
        return "".join(self.parts)

payload = json.loads(sys.stdin.read(131072))
source = payload["source"]
input_text = payload.get("stdin", "")
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_AS, (128 * 1024 * 1024, 128 * 1024 * 1024))
resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
out, err = LimitedWriter(16384), LimitedWriter(16384)
original_stdout, original_stderr = sys.stdout, sys.stderr
sys.stdin = io.StringIO(input_text)
sys.stdout, sys.stderr = out, err
sys.__stdout__, sys.__stderr__ = out, err
status = "ok"
try:
    exec(compile(source, "<nova-submission>", "exec"),
         {"__name__": "__main__", "__builtins__": __builtins__})
except BaseException as exc:
    status = "error"
    err.write(type(exc).__name__ + ": " + str(exc) + "\n")
sys.stdout, sys.stderr = original_stdout, original_stderr
sys.__stdout__, sys.__stderr__ = original_stdout, original_stderr
print(json.dumps({"status": status, "stdout": out.getvalue(),
                  "stderr": err.getvalue(),
                  "output_truncated": out.truncated or err.truncated}))
'''


def execute_python_submission(
    source: str,
    *,
    image_digest: str,
    stdin_text: str = "",
    timeout_seconds: float = 4.0,
    max_source_bytes: int = 65536,
    docker_binary: str = "docker",
    runner: Callable[..., Any] = subprocess.run,
) -> dict:
    """Execute one submission inside a locked-down, digest-pinned Docker image."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be non-empty text")
    if len(source.encode("utf-8")) > max_source_bytes:
        raise ValueError("source exceeds configured byte limit")
    if not isinstance(stdin_text, str) or len(stdin_text.encode("utf-8")) > 65536:
        raise ValueError("stdin_text must be text within 65536 bytes")
    if not isinstance(image_digest, str) or not _IMAGE.fullmatch(image_digest):
        raise ValueError("image_digest must be an immutable name@sha256:<64 hex> reference")
    if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool) or not 0.5 <= timeout_seconds <= 10:
        raise ValueError("timeout_seconds must be between 0.5 and 10")
    payload = json.dumps({"source": source, "stdin": stdin_text}, ensure_ascii=False)
    command = [
        docker_binary, "run", "--rm", "--pull=never",
        "--network=none", "--ipc=none", "--uts=none",
        "--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=8m",
        "--memory=192m", "--memory-swap=192m", "--cpus=0.5",
        "--pids-limit=16", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--user=65534:65534",
        "--env", "PYTHONHASHSEED=0",
        image_digest, "python", "-I", "-c", _WRAPPER,
    ]
    try:
        completed = runner(
            command, input=payload, text=True, capture_output=True,
            timeout=float(timeout_seconds), check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "stdout": "", "stderr": "",
                "exit_code": None, "timed_out": True}
    except FileNotFoundError as exc:
        raise RuntimeError("Docker CLI is unavailable; no code was executed") from exc
    if completed.returncode != 0:
        return {"status": "sandbox_error", "stdout": "",
                "stderr": (completed.stderr or "")[:2000],
                "exit_code": completed.returncode, "timed_out": False}
    try:
        result = json.loads(completed.stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("sandbox returned invalid result JSON") from exc
    if not isinstance(result, dict) or result.get("status") not in {"ok", "error"}:
        raise RuntimeError("sandbox returned an invalid result schema")
    result.update({"exit_code": completed.returncode, "timed_out": False})
    return result


def run_python_io_cases(
    source: str,
    cases: list[dict],
    *,
    image_digest: str,
    timeout_seconds: float = 4.0,
    executor: Callable[..., dict] = execute_python_submission,
) -> dict:
    """Run each fixed input in a fresh container and compare exact stdout."""
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty list")
    results = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"case {index}: must be an object")
        input_text, expected = case.get("input", ""), case.get("expected_output")
        if not isinstance(input_text, str) or not isinstance(expected, str):
            raise ValueError(f"case {index}: input and expected_output must be strings")
        execution = executor(
            source, image_digest=image_digest, stdin_text=input_text,
            timeout_seconds=timeout_seconds,
        )
        actual = execution.get("stdout", "")
        passed = execution.get("status") == "ok" and actual.rstrip("\n") == expected.rstrip("\n")
        results.append({
            "case_index": index, "passed": passed,
            "status": execution.get("status"),
            "expected_output": expected[:2000], "actual_output": actual[:2000],
            "stderr": execution.get("stderr", "")[:2000],
            "timed_out": execution.get("timed_out", False),
        })
    passed_count = sum(item["passed"] for item in results)
    return {
        "passed": passed_count == len(results),
        "case_count": len(results),
        "passed_cases": passed_count,
        "case_accuracy": passed_count / len(results),
        "execution_performed": True,
        "sandbox": "docker-isolated-no-network-no-mounts",
        "results": results,
    }


__all__ = ["execute_python_submission", "run_python_io_cases"]
