# Premium Knowledge Batch 008 — Python, Software Craft and Debugging

**Status:** Original curriculum; pending owner review. **Language:** English/Hindi.

## Program structure
Use functions to name operations and isolate responsibilities. Keep modules focused. Prefer explicit inputs and outputs over hidden global state. Type hints clarify interfaces but Python does not enforce them automatically. Use structured records with validation where appropriate.

## Errors and validation
Distinguish invalid input from unexpected system failure. Raise specific exceptions with useful context; catch them where recovery is possible. Never silently ignore broad exceptions. Validate types, ranges, file existence, schema versions and external data. Error messages must not expose secrets.

## Files and data
Specify UTF-8 for text. Use context managers for file handles. For important state files, write to a temporary file and atomically replace the target. JSONL means one valid JSON object per line; report malformed rows with line numbers. Record source, licence, timestamp and approval state for curated data.

## Reproducibility
Record code revision, configuration, random seed, dataset hash, tokenizer version, model configuration and environment. Training without these details is difficult to reproduce. Keep train, validation and held-out evaluation records separate. Store base and candidate checkpoints separately.

## Testing and debugging
Reproduce the smallest failing case. Read the traceback to identify the exception and call chain. Add a regression test with the fix. Test empty input, one item, maximum size, malformed content, duplicate IDs, interrupted writes and unavailable dependencies.

## Safe JSONL reader example
    import json
    from pathlib import Path

    def read_jsonl(path: Path):
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw in enumerate(handle, start=1):
                if not raw.strip():
                    continue
                try:
                    value = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_number}: {exc.msg}"
                    ) from exc
                if not isinstance(value, dict):
                    raise ValueError(f"Line {line_number} must contain an object")
                yield value

## Performance
Measure before optimizing. Profile CPU, memory, I/O and network separately. Batching can reduce overhead but increase latency and memory use. Cache only when invalidation and freshness are understood. Streaming requires downstream handling of partial results and failures.

## Security
Never hardcode API keys. Load secrets from controlled environment or secret manager. Avoid shell execution with untrusted input. Pin dependencies and review supply-chain changes. A subprocess alone is not a security boundary for user-provided code.

## Practice prompts
1. Write a function validating a positive finite power value.
2. Test malformed JSON on line 3.
3. Why can retrying duplicate a non-idempotent operation?
4. List metadata needed to reproduce training.
5. Distinguish a bug, invalid input and unavailable dependency.

**Hindi anchor:** अपवाद, सत्यापन, परीक्षण, पुनरुत्पादन, निर्भरता.