# NOVA V3.0 → V4.0 production-readiness roadmap

This roadmap defines the work between the V3.0 software milestone and a V4.0
independent-brain production candidate. It does not mark unperformed model
training or human reviews as complete.

## Milestones

| Version | Required work | Completion evidence |
| --- | --- | --- |
| V3.1 | Freeze model architecture, tokenizer and data contracts | Reproducible configs and checkpoint lineage |
| V3.2 | Build a lawful, reviewed Hindi-English training corpus | Provenance, licence review, deduplication and leakage audit |
| V3.3 | Train the independent base model | Real training run, checkpoint hash, loss curves and reproducibility record |
| V3.4 | Conversation and instruction fine-tuning | Separate train/validation/test sets and response-quality evaluations |
| V3.5 | Memory and retrieval integration | Recall, precision, conflict and stale-memory benchmarks |
| V3.6 | Reasoning and tool-use integration | Multi-step task, tool-selection, observation and authorization tests |
| V3.7 | Reliability and adversarial hardening | Hindi/English red-team, privacy, prompt-injection and recovery reports |
| V3.8 | Hardware and latency optimization | Benchmarks on the intended deployment hardware under realistic load |
| V3.9 | Shadow-mode comparison and rollback rehearsal | Real task comparisons against the current Gemini-backed runtime; no production writes |
| V4.0 | Independent production candidate | Complete V4 evidence gate, human review and explicit owner approval |

## V4.0 evidence gate

`v4_release_gate.py` checks real checkpoint, tokenizer, training and held-out
dataset hashes; a training-run identifier; Hindi, English and mixed-language
benchmarks; multi-turn, knowledge, reasoning, memory, tool, coding, latency
and recovery benchmarks; provenance, human, privacy, security, authorization,
rollback and hardware reviews; independent inference; production isolation;
and fallback/rollback verification.

The gate is intentionally evidence-only. A passing result means eligible for
Master review. It never promotes a checkpoint, deploys a service, changes
production routing, or approves removal of Gemini. Owner approval is rejected
by the gate because approval must be a separate explicit decision.

## What CI can and cannot prove

CI can prove the release-gate code and its tests behave as expected. Synthetic
test fixtures do not constitute a trained model, a real corpus, real benchmark
results, human evaluation, or a security review. Those evidence items must be
produced by actual work and must not be fabricated to turn the status green.

## Production rule

Keep the current Gemini-backed production runtime unchanged until a real
independent candidate passes every V4.0 evidence requirement and Master
explicitly approves a controlled replacement with a tested rollback path.