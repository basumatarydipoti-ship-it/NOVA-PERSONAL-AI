# NOVA V3.0 → V4.0 production-readiness roadmap

This roadmap distinguishes completed software engineering from real model
training and production-candidate evidence. A passing CI run does not prove
that NOVA has been trained or is ready to replace Gemini.

## Current status (2027-01-02)

| Version / item | Status | What is actually finished |
| --- | --- | --- |
| V3.0 | 🟢 GREEN | Software milestone acceptance suite passed (run 53230353527). This validates integration tests, not trained-model readiness. |
| V3.1 | 🟡 IMPLEMENTED; CI PENDING | Architecture/config/tokenizer/data contracts and checkpoint compatibility freeze are implemented with deterministic fingerprints and tests. Mark GREEN only after the full CI run passes. |
| V3.2 | ⚪ NOT COMPLETE | A real, reviewed Hindi-English training corpus and its provenance/licence/leakage audit are still required. |
| V3.3 | ⚪ NOT COMPLETE | No real independent base-model training run is evidenced yet. |
| V3.4 | ⚪ NOT COMPLETE | Real conversation/instruction fine-tuning and quality evaluation remain. |
| V3.5 | ⚪ NOT COMPLETE | Neural-memory integration and real recall/conflict benchmarks remain. |
| V3.6 | ⚪ NOT COMPLETE | End-to-end reasoning/tool-use integration and task benchmarks remain. |
| V3.7 | ⚪ NOT COMPLETE | Real adversarial, privacy, security and recovery reviews remain. |
| V3.8 | ⚪ NOT COMPLETE | Deployment-hardware and realistic-load latency optimization remain. |
| V3.9 | ⚪ NOT COMPLETE | Real shadow-mode comparisons and rollback rehearsal remain. |
| V4.0 release-gate code | 🟢 GREEN | Evidence-gate implementation and its unit tests are committed; Original Brain CI run 53230662570 completed successfully. |
| V4.0 independent production candidate | 🔴 NOT READY | Real training, benchmark results, reviews, and explicit owner approval have not been supplied. Gemini remains in production. |

## V3.1 implementation

`architecture_freeze.py` now defines the V2 decoder architecture identifier,
reproducible model configuration, byte/BPE tokenizer definition and policy,
Hindi-English language scope, and approved-corpus contract. It generates
canonical SHA-256 fingerprints, validates tamper/schema/compatibility rules,
atomically persists a freeze manifest without overwriting by default, and
verifies checkpoint architecture/config/tokenizer compatibility. Tests cover
these contracts. This is an architecture/configuration freeze for the current
research reference profile; it is not a claim that model dimensions are the
final trained scale or that a trained checkpoint exists.

## Milestones and required evidence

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

CI run 53230662570 completed successfully on the original-brain branch. It
proves the release-gate tests pass. Synthetic test fixtures do not constitute
a trained model, a real corpus, real benchmark results, human evaluation, or
a security review. Those evidence items must be produced by actual work and
must not be fabricated to turn the status green.

## Production rule

Keep the current Gemini-backed production runtime unchanged until a real
independent candidate passes every V4.0 evidence requirement and Master
explicitly approves a controlled replacement with a tested rollback path.
