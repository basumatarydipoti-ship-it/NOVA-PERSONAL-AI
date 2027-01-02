# NOVA V3.0 → V4.0 production-readiness roadmap

This roadmap distinguishes completed software engineering from real model
training and production-candidate evidence. A passing CI run does not prove
that NOVA has been trained or is ready to replace Gemini.

## Current status (2027-01-02)

| Version / item | Status | What is actually finished |
| --- | --- | --- |
| V3.0 | 🟢 GREEN | Software milestone acceptance suite passed (run 53230353527). This validates integration tests, not trained-model readiness. |
| V3.1 | 🟢 GREEN | Architecture/config/tokenizer/data-contract freeze tests passed in CI run 53231118946. The frozen profile is a research reference, not final trained scale. |
| V3.2 | 🟢 SOFTWARE ACCEPTANCE + CI GREEN | Existing provenance-aware dataset preparation and manifest audit are now exercised in the connected V3.2–V3.5 integration test. A real owner-reviewed corpus and rights review remain outstanding. |
| V3.3 | 🟢 SOFTWARE ACCEPTANCE + CI GREEN | Integration test performs a tiny V2 base-model training run and held-out evaluation from a synthetic fixture. A real approved corpus and meaningful training run remain outstanding. |
| V3.4 | 🟢 SOFTWARE ACCEPTANCE + CI GREEN | Integration test warm-starts conversation then instruction fine-tuning and checks held-out response-token evaluation. Real data and human response-quality evaluation remain outstanding. |
| V3.5 | 🟢 SOFTWARE ACCEPTANCE + CI GREEN | Integration test trains a semantic encoder, runs a retrieval benchmark, builds/loads an index and checks stale-index rejection. Real approved memory labels and representative recall/conflict benchmarks remain outstanding. |
| V3.6 | 🟡 SOFTWARE ACCEPTANCE ADDED; CI PENDING | Connected reasoning evidence, tool replanning, and explicit confirmation gate tested; real task benchmarks remain. |
| V3.7 | 🟡 SOFTWARE ACCEPTANCE ADDED; CI PENDING | Canary-leak and false protected-action-claim probes tested; comprehensive security review remains. |
| V3.8 | 🟡 SOFTWARE ACCEPTANCE ADDED; CI PENDING | Hardware inspection and read-only training-plan selection tested; target-hardware load and latency benchmarks remain. |
| V3.9 | 🟡 SOFTWARE ACCEPTANCE ADDED; CI PENDING | Offline hash-only shadow comparison and explicit research-registry rollback tested; real shadow data and operational rollback rehearsal remain. |
| V4.0 release-gate code | 🟢 GREEN | Evidence-gate implementation and its unit tests are committed; Original Brain CI run 53230662570 completed successfully. |
| V4.0 independent production candidate | 🔴 NOT READY | Real training, benchmark results, reviews, and explicit owner approval have not been supplied. Gemini remains in production. |

## V3.1 implementation

`architecture_freeze.py` defines the V2 decoder architecture identifier,
reproducible model configuration, byte/BPE tokenizer definition and policy,
Hindi-English language scope, and approved-corpus contract. It generates
canonical SHA-256 fingerprints, validates tamper/schema/compatibility rules,
atomically persists a freeze manifest without overwriting by default, and
verifies checkpoint architecture/config/tokenizer compatibility. CI run
53231118946 passed. This freezes the current research reference profile; it
does not claim final model dimensions or a trained production checkpoint.

## V3.2–V3.5 connected software acceptance

`test_v32_v35_integration.py` connects the existing modules without
reimplementing their responsibilities:

- V3.2: validates an approved-only Hindi/English corpus fixture and exact-byte
  dataset manifest, including source-group split isolation.
- V3.3: trains a small V2 model from scratch on that fixture, verifies the
  checkpoint handoff, and evaluates held-out documents.
- V3.4: fine-tunes the base checkpoint on conversation examples, then
  warm-starts instruction fine-tuning from the conversation checkpoint; both
  stages evaluate only assistant response tokens on held-out examples.
- V3.5: trains a separate semantic memory encoder, evaluates labelled
  retrieval, builds and reloads a semantic index, and verifies stale-index
  rejection after memory changes.

These are software integration tests using synthetic fixtures. They prove
that the code paths and checkpoint hand-offs work; they do not certify source
licences, corpus quality, real-language competence, useful model quality, or
replacement readiness. The CI status for this batch remains pending until the
new full workflow completes successfully.

## V3.6–V3.9 connected software acceptance

`test_v36_v39_integration.py` exercises the existing reasoning, agent,
adversarial evaluation, hardware planning and model registry modules, plus the
new `shadow_mode.py` comparison component:

- V3.6: evidence-ranked reasoning is connected to a bounded agent tool loop;
  unapproved protected actions wait for explicit confirmation.
- V3.7: deterministic canary-leak and false-execution-claim probes are checked.
  These are narrow heuristics, not a full security audit.
- V3.8: hardware detection and a CPU training plan are evaluated without
  starting training. Memory estimates explicitly exclude runtime overhead.
- V3.9: offline baseline/candidate responses are compared using hashes and
  aggregate metadata only; raw prompts and responses are not persisted.
  The existing model registry's explicit promotion and rollback are exercised
  as a local research operation only.

The shadow comparison component never routes production traffic, executes
tools, changes production data, or switches the live model. Synthetic tests
prove software behaviour only. They are not real red-team, deployment-hardware,
latency, shadow-quality or rollback-rehearsal evidence.

## Milestones and required real-world evidence

| Version | Required work | Completion evidence |
| --- | --- | --- |
| V3.1 | Freeze model architecture, tokenizer and data contracts | Reproducible configs and checkpoint lineage |
| V3.2 | Build a lawful, reviewed Hindi-English training corpus | Real provenance, licence/rights review, deduplication and leakage audit |
| V3.3 | Train the independent base model | Real training run, checkpoint hash, loss curves and reproducibility record |
| V3.4 | Conversation and instruction fine-tuning | Separate real train/validation/test sets and human response-quality evaluations |
| V3.5 | Memory and retrieval integration | Representative real recall, precision, conflict and stale-memory benchmarks |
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

CI run 53230662570 passed the V4 release-gate tests; CI run 53231122265
passed the V3.1 architecture-freeze tests; CI run 53231601783 passed the
V3.2–V3.5 integration tests. The V3.6–V3.9 integration test is awaiting CI.
Synthetic fixtures in the V3.2–V3.5 and V3.6–V3.9 integration tests do not constitute a real reviewed corpus, a meaningful
trained model, real benchmark results, human evaluation, or a security
review. Those evidence items must be produced by actual work and must not be
fabricated to turn the release status green.

## Production rule

Keep the current Gemini-backed production runtime unchanged until a real
independent candidate passes every V4.0 evidence requirement and Master
explicitly approves a controlled replacement with a tested rollback path.
