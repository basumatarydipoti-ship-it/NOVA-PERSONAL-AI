# NOVA expanded curriculum — approved snapshot v1

Status: OWNER-APPROVED FOR ISOLATED TRAINING
Approval recorded: 2027-01-02

The owner explicitly approved proceeding with the expanded curriculum in this conversation. The pending review source files were preserved unchanged. Training uses only the versioned snapshot `teacher_expanded_282_approved_v1.jsonl`.

## Snapshot
- Source lessons: 94
- Derived supervised examples: 282
- English: 141
- Hindi: 141
- Training: 198 examples (66 source lessons)
- Validation: 42 examples (14 source lessons)
- Held-out evaluation: 42 examples (14 source lessons)
- Task types: 94 concept explanations, 94 worked examples, 94 practice solutions

## Domain distribution
- Solar engineering: 54
- Business: 48
- Mathematics: 30
- Reasoning: 30
- Coding: 30
- Science: 30
- Conversation: 30
- Language: 30

## Integrity controls
- All three derived examples from one source lesson stay in one split.
- No curriculum example is marked as final evaluation data.
- Provenance retains source lesson, source batch, author, language and domain.
- A documented private-training permission record is referenced by each row.
- The source pending-review JSONL and its review manifest remain unchanged.
- Training continues from the prior isolated V2 pretraining checkpoint.
- Candidate output is stored as an artifact only. No production deployment or promotion is attempted.

## Limitations
These 282 examples are mechanically derived from 94 lessons, not 282 independent authored lessons. This is a small first instruction-tuning set, not proof of broad capability. Generation quality and independent benchmarks must be inspected before any further training or promotion decision.
