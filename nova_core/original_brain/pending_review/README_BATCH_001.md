# Curriculum seed batch 001 — owner review required

This file contains 18 AI-authored draft conversations: one English and one Hindi/Hinglish example for each of nine curriculum domains.

**These records are not approved for training.** They remain in `pending_review/`, use `approved_for_training: false` and `split: pending_review`. The production and research training workflows must not consume this file.

## Review checklist

For each record, check:
- Is the answer factually correct and sufficiently complete?
- Is the explanation natural in its language? Hindi drafts are Romanized Hindi/Hinglish; Devanagari variants can be authored separately after review.
- Does the answer teach the intended skill rather than merely state a conclusion?
- Are assumptions and limitations clear?
- Is the safety boundary appropriate for real-world engineering, legal, finance or destructive actions?
- Is the record distinct from existing examples and other records in this batch?

## Review outcomes

- Accept only after an actual human review; set `approved_for_training: true` only after that review.
- Keep records pending if uncertain.
- Edit or reject incorrect, weak, repetitive or unnatural records.
- Do not assign train/validation/eval splits until review and deduplication are complete.
- Before adding accepted records to the main corpus, attach a valid provenance and rights basis. Do not invent a license or claim external source permissions.

## Batch summary

- 18 records total
- 9 English and 9 Hindi/Hinglish
- 9 domains: conversation, reasoning, maths, coding, science, solar operations, business/finance, land/legal due diligence, and safety/security
- 0 records approved for training
