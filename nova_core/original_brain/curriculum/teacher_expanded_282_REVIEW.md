# Expanded curriculum review packet

Status: PENDING OWNER REVIEW. This file is a review manifest, not training approval.

Source files:
- teacher_batch_001.jsonl
- teacher_batch_002_massive.jsonl
- teacher_batch_003_massive_hindi.jsonl

Source lessons: 94
Expanded examples: 282
Language balance: 141 English, 141 Hindi
Domains: math, reasoning, coding, science, solar_engineering, conversation, language, business

Expansion:
1. Concept explanation prompt/response.
2. Worked-example prompt/response.
3. Practice prompt/reference-answer pair.

Every expanded row retains source_lesson_id, source_batch, domain, language and author/provenance metadata. Every row remains:
- approved_for_training: false
- approved_for_evaluation: false
- owner_review_required: true
- review_status: pending_owner_review

Important quality note:
The 282 rows are mechanically expanded from 94 authored lessons; they are not 282 independently authored lessons. Some pairs intentionally reuse the same source explanation. Review technical accuracy, Hindi fluency, ambiguity, answer completeness, duplicate/near-duplicate content and domain balance before training.

Recommended next step:
Review this packet, correct weak examples, then explicitly approve a versioned snapshot for the next isolated supervised-training run. Keep the final held-out challenge set separate and do not use it for training or curriculum editing.
