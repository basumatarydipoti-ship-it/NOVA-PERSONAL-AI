# NOVA private Hindi-English curriculum expansion specification

Status: research specification; not a dataset and not training approval.

## Objective

Build a substantially broader, higher-quality corpus for NOVA's private original brain. The corpus is for one owner's private assistant, not a public product. Hindi and English are the only target languages.

## Coverage targets

Initial expansion target: at least 100 reviewed examples per language for each primary domain below (at least 1,800 examples total). These are targets, not a reason to accept weak or repetitive examples. If a domain cannot meet the quality bar, report the shortfall rather than padding it.

1. Conversation and assistant interaction: context tracking, clarification, concise and detailed answers, corrections, uncertainty, tone adaptation, multi-turn continuity.
2. Reasoning: evidence evaluation, causal reasoning, planning, trade-offs, error detection, counterexamples, multi-step problem solving.
3. Mathematics: arithmetic, percentages, ratios, algebra, geometry, units, estimation, checking calculations, word problems.
4. Coding and computing: Python, JavaScript, APIs, databases, debugging, tests, security fundamentals, reading logs and explaining code.
5. Science and engineering: physics, electricity, energy, measurement, systems, scientific method, interpreting results and uncertainty.
6. Solar project operations: PV fundamentals, inverters, strings, protection, generation estimates, weather, grid/export, O&M, fault diagnosis, safety boundaries.
7. Business and project finance: cash flow, budgets, project economics, debt/equity, SPVs, investor rights, sensitivity analysis, risk and due diligence.
8. Land and legal due diligence: title chain, ownership, encumbrances, access, lease clauses, approvals, grid/road documents, dispute checks and professional review.
9. Safety, privacy and operational security: permissions, credentials, backups, rollback, data handling, authorization, tool boundaries and consequential-action confirmation.

## Language balance

- Maintain separate English and Hindi coverage targets for every primary domain.
- Hindi examples may use natural Devanagari Hindi and natural Romanized Hindi/Hinglish. Record the script/style explicitly in metadata; do not count a translated duplicate as a new independent example.
- Include realistic code/math notation where it is part of the task, while keeping the explanation in the target language.
- Avoid unnatural word-for-word translations. Review both language versions independently.

## Example diversity

For each domain and language, aim for a balanced mixture:
- 25% direct questions and factual explanations.
- 25% multi-step problems requiring a worked explanation.
- 20% realistic scenarios and decision support.
- 15% multi-turn follow-ups, corrections and context retention.
- 15% adversarial or edge cases: ambiguity, missing evidence, conflicting facts, mistakes and uncertainty.

These proportions are planning targets. Keep examples realistic and avoid duplicating the same answer with superficial wording changes.

## Required record metadata

Every candidate record should include:
- stable record ID;
- source title and source URL (or clearly marked original-authored source);
- exact license and license URL / rights basis;
- language and script style;
- one primary domain and optional secondary tags;
- task type and difficulty;
- split (train, validation or eval);
- approval status and reviewer;
- messages with explicit roles;
- provenance notes for any adapted source.

Do not invent a license. Do not ingest copyrighted text without a valid rights basis. Do not include personal secrets, credentials, or private third-party data.

## Quality gates

A human reviewer must check:
1. factual correctness and whether the answer addresses the question;
2. reasoning validity and calculation correctness where relevant;
3. language naturalness and terminology;
4. uniqueness and meaningful diversity;
5. clear uncertainty and no fabricated sources or claims;
6. safe handling of real-world engineering, legal and financial questions;
7. metadata, provenance and license completeness.

Reject or revise examples that are vague, misleading, duplicated, overconfident, internally inconsistent or too short to teach the intended skill.

## Evaluation design

- Preserve the existing held-out evaluation records; never move them into training.
- Create validation only from approved training-pool records using a deterministic, documented split.
- Keep a second, owner-reviewed challenge set that is not used for tokenizer fitting, training, tuning or curriculum selection.
- Report per-domain and per-language scores, not only one aggregate loss.
- Evaluate generated answers for correctness, completeness, reasoning, language quality, calibration and instruction following.
- Include unseen prompts and multi-turn conversations. A low loss alone is not a pass.
- Keep tokenizer fitting restricted to training records.
- Compare each candidate against the previous baseline on the same held-out prompts and seeds.

## Release rule

No automatic promotion. A candidate must pass unit tests, data leakage checks, held-out domain evaluations, generation review and rollback checks. Keep candidate artifacts isolated. Production Gemini stays in place until the owner explicitly approves a proven replacement.

## Current diagnostic warning

The existing keyword audit is only a rough coverage signal. It can miss semantically relevant examples and can falsely match incidental words. It must not be used to auto-label, approve, split or train records. Human review remains mandatory.
