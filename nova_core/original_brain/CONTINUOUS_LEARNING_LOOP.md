# NOVA continuous study loop

This module is the first executable practice cycle for the isolated original brain.

## Cycle

1. Import only JSONL records with `approved_for_study: true`, source URL, licence label, language and stable material ID.
2. Build source-grounded practice prompts from approved material.
3. Store answers and transparent keyword-coverage scores in SQLite.
4. Prioritise unseen tasks and then tasks with low latest scores.
5. Export progress for review and future curriculum planning.

## Important limits

- Keyword coverage is not semantic understanding and must not be represented as a model-quality benchmark.
- This module does not autonomously fetch or approve external content.
- It does not yet call a generative tutor, generate independently verified held-out exams, or run neural weight updates.
- Neural training still requires a separate corpus with explicit `approved_for_training: true`, clean train/eval separation, and existing validation. Promotion remains a separate owner-approved action.
- No production service, Gemini integration, model registry promotion, or deployment is touched.

## Run

```bash
python -m nova_core.original_brain.learning_loop \
  --database artifacts/study-loop.sqlite3 \
  --approved-materials approved-study-materials.jsonl \
  --output artifacts/study-cycle-report.json
```

Each record in the material file must include `material_id`, `title`, `text`, `source_url`, `license`, `language`, and `approved_for_study: true`.
