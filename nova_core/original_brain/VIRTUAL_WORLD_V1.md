# NOVA Virtual Practice World v1

This is an isolated practice simulator for the original brain. It runs without
Gemini or any external teacher.

## First worlds
- Mathematics: seeded arithmetic with deterministic answer keys.
- Solar engineering: idealized kW × equivalent full-power hours × days exercises.
  The prompt explicitly says to ignore losses; this is not a production forecast.
- Reasoning: evidence, assumption, and uncertainty classification.

Every domain is generated in English and Hindi. Tasks are deterministic from
the seed, so a run can be reproduced. Answers can be graded mechanically.

## Run locally

```bash
python -m pytest tests/test_virtual_world.py
python - <<'PY'
from nova_core.original_brain.virtual_world import build_world, world_report, export_reference_lessons
tasks = build_world(seed=20270102, tasks_per_cell=100, level=1)
print(world_report(tasks))
print(export_reference_lessons(tasks, "artifacts/virtual_world_lessons.jsonl"))
PY
```

## Training boundary

Exported lessons are deliberately marked `approved_for_training: false` and
`owner_review_required: true`. This simulator does not silently train a
checkpoint, change production, call Gemini, or promote a candidate. A separate
review and training workflow must consume reviewed records. Candidate quality
must be checked on independent held-out challenges before any promotion.

## Known limitations

This first version is a narrow task generator, not a 3D game or a general
physical simulator. It tests exact arithmetic and simple classification. It
does not establish semantic understanding, engineering competence, or
real-world project feasibility. Future worlds should add verified circuit,
energy-yield, finance, land-risk, coding, and multi-step planning simulations.
