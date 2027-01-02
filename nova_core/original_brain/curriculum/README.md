# Teacher-authored curriculum batch 001

This is the first original Hindi-English teaching batch authored for NOVA's isolated original brain.

## Coverage

- Mathematics: ratios, unit conversion and proportional reasoning.
- Reasoning: premise checking, hidden assumptions and evidence requirements.
- Coding: Python functions, input validation and unit-safe calculations.
- Science: power versus energy and time-based calculations.
- Solar engineering: PV strings, DC nameplate capacity, inverter AC rating and DC/AC checks.
- Conversation: calibrated business communication and evidence-led responses.
- Language: precise technical reading and kWp/kWh distinction.

There are 14 lesson records: one English and one Hindi lesson in each domain. Every record includes a concept explanation, worked example, practice prompt, reference answer and common mistakes.

## Status and boundaries

- Original instructional content; no external source or licence is claimed.
- Curriculum records are marked `split: curriculum`, not train, validation or eval.
- `approved_for_training` and `approved_for_evaluation` are false.
- The records are not accepted by the neural training corpus validator as-is.
- No checkpoint was loaded or modified; no training or evaluation run occurred.
- No production service was accessed or changed.

## Next engineering steps

1. Expand each domain into multi-level lessons and varied exercises.
2. Build a curriculum-to-supervised-dataset compiler that creates distinct train and validation examples while keeping a separately authored held-out challenge set isolated.
3. Inspect the repository for an actual V2 base checkpoint and verify its tokenizer/config lineage.
4. Run a small CPU smoke-train only after the dataset has explicit owner approval and the base checkpoint is verified.
5. Compare baseline and candidate on the same untouched held-out challenge suite. Never promote automatically.
