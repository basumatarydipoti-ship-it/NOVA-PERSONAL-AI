# NOVA continuous study loop

This module is the first executable practice cycle for the isolated original brain.

## Cycle

1. Import only JSONL records with `approved_for_study: true`, source URL, licence label, language and stable material ID.
2. Build source-grounded practice prompts from approved material.
3. Store answers and transparent keyword-coverage scores in SQLite.
4. Prioritise unseen tasks and then tasks with low latest scores.
5. Export progress for review and future curriculum planning.

## Adaptive exercise progression

The study supervisor also calls `adaptive_exercises.py` after each practice cycle.
It creates a stable follow-up task only when a practice review row is explicitly
marked `approved` by the owner:

- Owner score 0–59: remedial explanation and core-term practice.
- Owner score 60–79: application to a new hypothetical example.
- Owner score 80–100: transfer/challenge question with a counterexample and evidence gap.

Pending teacher scores and unreviewed answers do not unlock progression. Exercise
prompts are deterministic templates based on approved source material; they are
not generated answer keys and do not establish mastery. Repeated supervisor cycles
are idempotent for the same parent task and progression level.

Run one generation pass with:

```bash
python -m nova_core.original_brain.adaptive_exercises \
  --database artifacts/study-loop.sqlite3 \
  --output artifacts/adaptive-exercises.json
```


## Evidence alignment and independent references

Each isolated practice answer now receives two separate reports:

1. `evidence_verifier.py` checks sentence-level lexical overlap with the approved source used for the exercise and stores the evidence excerpts.
2. `independent_reference_check.py` checks whether each answer sentence also has lexical overlap in at least two distinct HTTPS domains already present in the approved study-material library. Multiple URLs on the same hostname count only once.

These reports are deliberately conservative and are not semantic fact-checking. Distinct domains may repeat the same underlying material; copied content can look corroborated; paraphrases and valid reasoning can be missed; contradictions are not detected. A claim with no match is unverified, not automatically false. Neither report can approve a source, mark an answer correct, approve training data, or promote a model.

No new web retrieval or external API call is performed by these checks. They only inspect the locally stored, previously approved study material.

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

## Held-out task challenge runner

`heldout_challenge.py` runs a V2 inference engine against a separate JSONL challenge set. Every row must be explicitly marked `approved_for_evaluation: true` and `split: "eval"`. Each task has a unique ID, prompt, expected answer, and either `exact_match` or `required_terms` grading mode. The expected answer is never included in the model prompt. Reports include task-level outputs, mechanical scores, aggregate pass rate, and a SHA-256 of the exact challenge file.

Example record:

```json
{"task_id":"solar-001","domain":"solar","split":"eval","approved_for_evaluation":true,"grading_mode":"required_terms","prompt":"What does a photovoltaic cell convert?","expected_answer":"sunlight into electrical energy","required_terms":["sunlight","electrical energy"]}
```

Run it with a checkpoint and a reviewed, held-out challenge file:

```python
from nova_core.original_brain.inference_v2 import V2InferenceEngine
from nova_core.original_brain.heldout_challenge import run_heldout_challenge

engine = V2InferenceEngine("candidate.pt")
report = run_heldout_challenge(
    engine=engine,
    dataset_path="heldout-challenge.jsonl",
    report_path="heldout-report.json",
)
```

This is a first mechanical challenge harness, not a semantic benchmark. Exact match is strict; required-term recall can reward an answer that mentions terms without explaining them correctly. Do not reuse challenge records in training or validation. The runner does not train, modify checkpoints, promote, or deploy anything.


### Held-out leakage audit

Pass all training and validation dataset paths through `comparison_dataset_paths` when calling `run_heldout_challenge`. The runner then fails closed if the challenge file has the same SHA-256 or if any normalized prompt/instruction appears in another dataset. If no comparison paths are supplied, the report marks the isolation audit as not performed. This detects exact prompt reuse only; it cannot detect paraphrase leakage or prove statistical independence.
 
## Bilingual challenge curriculum coverage gate

`challenge_curriculum.py` validates owner-curated held-out challenge packs across
seven domains: mathematics, reasoning, coding, science, solar engineering,
conversation, and language. Every requested domain must have at least one English
(`en`) and one Hindi (`hi`) evaluation task by default. Each record must also
declare `task_type` as `objective` or `short_answer`, and still pass the
existing owner-approval and `split: "eval"` checks.

This module checks coverage and metadata only. It does not create questions or
answer keys, certify their correctness, or approve data. A complete initial pack
therefore needs at least 14 separately curated tasks (one per domain/language
pair); more tasks are needed for meaningful evaluation.

Run:

```python
from nova_core.original_brain.challenge_curriculum import validate_challenge_curriculum
report = validate_challenge_curriculum("heldout-challenge.jsonl")
print(report)
```

The report includes domain, language, and task-type counts plus missing coverage.
All challenge records remain evaluation-only and must never enter training or
validation datasets.


## Optional semantic review for held-out short answers

The challenge runner now accepts a third grading mode, semantic_rubric. A row must include an owner-curated rubric and reference_context. Without an explicitly supplied evaluator callback, these tasks remain ungraded rather than being counted as failures. If a caller supplies an evaluator, the runner checks its response schema and stores the score, correctness label, feedback, missing points, unsupported claims, and evidence as a review pending owner approval.

Example row:

```json
{"task_id":"reason-hi-01","domain":"reasoning","language":"hi","task_type":"short_answer","split":"eval","approved_for_evaluation":true,"grading_mode":"semantic_rubric","prompt":"दिए गए प्रमाण से निष्कर्ष समझाओ।","expected_answer":"स्रोत के आधार पर अपेक्षित मुख्य निष्कर्ष।","rubric":"तर्क की वैधता, प्रमाण से जुड़ाव और छूटी हुई शर्तें जांचें।","reference_context":"यहां मालिक द्वारा स्वीकृत स्रोत का प्रासंगिक अंश।"}
```

The evaluator is an injected callback; no Gemini request or other external call is made by this module itself. Teacher-generated scores are not ground truth, cannot mark a task passed automatically, and cannot approve training data. Every semantic review remains pending_owner_review.


## Deterministic objective challenge grading

The held-out runner supports three additional objective modes. `numeric_tolerance` extracts a finite numeric answer and checks it against an owner-provided expected value with explicit absolute/relative tolerances. `multiple_choice` checks a clearly labelled A–Z response against the owner-provided correct option. `io_cases` compares predicted output lines against fixed expected outputs for owner-provided input/output examples. The latter does not execute generated code; it evaluates tracing and predicted outputs only. For actual code execution, use a separately hardened sandbox with strict resource and network isolation rather than running untrusted generated code in the evaluator process.

Each task still requires `approved_for_evaluation: true` and `split: eval`. Numeric tasks require `expected_numeric`; multiple-choice tasks require `options` and `expected_option`; I/O tasks require `test_cases` with expected_output strings. The grader reports transparent mechanical scores; these are not proof of broad competence.


## Isolated Python code execution

The optional python_execution grading mode runs each fixed input in a fresh Docker container through sandbox_execution.py. It requires an immutable preloaded image reference such as python@sha256:<64 lowercase hex characters> and a working Docker daemon. The runner refuses mutable tags and uses no network, no host mounts, a read-only root filesystem, a small temporary filesystem, memory/CPU/process limits, a non-root UID, dropped Linux capabilities, and no-new-privileges. A wall-clock timeout is enforced by the host runner. The evaluator does not install or pull images (--pull=never).

Example challenge fields (replace the digest placeholder with a verified immutable digest already present on the execution host):

    {"task_id":"coding-run-01","domain":"coding","language":"en","task_type":"objective","split":"eval","approved_for_evaluation":true,"grading_mode":"python_execution","prompt":"Write a Python program that reads two integers and prints their sum.","expected_answer":"A Python program that prints the sum.","sandbox_image_digest":"python@sha256:REPLACE_WITH_VERIFIED_64_HEX_DIGEST","test_cases":[{"input":"2 3\n","expected_output":"5"},{"input":"-4 9\n","expected_output":"5"}]}

This repository change does not provision Docker, download an image, start a daemon, or run untrusted code. The unit tests mock Docker; they verify command construction and timeout handling, not the security of a live host. Docker is an additional isolation layer, not a formal security proof; use a dedicated disposable host/VM for real submissions and keep the Docker daemon inaccessible to untrusted users.


## Challenge analytics by domain and language

The held-out challenge report now includes transparent summaries grouped by
`domain/language` and by grading mode. Mechanical pass rate and mean score
include only tasks with deterministic mechanical outcomes. Semantic teacher
scores are reported separately on a 0–100 scale and explicitly labelled as
pending owner review; they are never blended into mechanical pass rates.

This makes weak or missing coverage easier to spot without turning a small
sample into a claim of mastery. Empty groups have null rates rather than a
misleading zero. The report also preserves task-level outputs for inspection.

The analytics are diagnostics only: they do not generate tasks, approve data,
train weights, alter checkpoints, promote a model, or touch production. Small
samples, uneven task difficulty, and imperfect answer keys can distort scores.


## Failure analysis and next-practice recommendations

Every held-out challenge report now includes a remediation plan. It groups
mechanically failed tasks by domain and grading mode, then suggests a narrow
next practice step (for example, trace small coding inputs or practise a
calculation with new values). Ungraded semantic tasks are placed in a separate
human-review queue and are not counted as failures.

This is intentionally diagnostic rather than autonomous retraining. A failed
test can reflect a flawed prompt or answer key, not just a model weakness.
Recommendations do not create training labels, alter the held-out dataset,
change checkpoints, or approve any material. An owner must inspect the task,
reference and suggested next step before using it to shape practice or training.


## Fresh remediation practice variants

`remediation_practice.py` adds a narrow next step after diagnostic failure:
it creates new arithmetic practice values from explicitly owner-approved
templates. Each template supplies a prompt format, operation, language and
domain. Supported operations are addition, subtraction, multiplication and
integer division. Variants are deterministic for a fixed seed and are marked
`split: "practice"`, `approved_for_evaluation: false`, and
`approved_for_training: false`.

Example template:

```json
{"template_id":"math-en-add-01","practice_template_approved":true,"prompt_template":"Calculate {a} + {b}.","operation":"add","language":"en","domain":"mathematics"}
```

Generate a local JSONL practice file:

```bash
python -c 'from nova_core.original_brain.remediation_practice import write_numeric_practice_variants; print(write_numeric_practice_variants("approved-practice-templates.jsonl", "artifacts/remediation-practice.jsonl", variants_per_template=5))'
```

This is not an automatic answer-learning loop: it generates practice questions
and answer keys only for the four safe arithmetic operations. It does not
automatically run the model, grade responses, add examples to training, or
change evaluation sets/checkpoints. Fresh values reduce direct prompt
memorisation but do not establish transfer or mastery. Owner review of the
template remains necessary.
