# NOVA 24/7 study preparation service

This service is the first always-on layer for the isolated original brain. It is
not an autonomous tutor and must not be described as continuous neural learning.

## What it does
- Runs as a supervised background process and restarts after an unexpected exit.
- Polls a local approved-material inbox every five minutes.
- Imports only JSONL rows accepted by `ContinuousLearningLoop`, including the
  explicit `approved_for_study: true` marker, HTTPS provenance, Hindi/English
  language marker, and supported licence.
- Uses SQLite for durable material, task, and attempt records.
- Writes an atomic heartbeat/state report after each cycle.
- Stops cleanly on SIGTERM/SIGINT.

## What it does not do
- It does not download or approve content.
- It does not generate its own answers or semantically grade them.
- It does not train neural weights, promote checkpoints, access production, or
  change the Gemini-backed service.

## Local smoke test
```bash
python -m nova_core.original_brain.learning_daemon --once \
  --database /tmp/nova-study/study.sqlite3 \
  --approved-dir /tmp/nova-study/approved \
  --state-file /tmp/nova-study/state.json
```

## Linux systemd deployment
Review and adapt `deploy/nova-learning-daemon.service` for the actual host,
install it as `/etc/systemd/system/nova-learning-daemon.service`, ensure the
`nova` service account owns `/var/lib/nova`, then run:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now nova-learning-daemon
sudo systemctl status nova-learning-daemon
journalctl -u nova-learning-daemon -f
```

Do not deploy this unit to the production NOVA service. Use a separate isolated
host or VM. The unit's CPU and memory limits are conservative starting points,
not guarantees; tune them to the host. The process is 24/7-capable only while
the host is available and powered.


## V2 student inference

The teacher/student cycle now loads `inference_v2.V2InferenceEngine` and requires a `nova_v2_rope_rmsnorm_swiglu` checkpoint. It no longer attempts to load a V1 checkpoint through the V1 inference engine. The V2 engine provides bounded autoregressive sampling with temperature, top-k, top-p, and repetition penalty controls. Unit tests cover V2 checkpoint loading, generation bounds, and rejection of legacy checkpoints. This is an architecture integration fix, not evidence that the untrained student can answer accurately.

## Isolated teacher/student cycle (opt-in, one cycle)

The separate `teacher_student_cycle.py` module can use a Gemini tutor to create
one source-grounded question, let a selected original-brain checkpoint answer,
and ask the tutor to critique that answer. It writes a review package only.
Every generated record has `approved_for_training: false` and
`review_status: pending_owner_review`.

Gemini is disabled by default. To run a single cycle, the isolated host must
have a separately provisioned API key and model name in
`NOVA_ORIGINAL_BRAIN_GEMINI_API_KEY` and
`NOVA_ORIGINAL_BRAIN_GEMINI_MODEL`, and the operator must explicitly pass
`--enable-gemini-teacher`. Never copy production NOVA credentials into this
environment. The call is an external API request and may incur provider charges.

Example:

```bash
python -m nova_core.original_brain.teacher_student_cycle \
  --enable-gemini-teacher \
  --checkpoint /var/lib/nova/candidates/student.pt \
  --materials /var/lib/nova/approved/materials.jsonl \
  --output /var/lib/nova/review/teacher-cycle.json
```

This module does not yet run continuously from the daemon, automatically admit
teacher output into a training corpus, perform neural weight updates, or promote
a model. Those remain separate gated stages. The daemon and systemd unit are
not deployed; an isolated always-on host is still required.


## Bounded feedback-and-revision cycle

The opt-in V2 teacher/student cycle now asks the student for an initial answer,
requests a source-grounded critique, and makes at most one revision attempt by
default. The tutor scores the revised answer and the report records initial
score, final score, score change, and each attempt. This provides a measurable
practice signal, not proof of learning: the student is still a small model and
the tutor's score can be noisy. Every record remains pending owner review.

The supervisor also stores source-file and checkpoint SHA-256 fingerprints for
completed tutor runs. With teacher mode enabled, unchanged inputs are skipped
on later polling cycles to avoid repeatedly paying for identical tutor calls.
Changing the approved material file or student checkpoint permits a new run.
Failed runs are not marked complete. This does not cap total API spend across
many distinct inputs; keep teacher mode off unless the owner explicitly accepts
the external API cost.

## Study supervisor orchestration

`study_supervisor.py` coordinates repeated approved-material intake and
practice-task preparation, writes an auditable `supervisor-latest.json`
heartbeat, and can optionally run the V2 teacher/student cycle. The default
mode makes no external API calls. Teacher mode requires both an explicit
`--enable-gemini-teacher` flag and separately provisioned
`NOVA_ORIGINAL_BRAIN_GEMINI_API_KEY` / `NOVA_ORIGINAL_BRAIN_GEMINI_MODEL`
environment variables. The systemd unit intentionally does not enable teacher
mode.

One-cycle smoke test:

```bash
python -m nova_core.original_brain.study_supervisor --once \
  --database /tmp/nova-study/study.sqlite3 \
  --approved-dir /tmp/nova-study/approved \
  --report-dir /tmp/nova-study/reports
```

To install the isolated supervisor on a separate host, review
`deploy/nova-study-supervisor.service`, install it as
`/etc/systemd/system/nova-study-supervisor.service`, provision the `nova`
account and writable `/var/lib/nova` directory, then run:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now nova-study-supervisor
sudo systemctl status nova-study-supervisor
journalctl -u nova-study-supervisor -f
```

This is code and a deployment unit only. No host has been provisioned and no
service has been started. The supervisor does not autonomously answer or
semantically grade practice, does not auto-approve teacher output, and does
not run neural training. Candidate preparation remains a separate manual,
owner-approved pipeline.

## Owner-approved candidate training

`approved_training_runner.py` is the next isolated stage. It reads a V2
base checkpoint, a training JSONL file, and a separate approval manifest.
Training fails closed unless the manifest contains `owner_approved: true`,
the manifest SHA-256 matches the exact dataset bytes, and the requested stage
is `conversation` or `instruction`. It trains a new candidate checkpoint
without overwriting the base checkpoint and writes a report. Promotion is
never attempted.

Example approval manifest (the hash must be calculated after finalising the
reviewed dataset):

```json
{
  "owner_approved": true,
  "dataset_sha256": "REPLACE_WITH_EXACT_SHA256",
  "training_stage": "instruction"
}
```

Example invocation:

```bash
python -m nova_core.original_brain.approved_training_runner \
  --dataset /var/lib/nova/reviewed/approved-training.jsonl \
  --manifest /var/lib/nova/reviewed/approval.json \
  --base-checkpoint /var/lib/nova/candidates/student.pt \
  --candidate-checkpoint /var/lib/nova/candidates/candidate-next.pt \
  --report /var/lib/nova/reports/candidate-next.json \
  --device cpu --epochs 1
```

The training dataset must pass the existing provenance/licence/split validator
and include three disjoint splits: `train` for gradient updates, `validation` for early stopping/model selection, and `eval` for final held-out measurement only. Source URLs, normalized text, and user prompts must not cross splits. The final `eval` split is never used to select the best epoch. The owner approval is a deliberate
local manifest step; teacher output is never auto-approved. Candidate evaluation
and promotion remain separate gates. This runner is not connected to the
24/7 daemon and does not make the system autonomous by itself.


## Candidate train/evaluate/compare pipeline

`candidate_pipeline.py` composes the owner-approved training runner with
V2 held-out response-loss evaluation for the baseline and candidate. Both
models are measured on the same exact dataset file and stage. Results are
recorded in the experiment tracker and a comparison report is written.

The current orchestration checks one supervised benchmark (conversation OR
instructions) per run. It does not satisfy the full five-benchmark release
gate, and it never promotes or deploys a checkpoint. A candidate marked
eligible is only eligible for human review.

Example:

```bash
python -m nova_core.original_brain.candidate_pipeline \
  --dataset /var/lib/nova/reviewed/approved-training.jsonl \
  --manifest /var/lib/nova/reviewed/approval.json \
  --base-checkpoint /var/lib/nova/candidates/student.pt \
  --candidate-checkpoint /var/lib/nova/candidates/candidate-next.pt \
  --training-report /var/lib/nova/reports/training.json \
  --comparison-report /var/lib/nova/reports/comparison.json \
  --tracker-db /var/lib/nova/experiments.sqlite3 \
  --device cpu --epochs 1
```

This is a manually invoked pipeline at present; the daemon does not invoke it.

## Five-domain held-out benchmark suite

`benchmark_suite.py` compares a baseline and candidate V2 checkpoint on five
separate, owner-curated eval files: language, conversation, knowledge,
instructions, and reasoning. Every file must contain approved records in its
`eval` split and use either the conversation or instruction training format.
The evaluator checks each pair against the exact same dataset and records
response-token loss/perplexity in the experiment tracker. Missing domains or
reusing one file for multiple domains fail closed.

The suite is invoked from Python with `evaluate_benchmark_suite`, supplying
`benchmark_datasets` and `benchmark_stages` dictionaries keyed by all five
domain names. It writes a JSON comparison report. This is a measurement gate,
not a capability certificate: low loss does not prove factual accuracy,
reasoning correctness, coding ability, or real-world solar expertise. Dataset
curation and semantic/task-based scoring remain necessary. The suite never
promotes or deploys a model.


## Local V2 practice attempts

`practice_runner.py` loads the isolated V2 checkpoint and generates bounded
answers for queued study tasks. It records each attempt with the checkpoint
SHA-256, source URL, task ID and timestamp in a separate SQLite table and writes
a JSON review package. The same task/checkpoint pair is not generated twice.
Attempts are marked `pending_semantic_review`; they are not inserted into the
keyword-graded attempt table, are not automatically scored, and cannot enter
training. A new checkpoint hash allows a fresh attempt.

The study supervisor invokes this local runner when `--checkpoint` is supplied,
even with Gemini teacher mode disabled. Without a checkpoint it continues to
ingest approved study material and prepare tasks only. The V2 model may be
untrained and produce gibberish; generated text is only a practice attempt,
not evidence of understanding. Semantic review and owner approval are still
required before any data can be considered for training.


## Opt-in semantic practice evaluation

`practice_evaluator.py` provides a source-grounded semantic review adapter.
It asks an explicitly supplied teacher to assess correctness, completeness,
unsupported claims and evidence, rather than treating keyword overlap as
understanding. Its JSON schema is validated fail-closed. The practice runner
stores the evaluation separately from keyword-scored attempts and marks it
`pending_owner_review`; even a high score does not set
`approved_for_training` or start training.

The supervisor wires this evaluator to the Gemini teacher only when
`--enable-gemini-teacher` is explicitly passed and isolated credentials are
configured. This causes external tutor API requests and may incur costs.
Without that flag, local V2 practice remains ungraded and makes no external
calls. Teacher judgements can be wrong, so their scores are review signals,
not ground truth. No Gemini requests were made while implementing this code.


## Correction-to-training dataset export

`review_dataset_builder.py` is the manual bridge from reviewed practice to
candidate training data. It accepts JSONL records only when each record has
`owner_approved: true`, `review_status: "approved"`, a corrected answer,
HTTPS source provenance, an allowlisted licence, a valid student checkpoint
fingerprint, and an explicit split label. The export requires train,
validation, and eval records; it never invents missing examples or splits.
The CLI also requires `--owner-approved`, a separate explicit confirmation
for creating the export and its SHA-256-bound training manifest.

Example review row fields:

```json
{
  "attempt_id": "unique-attempt-id",
  "task_id": "solar-topic-1",
  "prompt": "Explain photovoltaic conversion.",
  "corrected_answer": "Owner-reviewed corrected answer grounded in the source.",
  "source_url": "https://example.org/source",
  "license": "CC-BY-4.0",
  "checkpoint_sha256": "64-character-checkpoint-sha256",
  "split": "train",
  "review_status": "approved",
  "owner_approved": true
}
```

Run the exporter:

```bash
python -m nova_core.original_brain.review_dataset_builder \\
  --reviews /var/lib/nova/review/owner-reviewed.jsonl \\
  --output /var/lib/nova/reviewed/candidate-training.jsonl \\
  --manifest /var/lib/nova/reviewed/approval.json \\
  --owner-approved
```

Inspect every exported row, verify that the three splits are genuinely
independent (not merely labelled differently), and recheck source rights before
using the manifest with `approved_training_runner.py`. The exporter does not
train, and the manifest does not authorize promotion or deployment. A review
score alone can never generate an approved training row.


## Integrated candidate training plus five-domain gate

`reviewed_candidate_release.py` connects the owner-approved correction export
to isolated candidate training and the five-domain held-out benchmark suite.
It requires the owner-approved dataset manifest, a separate base checkpoint,
five distinct benchmark files (conversation, instructions, mathematics,
reasoning, and practical tasks), and explicit `--owner-approved` confirmation.
The training dataset cannot be reused as a benchmark, and identical file
content hashes are rejected. Each benchmark stage must be declared.

Example CLI shape:

```bash
python -m nova_core.original_brain.reviewed_candidate_release \\
  --dataset /var/lib/nova/reviewed/candidate-training.jsonl \\
  --manifest /var/lib/nova/reviewed/approval.json \\
  --base-checkpoint /var/lib/nova/checkpoints/baseline.pt \\
  --candidate-checkpoint /var/lib/nova/checkpoints/candidate.pt \\
  --training-report /var/lib/nova/reports/training.json \\
  --tracker-db /var/lib/nova/experiments.sqlite \\
  --report /var/lib/nova/reports/five-domain-release.json \\
  --language-dataset /var/lib/nova/benchmarks/language.jsonl --language-stage instruction \\
  --conversation-dataset /var/lib/nova/benchmarks/conversation.jsonl --conversation-stage conversation \\
  --knowledge-dataset /var/lib/nova/benchmarks/knowledge.jsonl --knowledge-stage instruction \\
  --instructions-dataset /var/lib/nova/benchmarks/instructions.jsonl --instructions-stage instruction \\
  --reasoning-dataset /var/lib/nova/benchmarks/reasoning.jsonl --reasoning-stage instruction \\
  --owner-approved
```

This command performs real training, so it is not run automatically by the
supervisor or CI. Review all records, source rights, split independence,
benchmark quality, hardware capacity and the candidate/base paths before
running it. The five-domain gate measures response loss/perplexity only; it
does not establish correctness or general intelligence. Passing qualifies a
candidate for human release review only. Promotion and production deployment
remain separate actions requiring separate owner approval.


## Human review queue for generated practice

Use `owner_review.py` to inspect the isolated brain's generated answers and
record a corrected answer supplied by the owner. Listing is read-only:

```bash
python -m nova_core.original_brain.owner_review \\
  --database /var/lib/nova/study.sqlite3 --list
```

Approval requires the exact task ID, checkpoint SHA-256, a human-supplied
corrected answer, a declared split, and the explicit `--owner-approved` flag:

```bash
python -m nova_core.original_brain.owner_review \\
  --database /var/lib/nova/study.sqlite3 \\
  --task-id 'solar-1:0' \\
  --checkpoint-sha256 '<64-character-checkpoint-sha256>' \\
  --corrected-answer 'Owner-written corrected explanation grounded in the source.' \\
  --split train \\
  --output /var/lib/nova/review/owner-reviewed.jsonl \\
  --owner-approved
```

The corrected answer is not generated by the evaluator; it must be supplied and
approved by the owner. This step marks the review as approved and writes a
review-export candidate only. The dataset builder separately requires all
three splits and a second explicit export confirmation. Check split independence
before export. Neither action starts training.


## Adaptive curriculum from owner-reviewed results

When approving a generated attempt, the owner may add `--score 0..100`.
Only scores attached to a review whose database status is `approved` influence
the adaptive planner. Teacher scores on pending reviews are ignored. The
planner prioritises low-scoring concepts for reinforcement, medium scores for
practice with a new example, and high scores for harder transfer questions.
Unreviewed attempts remain unreviewed; they are not automatically treated as
failures.

Generate a plan:

```bash
python -m nova_core.original_brain.adaptive_curriculum \\
  --database /var/lib/nova/study.sqlite3 \\
  --output /var/lib/nova/reports/adaptive-curriculum.json
```

This produces study priorities only. It does not fetch resources, generate
questions, grade answers, train weights or promote a checkpoint. Review
scores are useful human signals, not a complete measure of intelligence.

