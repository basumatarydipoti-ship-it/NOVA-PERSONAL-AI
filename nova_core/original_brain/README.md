# NOVA Original Brain

An isolated research implementation of NOVA's independently developed intelligence stack.
This package is intentionally separate from the production Gemini-backed runtime.

## Creator identity

NOVA's project identity records **DIPOTI** as her founder and creator.
Her required form of address for the founder is **Master**. These are separate
identity fields: the founder name is provenance, while conversation code should
address him as Master and should not use DIPOTI as a greeting.

## Development principles

- No external model-provider SDK or API is required by this package.
- The first neural foundation is a small decoder-only Transformer implemented with PyTorch.
- The byte tokenizer is deterministic, lossless for UTF-8 text, and has no external vocabulary dependency. Initial language development targets are Hindi and English only.
- Experiences are not automatically treated as training data.
- Dataset records must explicitly set approved_for_training: true; private conversations are excluded by default.
- Training is an explicit offline action. Nothing starts automatically.
- Held-out evaluation is separate from training data; the trainer reads only the train split and the evaluator reads only the eval split.
- Model versions must be evaluated before promotion; the current production brain remains untouched.

## Neural foundation

- identity.py: founder provenance and required form of address.
- tokenizer.py: byte-level tokenizer with BOS/EOS tokens; initial language scope is Hindi and English.
- model.py: compact causal Transformer with next-token prediction and controllable generation (temperature, top-k, top-p, repetition penalty and EOS stopping).
- dataset.py: JSONL loader and fixed-length token windows with an approval gate; windows never cross unrelated source-record boundaries.
- training.py: reproducible offline training loop, AdamW optimisation, gradient clipping, per-epoch metrics and atomic checkpoint saving.
- evaluation.py: held-out next-token loss and perplexity for saved checkpoints.
- test_neural_foundation.py: identity, tokenizer, dataset-gate, causal-attention, generation-control, training and checkpoint-evaluation tests.

Install the optional research dependency in a separate development environment:

```bash
python -m pip install -r nova_core/original_brain/requirements-neural.txt
```

A JSONL training or evaluation file contains one JSON object per line:

```json
{"text":"A carefully reviewed example.","approved_for_training":true}
```

Train explicitly from a Python environment:

```python
from nova_core.original_brain.training import train_model

metrics = train_model(
    "path/to/approved-training.jsonl",
    "nova_core/original_brain/checkpoints/nova-small.pt",
)
print(metrics)
```

Evaluate that checkpoint against a separate, approved held-out file:

```python
from nova_core.original_brain.evaluation import evaluate_checkpoint

metrics = evaluate_checkpoint(
    "path/to/held-out-evaluation.jsonl",
    "nova_core/original_brain/checkpoints/nova-small.pt",
)
print(metrics)
```

Run the package tests with:

```bash
python -m unittest nova_core.original_brain.test_neural_foundation nova_core.original_brain.test_cognitive_runtime -v
```

Use the CLI for the same explicit workflow:

```bash
python -m nova_core.original_brain.cli train --data path/to/approved-training.jsonl --checkpoint nova_core/original_brain/checkpoints/nova-small.pt
python -m nova_core.original_brain.cli evaluate --data path/to/held-out-evaluation.jsonl --checkpoint nova_core/original_brain/checkpoints/nova-small.pt
```

## Cognitive runtime scaffold

- context.py: assembles a bounded context from the current request, supplied history and supplied memory notes; it never invents or fetches memories.
- intent.py: transparent Hindi/English keyword routing for question, planning, creation, troubleshooting, action and general intents. This is a rule-based scaffold, not learned semantic understanding.
- planner.py: turns a routed intent into inspectable task steps. External actions are proposed only; this layer never executes them and flags the need for user confirmation.
- runtime.py: orchestrates context assembly, intent routing and planning into one structured result.
- test_cognitive_runtime.py: checks context budgets, Hindi/English routing, planning and confirmation requirements.

Example:

```python
from nova_core.original_brain.runtime import CognitiveRuntime

result = CognitiveRuntime().process(
    "Help me plan the next NOVA development steps",
    history=[],
    memories=["NOVA's first language scope is Hindi and English."],
)
print(result.intent)
print(result.plan.steps)
```

This layer is deterministic scaffolding around the neural foundation. It does not yet make the untrained language model a capable reasoning assistant; learned reasoning and model-connected response generation remain future work.

## Persistent memory intelligence

- memory.py: standard-library SQLite storage with explicit add, read, list, correction and archive operations.
- Retrieval ranks active memories with multilingual lexical BM25, inverse document frequency, document-length normalisation, importance and a small access-history signal. It returns matched terms and scores rather than claiming semantic understanding.
- Memory correction updates the stored fact and optional category, importance and tags. Archiving hides a memory from default retrieval while preserving it for review.
- Related-memory suggestions use shared terms; links are created only through an explicit call and retain a relation label.
- runtime.py can receive a MemoryStore instance and retrieve relevant memories before context assembly. Without an injected store, the runtime remains storage-isolated.
- test_memory.py and test_cognitive_runtime.py cover persistence across instances, ranking, correction, archive, links and runtime retrieval.

Example:

```python
from nova_core.original_brain.memory import MemoryStore
from nova_core.original_brain.runtime import CognitiveRuntime

store = MemoryStore("data/nova-memory.sqlite3")
store.add(
    "NOVA's initial language scope is Hindi and English.",
    category="product",
    importance=5,
    tags=["nova", "language"],
)
runtime = CognitiveRuntime(memory_store=store)
result = runtime.process("What languages does NOVA support?")
print(result.retrieved_memories)
print(result.context.messages)
```

This is a local research database, not yet connected to the production NOVA backend. Back up the SQLite file and protect access to it. Retrieval uses BM25 keyword ranking, not embedding-based semantic search; automatic merging or rewriting is intentionally absent.

## Corpus-local related-concept recall

The memory store also exposes `retrieve_related_concepts`. It builds a small
distributional association map from terms that co-occur in active stored
memories, then uses those related terms as a discounted second retrieval pass.
For example, a memory connecting renewable power with solar photovoltaics can
help retrieve a separate photovoltaic memory when the query uses the first
phrase.

Expansion terms are marked with a `related:` prefix in match metadata so the
assistant can distinguish direct query matches from inferred associations.
This is a local co-occurrence heuristic, not synonym detection, a trained
embedding model, or proof that two concepts mean the same thing. Its quality
depends on the coverage and accuracy of the stored memory corpus.

## Semantic feature experiments

- semantic_features.py provides deterministic Unicode NFKC normalisation, ordered word unigrams/bigrams, character n-grams, explicit negation features, and Hindi/Latin script markers.
- Signed feature hashing uses stable BLAKE2b buckets and L2 normalisation; feature weights and input dimensions are validated.
- semantic_memory.py trains its local projection over these richer features. This is still a lightweight lexical/subword model, not a pretrained language model or proof of deep semantic understanding.
- Feature extraction is deterministic and local; no external model/API is used.

## Semantic feature diagnostics and hard-negative review

- semantic_features.py now supports ordered word n-grams, local skip-grams, short-range negation features, character n-grams, and Unicode script markers.
- Corpus-fitted smooth IDF weights can down-weight common features. The caller supplies the fitting texts explicitly; no hidden corpus collection occurs.
- Feature-overlap explanations and hash-collision reports expose what the lightweight representation is matching and where hashing may collide.
- semantic_mining.py proposes hard negatives from a trained experimental encoder, skips self-matches and caller-declared known positives, and ranks deterministically.
- Every mined pair is unapproved and requires a separate human review. Mining never writes to the dataset, approves records, trains a model, or changes the live assistant.
- These are feature-based retrieval improvements, not a claim of full semantic understanding.

## Supervised semantic triplet learning

- SemanticTriplet records express an anchor, a reviewed positive and a reviewed negative.
- The encoder can train with a cosine-distance triplet-margin objective, in addition to the existing labelled-pair objective.
- Triplet datasets are split by connected text components so no anchor/positive/negative text appears in both train and evaluation partitions.
- Dataset digests bind the exact approved triplets and their provenance.
- Held-out triplet evaluation reports ranking accuracy, tie rate, positive/negative similarity, mean margin and margin-violation rate.
- Candidate training requires explicit approval, evaluates on the held-out partition, writes a verified candidate checkpoint and refuses overwrite.
- This remains an experimental learned projection over hashed lexical/subword features, not a pretrained language model or proof of human-like semantic understanding. It is not connected to the production assistant.

## Leakage-aware triplet data and model selection

- Semantic triplet datasets now have separate training, validation and final evaluation partitions. Splitting is performed by connected text components, so an anchor, positive or negative phrase cannot leak across partitions.
- Validation triplets select the training checkpoint and control validation early stopping. Final evaluation triplets are held back for the final ranking report and are not used for model selection.
- The dataset digest covers every partition and its reviewed triplet provenance. Validation checks partition types, duplicate records, text overlap and checksum integrity.
- `write_semantic_triplets` and `load_semantic_triplets` provide UTF-8 JSONL persistence, strict field validation, line-specific parse errors and atomic file replacement.
- Pending records can be loaded for review, but they cannot enter a training dataset until explicitly approved.
- The triplet candidate report records validation and final evaluation separately. Candidate training still requires explicit approval and does not promote or connect a model to production.

## Grouped semantic retrieval benchmarks

- semantic_benchmark.py evaluates approved query/candidate cases without training or changing the encoder.
- Reports include overall Recall@k, Precision@k, MRR, nDCG@k and MAP@k, plus the same metrics grouped by caller-defined labels such as Hindi/English or task domain.
- Benchmark cases require explicit relevant candidate indices, unique candidates, provenance and approval.
- A stable SHA-256 digest identifies the exact ordered benchmark definition used for an evaluation.
- The benchmark evaluator is diagnostic only. It does not tune thresholds, update weights, promote checkpoints or connect to production.
- Use separate reviewed benchmark sets for language, paraphrase, domain and context tests; scores are only meaningful when the labels and data are representative.

## Dataset provenance

Before a real corpus is used, validate its JSONL metadata and inspect its size/script balance:

```bash
python -m nova_core.original_brain.corpus path/to/corpus.jsonl
```

Each record must include text, explicit training approval, source title, HTTPS source URL, an allowed license label, HTTPS license URL, and a train/eval split. The validator checks metadata shape, duplicate text, and split presence; it does not independently prove that a source's license claim is accurate. Keep source attribution and verify license terms manually before adding material. The accepted labels are Public Domain, CC0-1.0, CC-BY-4.0 and CC-BY-SA-4.0.

## Important limitations

This is an untrained starter model, not yet a useful conversational assistant. A byte tokenizer is inefficient, and a small randomly initialized Transformer will produce poor text until it has a sufficiently large, carefully curated dataset and substantial training. Synthetic smoke-test examples only prove that the training code runs; they do not create useful intelligence. No production model has been trained or deployed by adding these files.

## Planned layers

1. Neural foundation: improve tokenizer, model, training and evaluation.
2. Cognitive runtime: context assembly, intent routing and transparent task planning (initial scaffold now implemented); learned reasoning and tool routing remain future work.
3. Memory: SQLite-backed durable facts, relevance retrieval, correction, prioritisation and explicit links (initial implementation now added).
4. Learning: experience capture, feedback labels, curated datasets, offline training and evaluation.
5. Serving: versioned independent inference API with health and model metadata.
6. Promotion: benchmark, test, then explicitly approve a checkpoint before serving it.

## Current status

The trainable neural foundation, held-out evaluator, controllable generation, deterministic cognitive scaffold, isolated SQLite memory engine, model registry and independent inference API scaffold are implemented on the research branch. The test suite exercises tiny temporary training and inference checkpoints; this is not a real language-model training run. There is still no trained, capable checkpoint and no deployment. Production NOVA remains untouched.
## Self-learning intelligence

- experience.py defines traceable experience records; collection alone does not grant permission to train.
- learning_policy.py requires explicit training consent and at least one meaningful label (positive feedback, correction or verified outcome). Obvious credential-like strings are rejected.
- learning.py stores experiences in a local SQLite review queue. New items always enter as pending; approval requires an explicit review call. Ineligible or unconsented records cannot be approved.
- Approved records can be exported to JSONL only with source and license provenance plus an explicit train/eval split. The export remains subject to manual license verification with corpus.py.
- Rejected and pending items are never exported. The queue does not read private chats, capture conversations automatically, train a model, promote a checkpoint or deploy anything.
- test_learning.py covers consent, review, rejection, persistence, and provenance-gated export.

Example:

```python
from nova_core.original_brain.experience import Experience, ExperienceKind
from nova_core.original_brain.learning import LearningQueue

queue = LearningQueue("data/nova-learning.sqlite3")
item = queue.capture(Experience(
    kind=ExperienceKind.CORRECTION,
    summary="NOVA should answer in Hindi and English.",
    source="explicit user feedback",
    consent_for_training=True,
    explicit_correction=True,
))
# A human must review and approve this exact item:
queue.review(item.experience.experience_id, approve=True, note="Correction confirmed.")
queue.export_approved(
    "data/nova-training.jsonl",
    source_title="Reviewed NOVA feedback",
    source_url="https://example.org/feedback",
    license_name="CC0-1.0",
    license_url="https://creativecommons.org/publicdomain/zero/1.0/",
    split="train",
)
```

This is a reviewed-data pipeline, not autonomous learning yet. Model training still requires an explicit offline training command and a separate held-out evaluation. A future model-registry phase will compare candidate checkpoints against a baseline and require an explicit promotion decision.

## Model version registry

- model_registry.py records checkpoint paths, SHA-256 hashes, labels and held-out evaluation metrics.
- Candidates are compared against the active baseline using held-out loss. A candidate with worse or equal loss cannot be promoted.
- Promotion requires an explicit approval argument and verifies that the checkpoint has not changed since evaluation.
- The previous active version is retained in the registry, and rollback also requires explicit approval.
- Registry promotion changes only the local research registry. It does not deploy, restart or modify production NOVA.
- test_model_registry.py covers evaluation comparisons, explicit approval, checkpoint integrity and rollback.

Example:

```python
from nova_core.original_brain.model_registry import ModelRegistry

registry = ModelRegistry("data/nova-models.json")
baseline = registry.register(
    "checkpoints/nova-baseline.pt",
    evaluation={"loss": 1.4, "perplexity": 4.1, "tokens": 5000},
    label="baseline",
)
registry.promote(baseline["model_id"], approved=True)

candidate = registry.register(
    "checkpoints/nova-candidate.pt",
    evaluation={"loss": 1.2, "perplexity": 3.3, "tokens": 5000},
    label="candidate",
)
print(registry.compare(candidate["model_id"]))
registry.promote(candidate["model_id"], approved=True)
```

A lower held-out loss is a narrow language-modelling metric, not proof that the assistant is safer, more helpful or better at every task. Broader task benchmarks and human review are still required before any future serving integration.

## Independent inference API

- inference.py loads a saved NOVA checkpoint, validates generation settings, bounds prompt/output sizes and serializes model access.
- api.py exposes a FastAPI service with `GET /health` and `POST /v1/generate`. Model loading happens at application startup; an absent or invalid checkpoint leaves the API not-ready and generation returns HTTP 503.
- Set `NOVA_BRAIN_CHECKPOINT` to the trained checkpoint path and optionally `NOVA_BRAIN_DEVICE` to `cpu` or an available CUDA device.
- Set `NOVA_BRAIN_API_TOKEN` to require a Bearer token for generation requests. The health endpoint exposes status and model metadata only, never the token.
- requirements-api.txt contains the separate API dependencies. Install the neural and API requirements in the isolated research environment.
- test_inference.py checks checkpoint loading, generation validation, health status, unavailable-model behaviour and bearer-token authentication.

Run locally:

```bash
python -m pip install -r nova_core/original_brain/requirements-neural.txt
python -m pip install -r nova_core/original_brain/requirements-api.txt
export NOVA_BRAIN_CHECKPOINT=nova_core/original_brain/checkpoints/nova.pt
export NOVA_BRAIN_API_TOKEN=replace-with-a-long-random-secret
uvicorn nova_core.original_brain.api:app --host 127.0.0.1 --port 8010
```

Check model readiness:

```bash
curl http://127.0.0.1:8010/health
```

Generate a response:

```bash
curl -X POST http://127.0.0.1:8010/v1/generate \
  -H "Authorization: Bearer $NOVA_BRAIN_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Hello NOVA","max_new_tokens":80}'
```

The API is an inference shell, not evidence of a capable trained assistant. With no checkpoint configured it deliberately reports not-ready. The current tiny starter model is randomly initialized until real, reviewed training data and substantial compute are supplied. This API is not connected to the production app and does not remove Gemini.

## Validated training pipeline

The research CLI now has a single explicit workflow that validates corpus metadata, trains only on the train split, evaluates only on the held-out eval split, and registers the resulting checkpoint without promoting it:

```bash
python -m nova_core.original_brain.cli pipeline \
  --data path/to/reviewed-corpus.jsonl \
  --checkpoint nova_core/original_brain/checkpoints/nova-candidate.pt \
  --registry nova_core/original_brain/models/registry.json \
  --label nova-first-candidate \
  --epochs 1 \
  --batch-size 8 \
  --device cpu
```

The JSONL corpus must contain both train and eval records, with distinct text, explicit approval and source/license metadata. The pipeline stops before training if corpus validation reports any issue. It registers evaluation metrics and checkpoint integrity in the local model registry, but never auto-promotes, deploys or touches production. A later, separately reviewed promotion decision is still required.

Training now records per-epoch losses, example count, optimizer settings and device, and uses deterministic data-loader shuffling, AdamW and gradient clipping. Dataset windows remain inside their source record so unrelated documents are not joined into a training sequence. A lower loss on a tiny or unrepresentative corpus is not evidence of general intelligence; build a broad, balanced Hindi and English corpus and evaluate on carefully held-out material before drawing conclusions.

## Intelligence benchmark harness

- benchmark.py loads only cases explicitly marked `approved_for_evaluation: true` and `split: eval`.
- Each case supplies a prompt, reference answer, category, language and optional required terms.
- The runner generates a response and reports exact-match rate, non-empty rate and required-term recall overall, by category and by language. Every generated response is included for human review.
- These are deliberately simple lexical proxies. They cannot establish semantic understanding, factual accuracy, reasoning quality, helpfulness or safety. Do not use them alone to promote a model.
- test_benchmark.py checks approval gates, duplicate prompts and report structure.

Example benchmark JSONL record:

```json
{"prompt":"What is two plus two?","expected_answer":"Four","category":"basic_reasoning","language":"en","required_terms":["four"],"approved_for_evaluation":true,"split":"eval"}
```

Run a benchmark against a saved checkpoint:

```bash
python -m nova_core.original_brain.cli benchmark \
  --checkpoint nova_core/original_brain/checkpoints/nova-candidate.pt \
  --cases path/to/approved-benchmark.jsonl \
  --max-new-tokens 96 \
  --device cpu
```

Create a balanced, independently held-out benchmark with Hindi and English cases across factual questions, arithmetic, multi-step reasoning, instruction following, context use and memory recall. Avoid copying benchmark prompts into training data. Keep expected answers reviewed by a human and preserve the full generated outputs for manual scoring.


## Structured knowledge architecture

- knowledge.py stores knowledge as subject-predicate-object triples, with category, source provenance, confidence, timestamps and review status.
- New facts are pending by default. Only explicitly approved facts appear in normal retrieval or graph traversal; rejected and archived facts remain excluded.
- Retrieval ranks approved facts by lexical overlap and confidence, and returns matched terms with the original provenance.
- Traversal follows approved relationships in either direction with a bounded depth, avoiding cycles within each path.
- runtime.py can receive a KnowledgeStore and add retrieved, provenance-labelled facts to the bounded context. Knowledge storage remains opt-in through explicit dependency injection.
- test_knowledge.py covers pending/approved/rejected states, provenance, retrieval, graph traversal, archive behaviour and validation.

Example:

```python
from nova_core.original_brain.knowledge import KnowledgeStore
from nova_core.original_brain.runtime import CognitiveRuntime

knowledge = KnowledgeStore("data/nova-knowledge.sqlite3")
fact = knowledge.add_fact(
    "NOVA", "created_by", "DIPOTI",
    source="founder-confirmed project record",
    confidence=1.0,
)
knowledge.review(fact.fact_id, approve=True)

runtime = CognitiveRuntime(knowledge_store=knowledge)
result = runtime.process("Who created NOVA?")
print(result.retrieved_knowledge)
```

The graph does not independently verify sources or infer truth from confidence scores. Approval is a review decision, not proof. Retrieval is lexical for now; embedding-based semantic retrieval and contradiction detection remain future improvements.


## Transparent reasoning engine

- reasoning.py ranks supplied evidence by lexical relevance and retains each evidence source.
- It detects conflicting structured claims when the same subject and predicate have different values.
- It returns a clear status: supported, conflicting or insufficient, plus missing terms and a suggested next step.
- runtime.py combines retrieved memory and approved knowledge into evidence for the reasoning engine and exposes the assessment in CognitiveResult.
- This is an explainable evidence-organising scaffold, not proof of truth or a trained general reasoning model. Relevance and confidence scores are not probabilities; sources still need independent verification.
- test_reasoning.py covers evidence ranking, provenance, conflicts, insufficient evidence and invalid inputs.

Example:

```python
from nova_core.original_brain.runtime import CognitiveRuntime

result = CognitiveRuntime().process("What do we know about NOVA?")
print(result.reasoning.status)
print(result.reasoning.explanation)
print(result.reasoning.suggested_next_step)
```


## Cognitive-to-neural orchestration

- assistant.py connects the deterministic cognitive runtime to the checkpoint-backed inference engine. It assembles the selected conversation context, retrieved memories/knowledge, intent, plan and evidence assessment into one bounded generation prompt.
- CognitiveAssistant accepts a generator through a small interface, so orchestration can be tested independently from model weights.
- api.py exposes POST /v1/assist alongside the lower-level POST /v1/generate endpoint. The assist endpoint runs the cognitive runtime first, then generates with the loaded NOVA checkpoint. It accepts a bounded conversation history and returns the response plus intent, plan and reasoning status.
- create_app accepts an optional CognitiveRuntime so a separately configured runtime with persistent MemoryStore and KnowledgeStore instances can be injected by a future serving composition.
- test_assistant.py and test_inference.py cover prompt assembly, history/context flow, generation handoff, and API readiness.

This closes the previously separate runtime-to-inference boundary in the research package. It does not make an untrained checkpoint capable: response quality still depends on a sufficiently trained and evaluated model. The API's default runtime has no persistent stores unless they are explicitly injected.


## Corpus quality and tokenizer-aware training

The corpus inspection command reports approved-record counts, UTF-8 size, character and whitespace-word counts, record-length range, and script profiles (Devanagari, Latin, mixed or other) separately for train and evaluation splits:

```bash
python -m nova_core.original_brain.corpus path/to/reviewed-corpus.jsonl
```

Script profiles are only rough diagnostics; they do not certify that text is Hindi or English, nor do they verify factual quality or licensing. Review the source and language manually. Validation rejects normalized duplicate text and a source URL reused across train and evaluation splits to reduce obvious evaluation leakage.

The CLI can learn BPE merges from approved training records only. The evaluation split is not used to build the vocabulary:

```bash
python -m nova_core.original_brain.cli pipeline \\
  --data path/to/reviewed-corpus.jsonl \\
  --checkpoint nova_core/original_brain/checkpoints/nova-bpe-candidate.pt \\
  --registry nova_core/original_brain/models/registry.json \\
  --bpe-vocab-size 2000 \\
  --epochs 1
```

The exact learned tokenizer definition is stored in the checkpoint and automatically restored for evaluation and inference. A value of `--bpe-vocab-size 0` (the default) keeps the byte tokenizer. Choose vocabulary size only after inspecting corpus scale; a larger vocabulary is not automatically better.


## Explicit learning curriculum

The curriculum layer gives approved material a human-assigned stage. It does not guess a record's purpose or silently classify untagged data. Add a `stage` field to approved JSONL records using one of these values:

- `language`: Hindi and English vocabulary, grammar and sentence patterns.
- `conversation`: dialogue, turn-taking and context continuity.
- `knowledge`: reviewed factual and explanatory material.
- `instructions`: constraints, formats and multi-part requests.
- `reasoning`: worked examples and multi-step problem solving.

Inspect the stage balance before training:

```bash
python -m nova_core.original_brain.cli curriculum --data path/to/reviewed-corpus.jsonl
```

The report separates train and held-out evaluation counts, shows unassigned records, and flags unknown stage labels. The ordered curriculum iterator yields approved records in the five-stage order while preserving original order inside each stage. Unassigned and invalid-stage records are excluded from that ordered view. Existing training commands remain unchanged until the curriculum has been reviewed and deliberately wired into a staged training schedule.


### Sequential curriculum training

After the corpus has been reviewed and every approved training record has a valid `stage`, a research candidate can be trained sequentially:

```bash
python -m nova_core.original_brain.cli curriculum-train \
  --data path/to/reviewed-corpus.jsonl \
  --checkpoint artifacts/nova-curriculum.pt \
  --registry artifacts/model-registry.json \
  --epochs 1
```

The same checkpoint is continued from one non-empty stage to the next; it is not reinitialised at each stage. Each stage must have its own approved held-out evaluation records. After every stage, all previously learned stages are re-evaluated; if an earlier stage's loss worsens by more than the default 5% tolerance, the new stage is reverted and the run stops. Evaluation records are never included in gradient updates. Empty stages are reported as skipped, and unassigned or unknown training stages are rejected. Only the final accepted candidate is registered. Registration does not promote, deploy, or alter production NOVA. The trainer currently resets the optimiser at each stage, so this is sequential weight continuation rather than a fully stateful optimiser-resume system.


## External learning-material curation

- curation.py provides a local SQLite inbox for external educational material. Each candidate carries source title and URL, licence label and URL, language tag (Hindi, English or mixed), and a curriculum stage.
- New material is always pending. Approval requires an explicit review and a deliberate train/eval split; rejected and pending records are never exported.
- Intake rejects unsupported licence labels, non-HTTPS provenance, duplicate normalized text, unknown language/stage labels and obvious credential-like content.
- export_approved writes an atomic JSONL snapshot containing approved records only, with their provenance and curriculum metadata. Re-export replaces the target snapshot rather than silently appending duplicates.
- The tool does not scrape websites, certify a licence, fact-check content, or decide whether a source is trustworthy. A human must inspect the original source, exact licence terms, attribution requirements, language and educational quality before approval.
- This is an intake and review system, not automatic training. Exported records still need corpus validation and held-out split hygiene before any training run.

Example:

```python
from nova_core.original_brain.curation import MaterialCuration

inbox = MaterialCuration("data/nova-curation.sqlite3")
item = inbox.add(
    "A reviewed Hindi and English learning passage of sufficient length...",
    source_title="Open educational resource",
    source_url="https://example.org/material",
    license_name="CC0-1.0",
    license_url="https://creativecommons.org/publicdomain/zero/1.0/",
    language="mixed",
    stage="language",
)
# Inspect the original source and exact licence before this explicit decision:
inbox.review(item.material_id, approve=True, split="train", note="Source and licence checked.")
inbox.export_approved("data/nova-curated-corpus.jsonl")
```


## Allowlisted material acquisition

- acquisition.py fetches only a URL explicitly supplied by the operator and only when its exact hostname is in a configured allowlist.
- HTTPS is mandatory; redirects to another or insecure URL are rejected. Requests have a timeout and a strict response-size limit.
- Only HTML and plain text are accepted. Script/style-like page content is excluded from extracted text.
- The operator must supply source title, licence label and licence URL, language and curriculum stage. The fetcher never guesses a licence or declares a source educationally trustworthy.
- Every retrieved passage enters curation as pending. Acquisition never approves, exports, trains, or promotes a model.
- PDF, video, crawling, search-engine discovery and automatic licence verification are intentionally not implemented in this first adapter.

Example:

```python
from nova_core.original_brain.acquisition import MaterialAcquirer
from nova_core.original_brain.curation import MaterialCuration

inbox = MaterialCuration("data/nova-curation.sqlite3")
acquirer = MaterialAcquirer(
    inbox,
    allowed_hosts={"example.org"},  # replace with hosts you have reviewed
)
item = acquirer.acquire(
    "https://example.org/open-learning-page",
    source_title="Reviewed learning page",
    license_name="CC0-1.0",
    license_url="https://creativecommons.org/publicdomain/zero/1.0/",
    language="en",
    stage="knowledge",
)
assert item.status == "pending"
```

The allowlist is a network boundary, not a copyright or quality endorsement. Review the original page and its exact licence before approving the resulting record.

## Learning source catalogue

- source_catalogue.py provides a local SQLite directory for candidate Hindi/English learning sources, tagged by language and curriculum stage.
- Entries begin as candidates. The catalogue does not assert that a website or every page on it is openly licensed.
- Approval requires a human to inspect the exact source and licence terms and record an accepted licence label plus its HTTPS licence URL.
- Only approved entries contribute exact hostnames through approved_hosts(); candidate and rejected entries cannot expand the acquisition allowlist.
- Catalogue approval is only a source-level review. Each acquired passage still enters the separate material-curation inbox as pending and needs its own review and train/eval split.
- No source is automatically scraped, downloaded, approved or used for training.

Example:

```python
from nova_core.original_brain.source_catalogue import SourceCatalogue

sources = SourceCatalogue("data/nova-sources.sqlite3")
candidate = sources.add_candidate(
    "Reviewed learning library",
    "https://example.org/",
    languages=("en", "hi"),
    stages=("language", "knowledge"),
)
# After manually checking the exact source and its licence:
sources.review(
    candidate.source_id,
    approve=True,
    license_name="CC-BY-4.0",
    license_url="https://creativecommons.org/licenses/by/4.0/",
    note="Checked the source page and applicable licence terms.",
)
approved_hosts = sources.approved_hosts()
```

The catalogue is an organised review queue, not a pre-verified list of educational websites. A domain-level approval does not prove that every page on that domain has the same licence.
## Read-only learning-resource discovery

- discovery.py provides an OERSIDiscovery adapter for OERSI's documented public search index at `/resources/api/search/oer_data/_search`, using the dedicated `oer_data` index to avoid duplicate multi-index results. The index is a metadata search service, not a content host.
- Search returns individual resource metadata such as `name`, `mainEntityOfPage`, `description`, `inlanguage`, `license` and `sourceOrganization`. The original metadata record is preserved for inspection; missing fields are not guessed.
- The adapter uses HTTPS to the exact OERSI host, a request timeout, a response-size limit and no redirects. It does not download resource pages or content.
- Search results are not inserted into the source catalogue or curation inbox automatically. Missing language or resource URLs are not guessed; non-HTTPS resource links are withheld.
- A licence string appearing in a search result is an unverified metadata claim. Manually inspect the actual resource and its licence before adding/approving it in the source catalogue. Each passage still requires separate curation review.
- OERSI is a metadata index and does not store the learning materials themselves. It is focused on higher-education OER; Hindi coverage may be limited.

Example:

```python
from nova_core.original_brain.discovery import OERSIDiscovery

discovery = OERSIDiscovery()
results = discovery.search("algebra", language="en", limit=10)
for result in results:
    print(result.title, result.resource_url, result.license_name, result.license_url)
```

The adapter does not crawl, scrape, fetch content, approve licences, export a dataset or start training. Search is an operator-invoked research step only.


### Operator CLI: read-only OERSI discovery

Search the OERSI metadata index directly from the research CLI:

```bash
python -m nova_core.original_brain.cli discover --query "algebra" --language en --limit 10
python -m nova_core.original_brain.cli discover --query "गणित" --language hi --limit 10
```

The command prints resource metadata as JSON. It does not fetch resource content, approve sources or licences, add records to curation, export training data, train a model, or promote a checkpoint. Review each result and its exact licence manually before any separate acquisition or curation step.

## Supervised conversation training

The neural dataset loader also accepts approved prompt/response records. Unlike
plain-text language modelling, these records mask prompt-token targets and train
the model to predict only the response. This is the first direct path for
teaching NOVA to answer questions and follow conversation examples.

Example JSONL record (include your own reviewed, licensed or authored examples):

```json
{"prompt":"User: What is 2 + 2?","response":"4.","approved_for_training":true,"split":"train"}
```

A held-out example must use `"split":"eval"` and remain separate from training.
Only records explicitly marked `"approved_for_training":true` are loaded.
The ordinary `train` command supports these records; the BPE tokenizer trainer
also learns from their prompt and response text. Do not put private conversations
into a corpus unless they have been deliberately reviewed and approved for this
specific training use.

This improves the training objective; it does not make the starter model
knowledgeable or conversation-ready without a sufficiently large, high-quality
dataset, suitable compute, and measured evaluation.
## Memory-efficient gradient accumulation

TrainingConfig supports `gradient_accumulation_steps` so several small
micro-batches can contribute to one optimizer update. For example, a physical
batch size of 2 with 4 accumulation steps gives an effective batch of up to 8
examples per update, without requiring all 8 examples to fit in memory at once.

```python
from nova_core.original_brain.training import TrainingConfig, train_model

metrics = train_model(
    "data/approved-corpus.jsonl",
    "checkpoints/nova-candidate.pt",
    training_config=TrainingConfig(
        epochs=2,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=3e-4,
    ),
)
print(metrics["steps"], metrics["micro_batches"], metrics["supervised_tokens"])
```

Accumulated gradients are weighted by each micro-batch's supervised-token
count, so batches with different amounts of masked prompt text contribute in
proportion to the response tokens actually being learned. The checkpoint
metadata reports optimizer updates (`steps`) separately from processed
micro-batches. Accumulation changes the effective batch size; it does not
create more training data or guarantee better model quality. Compare held-out
evaluation results when tuning it.


## Learning-rate scheduling

The offline trainer keeps a constant learning rate by default, preserving earlier
training behaviour. For controlled experiments, it also supports linear warmup
followed by cosine decay:

```python
from nova_core.original_brain.training import TrainingConfig, train_model

metrics = train_model(
    "data/approved-corpus.jsonl",
    "checkpoints/nova-candidate.pt",
    training_config=TrainingConfig(
        epochs=3,
        batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=3e-4,
        lr_schedule="cosine",
        warmup_steps=10,
        min_learning_rate_ratio=0.1,
    ),
)
print(metrics["planned_steps"], metrics["final_learning_rate"])
```

Warmup and cosine decay are indexed by optimizer updates, not micro-batches.
The minimum ratio is relative to the configured base learning rate. Checkpoint
metadata records the schedule, warmup, planned updates and final learning rate.
A schedule is an experiment rather than a guaranteed improvement: compare
held-out loss and response benchmarks before selecting a candidate.

## Training stability and checkpoint verification

Training rejects non-finite numeric settings before creating an optimizer and
checks model parameters after every optimizer update. This catches numerical
divergence at the update where it occurs rather than saving corrupted weights.
Before replacing a checkpoint, the trainer reloads the temporary file and
verifies its model configuration, tokenizer definition and state-dictionary
presence. The previous checkpoint remains untouched if serialization or
verification fails. The reproducibility test trains twice with the same seed
and confirms identical CPU checkpoint weights; reproducibility on other
hardware or accelerator kernels may still vary.


## Experimental trainable semantic memory

`semantic_memory.py` adds a local trainable dual encoder using deterministic
hashed word and character features plus a learned projection. It makes no
external embedding API calls and is not a pretrained language model.

Training requires explicitly approved, provenance-labelled positive and
negative pairs. The module supports deterministic training, cosine similarity,
ranked retrieval, Recall@k evaluation and verified atomic checkpoints. Do not
treat missing links as negative labels; negative pairs need deliberate review.

This is an experimental component and is not connected to the live cognitive
runtime yet. It must first be trained on diverse reviewed Hindi and English
pairs and evaluated on held-out retrieval benchmarks. Existing BM25 and
explicit-link retrieval remain the transparent fallback.


### Semantic retrieval and dataset preparation

The experimental encoder can batch-encode texts, score aligned text pairs,
rank candidates, and report Recall@k, Precision@k, MRR, nDCG@k, MAP@k and the
number of evaluated queries. Ranking ties retain candidate input order, and
the evaluation API validates relevance-label types and indices. Threshold
calibration requires both positive and negative approved examples.

Training uses deterministic mini-batches and class-balanced positive/negative
loss contributions, so a larger class cannot dominate simply by having more
pairs. An optional, separately supplied validation set can guide best-checkpoint
selection and validation-based early stopping. Training and validation text
must be disjoint; the final evaluation partition must remain separate from
validation and threshold calibration. Training reports include class counts,
validation-loss history and the metric used for checkpoint selection.

validate_semantic_dataset checks approval, both labels, text separation,
conflicting pair labels and the dataset SHA-256 before candidate training.
This also protects the training path from manually constructed or tampered
dataset objects.

Ranking requires a trained encoder; a randomly initialized projection is never treated
as a valid semantic retriever.

`MemoryStore.retrieve_semantic` can rank active memories using an explicitly
trained encoder. `retrieve_hybrid` blends BM25 and semantic scores and marks
semantic evidence as `semantic:encoder` in match provenance. Both are opt-in;
the cognitive runtime continues using its existing retrieval until a reviewed
benchmark justifies a deliberate integration.

`semantic_dataset.py` validates approved pair records, rejects conflicting
duplicate labels, removes duplicate unordered pairs, and splits by connected
text components so the same normalized text cannot leak across training and
evaluation. Both splits must contain positive and negative labels. JSONL
load/save preserves explicit approval and provenance; no missing label or
approval is inferred. Dataset summaries include a stable SHA-256 fingerprint.

Example:

```python
from nova_core.original_brain.semantic_dataset import (
    build_semantic_dataset, load_semantic_pairs,
)

pairs = load_semantic_pairs("data/reviewed-semantic-pairs.jsonl")
dataset = build_semantic_dataset(pairs, evaluation_fraction=0.2, seed=17)
print(dataset.summary())
```

The split can fail when the dataset has too few independent text components or
does not contain both labels in each partition. This is intentional: do not
weaken the held-out test just to make a small dataset train. Add more
independently reviewed examples instead.


### Approval-gated semantic candidate training

`semantic_training.py` provides an explicit research-only training path. It
requires an approved `SemanticDataset`, trains on its training partition,
evaluates on the disjoint held-out partition, and writes a new checkpoint only
if the target path does not already exist. The report includes the dataset
fingerprint, checkpoint SHA-256, training loss history and held-out pair
metrics.

Example:

```python
from nova_core.original_brain.semantic_dataset import build_semantic_dataset, load_semantic_pairs
from nova_core.original_brain.semantic_training import train_semantic_candidate
from nova_core.original_brain.semantic_memory import SemanticTrainingConfig

dataset = build_semantic_dataset(load_semantic_pairs("data/reviewed-pairs.jsonl"))
report = train_semantic_candidate(
    dataset,
    "artifacts/nova-semantic-candidate.pt",
    approved=True,
    config=SemanticTrainingConfig(epochs=25),
)
print(report.evaluation_metrics)
```

Threshold calibration can be performed with `encoder.calibrate_threshold` on
a separate reviewed calibration set. Do not tune the threshold on the final
benchmark and then report that same benchmark as an unbiased result. This
pipeline does not register, promote, deploy, or connect the checkpoint to the
live assistant.


### Versioned semantic memory index

`semantic_index.py` can precompute vectors for active memories and reuse them
across searches. The index records a fingerprint of the exact trained encoder
and a SHA-256 fingerprint for each indexed memory's content and tags. Search
refuses to proceed if the encoder differs or memories have been added, edited,
or archived since index construction. Rebuild the index after any such change.

The index can be saved and loaded as a verified local checkpoint. It is an
optional performance layer; it does not change the default runtime retrieval
path or automatically refresh itself.

```python
from nova_core.original_brain.semantic_index import SemanticMemoryIndex

index = SemanticMemoryIndex.build(memory_store, trained_encoder)
matches = index.search("solar photovoltaic", memory_store, trained_encoder)
index.save("artifacts/nova-memory-index.pt")
```



### Optional semantic retrieval in the cognitive runtime

The research `CognitiveRuntime` accepts `memory_retrieval_mode` with three
explicit choices:

- `associative` (default): the existing BM25 plus linked-memory retrieval.
- `semantic`: a trained encoder ranks memories, optionally using a prebuilt,
  freshness-checked semantic index.
- `hybrid`: BM25 and trained semantic scores are combined.

Semantic modes require both an injected MemoryStore and a trained semantic
encoder. They are opt-in; no untrained or random encoder is accepted. The
default remains associative retrieval, so existing callers behave as before.

This makes semantic retrieval available to the isolated research cognitive
runtime for controlled experiments. It does not connect the research branch
to production NOVA or change production memory behaviour.


## Auditable semantic retrieval quality

`semantic_quality.py` adds an offline decision layer for controlled semantic-memory experiments:

- Weighted semantic/lexical score fusion with explicit, validated weights.
- Inactive-record exclusion and normalized-text duplicate suppression, retaining the strongest record deterministically.
- Stable ranking and tie-breaking by memory ID.
- Optional per-group result caps and maximal-marginal-relevance-style lexical diversification.
- Minimum-score and top-rank-margin abstention rather than forcing a weak or ambiguous answer.
- A decision trace that records counts, weights, score, margin and return size.
- Brier score, expected calibration error and reliability-bin summaries for externally supplied probability estimates.
- Deterministic percentile-bootstrap confidence intervals for sample means.

The calibration report evaluates probabilities supplied by the caller; it does not transform cosine similarities into calibrated probabilities. Retrieval thresholds and diversity settings must be selected on a separate reviewed validation set, not tuned on the final test benchmark. These utilities are research-only and do not change production NOVA or the default cognitive retrieval path.


## Multi-view semantic encoder experiment

`semantic_multiview.py` introduces an isolated three-view encoder:

- **Lexical view:** word unigrams, ordered bigrams/trigrams, Hindi/English negation, contrast and question markers.
- **Character view:** boundary-aware character n-grams and within-token subword n-grams, useful for spelling variation and inflectional surface forms.
- **Structural view:** script mix, sentence/length buckets, punctuation, numbers, URLs, email-like strings, negation/contrast/question presence and token-position features.
- Each view is independently hashed and projected through its own trainable network. A learned softmax gate combines normalized view embeddings.
- Pair training uses class-balanced cosine embedding loss, deterministic minibatch order, finite-loss/parameter checks, gradient clipping and validation-selected checkpoint restoration.
- Training is transactional: the existing encoder is not replaced unless the complete candidate fit succeeds.
- The report exposes learned view weights, train/validation losses and early-stopping status. Pair evaluation reports confusion counts and precision/recall/F1.
- A deterministic weight fingerprint supports experiment identity checks.

The feature extractor is deliberately transparent and heuristic. It does not perform full Hindi morphology, translation, deep syntactic parsing or human-level semantic understanding. Hashed features can collide, and learned view weights are not evidence that one language or feature family is intrinsically more important. Train and validate only on reviewed, provenance-tracked examples; keep the final benchmark held out. This encoder is not wired into production retrieval.


## Pairwise semantic interaction experiment

`semantic_interaction.py` adds a separate supervised reranker that learns
whether two texts express the same meaning from twenty explicit interaction
signals: token Jaccard, left/right coverage, Dice overlap, content-word
overlap, ordered bigrams, longest-common-subsequence order, shared prefix and
suffix, character trigrams, token and character length ratios, negation
agreement and conflict, numeric agreement, number-presence agreement, script
overlap, question-form agreement, emphasis agreement, and containment.

The small MLP is trained only from approved `SemanticPair` labels. It supports
disjoint validation, deterministic training, early stopping, finite-value
checks, stable candidate ranking, confusion-matrix metrics, and verified
checkpoint loading. Its probability is a model score, not a calibrated
real-world probability; calibrate and validate separately before using it for
retrieval decisions. The reranker remains research-only and is not connected
to production NOVA.

## V0.3 semantic intelligence milestone

**Status: implementation and CI validation complete on the isolated `nova-original-brain` branch.**

The V0.3 research milestone includes the approved pair/triplet semantic learning paths, semantic dataset validation and leakage controls, trained-encoder retrieval and indexing, hybrid retrieval options, semantic quality and calibration diagnostics, multi-view semantic encoding, pairwise interaction reranking, and grouped semantic benchmark evaluation.

The full original-brain CI suite includes the semantic interaction tests and passed **384 tests** on the V0.3 completion commit. This is a software and test milestone, not a claim that the experimental encoders have human-level semantic understanding or have been trained on a sufficiently large real-world Hindi/English corpus. The semantic models remain research components; no semantic checkpoint is automatically promoted or deployed to production.

V0.3 completion does not change production NOVA. Gemini remains the production brain until a later integrated replacement candidate is independently evaluated and explicitly approved.

## V0.4 contextual intelligence milestone

**Status: implementation and CI validation complete on the isolated `nova-original-brain` branch.**

The contextual runtime now supports:

- **Budget-aware history selection:** the default balanced strategy ranks prior turns using topical overlap and recency, chooses within the character budget, and restores chronological order. The legacy contiguous recent-window strategy remains explicitly selectable.
- **Reference resolution:** explicit user/assistant references, topical follow-ups and generic pronouns resolve to real earlier turns. Retrieved references are verbatim; missing context is not fabricated.
- **Reference-aware retrieval:** a resolved conversation anchor is added to persistent-memory and knowledge retrieval queries, helping short follow-ups retain their subject.
- **Context provenance:** the assembled context exposes selection traces, relevance and recency scores, omission counts, and whether a requested reference fit in the final context window.
- **Prompt integration:** the neural prompt receives the context-selection trace so the generation layer can distinguish selected history from omitted context.
- **Hindi/English follow-up cues:** reference detection includes common English and Hindi follow-up expressions, with deterministic tests for both.
- **Compatibility:** callers can retain the previous recent-window strategy; balanced selection is the cognitive runtime default.

The full original-brain CI suite passed **399 tests** on the V0.4 implementation commit. These are deterministic contextual-selection and retrieval capabilities, not proof of perfect coreference or human-level understanding. Lexical relevance remains a transparent heuristic and may need a learned resolver after sufficiently diverse reviewed data is available.

V0.4 remains isolated from production. No production UI, backend, Gemini integration, or live NOVA behaviour was changed.



## V0.5 advanced learning milestone

**Status: implementation and original-brain CI validation complete on the isolated `nova-original-brain` branch.**

The curriculum trainer now uses deterministic, stage-balanced rehearsal replay to reduce forgetting when NOVA advances to a new learning stage:

- `replay.py` selects a bounded rehearsal sample from earlier approved training stages. Earlier stages receive round-robin representation so a large corpus from one stage cannot automatically crowd out smaller stages.
- Replay is reproducible through an explicit seed and configurable replay ratio. The default ratio is 0.25 of the current stage's record count; the replay budget is capped by available earlier-stage records.
- Only records explicitly approved for training and assigned to the training split can enter rehearsal. Evaluation records are never replayed or used for gradient updates.
- Future-stage records are explicitly excluded until their stage is reached. Original provenance fields are retained in the generated temporary training corpus.
- The curriculum pipeline reports current-stage count, replay count, replay distribution, ratio, seed and excluded future-stage count for each stage.
- Existing held-out retention evaluation and rollback gates remain in place. Rehearsal supplements those checks; it does not replace them.
- The `curriculum-train` CLI exposes `--replay-ratio` and `--replay-seed` for controlled experiments.

The original-brain CI suite passed **406 tests** on the V0.5 implementation commit. Rehearsal replay is a training-data strategy, not proof that catastrophic forgetting has been eliminated; actual retention still depends on corpus quality, model capacity, training settings and held-out measurements.

V0.5 remains isolated from production. It does not alter the live Gemini-backed assistant, production UI, backend, or deploy any candidate checkpoint.


## V0.6 integrated brain milestone

V0.6 adds `IntegratedBrain`, a persistent composition root that wires the checkpoint-backed generator to contextual retrieval, reviewed memory, approved knowledge, reasoning, planning, response reflection, approved experience recall and verified performance measurement. It provides explicit methods for remembering information, adding and reviewing knowledge, capturing and reviewing experiences, recording verified outcomes, and inspecting a content-free health snapshot.

The integration keeps the existing subsystems as the source of truth rather than duplicating their databases or algorithms. Memory and knowledge use separate local SQLite stores; knowledge remains pending until approved. Experience capture never grants training permission: consent and explicit review are still required before an experience can be recalled as an approved learning example. Performance reports use only verified user feedback. No training, checkpoint promotion, deployment, production API wiring, Gemini changes or UI changes occur during a conversation.

The integrated-brain tests exercise the full response path, evidence propagation, pending/approved boundaries, consent enforcement, feedback reporting, persistence across restart, and truthful health reporting. This milestone demonstrates software integration, not human-level intelligence or a trained replacement model.


## V0.7 independent intelligence milestone

V0.7 introduces a bounded goal-directed agent loop in `agent.py`. A planner
receives the goal and the complete observation history, proposes the next step,
and is called again after each tool result. Replanning after every observation
lets the next decision adapt to what actually happened instead of blindly
executing a stale multi-step plan.

Capabilities and boundaries:

- An explicit tool registry is the agent's capability allowlist. No ambient
  file, network, credential, or operating-system access is granted.
- Every run has a validated iteration budget; repeated step IDs cannot execute
  twice, and unknown tools fail closed.
- Steps that declare `requires_confirmation` pause with
  `awaiting_confirmation` unless their exact step ID is explicitly approved.
- Tool exceptions become recorded failure observations; the loop stops rather
  than hiding the error or continuing blindly.
- Plans must retain the original goal and use unique step IDs. The planner can
  explicitly declare completion; otherwise the runner reports a blocked or
  iteration-limit state rather than claiming success.
- `IntegratedBrain.create_agent` exposes the loop through the V0.6 composition
  root without adding ambient permissions or changing normal chat behaviour.

The agent loop is an orchestration capability, not proof of general
intelligence. Planning quality depends on the injected planner; tool quality
depends on explicitly registered handlers. It does not autonomously grant
itself new tools, train model weights, promote checkpoints, or deploy itself.
V0.7 remains isolated on `nova-original-brain`; production Gemini, the live
backend, and the existing UI remain unchanged.

## V0.8 capability validation milestone

V0.8 adds a repeatable, isolated capability-validation suite in
`capability_validation.py`. It runs synthetic end-to-end probes against a
fresh temporary `IntegratedBrain` and removes the temporary stores afterwards.
The suite checks:

- Persistent memory recall after reconstructing the integrated brain.
- Knowledge remaining unavailable while pending and becoming retrievable only
  after explicit approval.
- Detection of conflicting approved structured facts.
- Conversation reference continuity using the actual earlier message text.
- Goal-directed agent replanning after each tool observation.
- Confirmation gates preventing protected tool execution without approval.
- Execution of an explicitly confirmed step.
- Visible tool-failure reporting and stop-on-error behaviour.

The report includes per-check outcomes, a stable suite fingerprint, pass rate,
scope, and explicit limitations. A fully passing report is only eligible for
human review; it is not production approval. The probes use synthetic fixtures
and a generator contract stub, so they do not measure neural generation
quality, open-ended reasoning, real-world factual accuracy, or human-level
intelligence. The suite runs in temporary storage and does not read or mutate
production data, train weights, register checkpoints, promote models, or deploy.

V0.8 is a software capability-validation milestone, not proof that the original
brain is ready to replace Gemini. Production remains unchanged.
## V0.9 replacement-candidate runtime milestone

V0.9 adds a persistent end-to-end chat runtime for an isolated original-brain
candidate. `candidate_runtime.py` composes the existing `IntegratedBrain` with
the checkpoint-backed inference engine and a durable SQLite conversation log.

- `conversation_store.py` stores user/assistant turns in order, isolates
  conversation IDs, returns bounded recent history, and commits both sides of a
  turn atomically. Invalid or incomplete turns are not partially stored.
- `PersistentCandidateRuntime` loads prior conversation context before each
  response and commits the new turn only after generation succeeds. A failed
  generation therefore does not leave a half-written exchange.
- The candidate API exposes `POST /v1/chat` with an optional conversation ID.
  The first call creates an ID; later calls pass that ID to continue the same
  session. `NOVA_BRAIN_STATE_DIR` controls the local SQLite state directory.
- Existing `/v1/generate` and `/v1/assist` routes remain available. The
  candidate endpoint uses the integrated memory/knowledge/learning/performance
  stores and the persistent conversation history together.
- Bearer-token authentication remains available through
  `NOVA_BRAIN_API_TOKEN`. State and model loading are configured independently
  from the production Gemini-backed service.
- Tests cover restart persistence, conversation isolation, bounded history,
  atomic turn storage, failed-generation behaviour, follow-up context, API
  authentication, validation, and API restart continuity.

This completes the **candidate runtime software path**, not the neural model's
real-world training or replacement qualification. The current starter
Transformer is not a capable trained assistant merely because this runtime
works. A real candidate still needs a sufficiently large, reviewed Hindi and
English corpus, substantial training, independent held-out task benchmarks,
latency/resource measurements, and human evaluation. V0.9 does not promote a
checkpoint, deploy a service, change the production UI/backend, or remove
Gemini. Production replacement remains blocked until those real measurements
pass and Master explicitly approves the switch.


## V1.0 stable original-brain milestone

V1.0 adds an evidence-based release qualification gate in
`release_readiness.py`. It requires immutable SHA-256 identities for the
candidate checkpoint, training corpus and held-out dataset; passing evidence
for language, conversation, knowledge, instructions, reasoning, memory,
tool-use, coding and latency benchmarks; a passed human evaluation; a passed
security review; and a successful rollback test.

The report is deterministic and identifies missing or failed evidence. A
passing report only qualifies a candidate for Master's review. The gate
explicitly cannot approve production, promote a checkpoint, deploy a service,
or switch the live Gemini-backed assistant. Real benchmark evidence must come
from actual reviewed datasets and measured candidate runs; synthetic unit
fixtures only test the gate's behaviour and do not qualify a real model.

V1.0 is the stable software and qualification framework milestone, not a claim
that the starter Transformer is already a capable independent assistant.
Production remains unchanged until a real candidate is trained, measured,
reviewed and explicitly approved by Master.


## V1.1 neural-training preflight foundation

V1.1 begins the transition from the stable software framework to measurable
neural training. `preflight.py` provides a read-only audit before a training
run: it validates the existing approval/provenance corpus contract, hashes the
exact corpus and tokenizer definition, counts encoded train/evaluation tokens
and supervised windows, records explicit language labels, measures the model
parameter count, and reports available CUDA hardware.

Run the audit before training:

```bash
python -m nova_core.original_brain.cli preflight --data path/to/approved-corpus.jsonl --device cpu
```

For a BPE vocabulary learned only from approved training records:

```bash
python -m nova_core.original_brain.cli preflight --data path/to/approved-corpus.jsonl --device cpu --bpe-vocab-size 4000
```

The audit is read-only. It never approves data, fetches sources, trains weights,
creates a checkpoint, or estimates a guaranteed training time. A complete
Hindi/English label profile is a data-readiness signal, not a language-quality
certificate. Hardware memory figures are partial estimates and do not include
activations or runtime workspaces.

**V1.1 status:** preflight implementation and CI validation complete.
**V1.2–V1.5 status:** implementation committed and CI-verified. V1.6–V2.0
software foundations are described below; real-world training and replacement
qualification remain separate evidence requirements. Gemini and production
remain unchanged.


## V1.2–V1.5 neural model and training foundations

These milestones add a second, separate neural architecture and explicit
training recipes on the isolated research branch. They do not modify the
V1.0/V1.1 checkpoint format or production model.

### V1.2 — NOVA V2 architecture

`model_v2.py` implements a pre-normalized decoder-only Transformer using
RMSNorm, rotary positional embeddings, causal scaled-dot-product attention,
SwiGLU feed-forward blocks, configurable tied embeddings, and strict shape and
finite-loss checks. The architecture has a distinct checkpoint identifier so
V1 starter checkpoints cannot be silently mistaken for V2 weights.

### V1.3 — document-isolated causal pretraining

`pretraining_v2.py` packs each approved document independently into causal
training windows, never concatenating unrelated source documents. It trains
from scratch, evaluates on the separate approved evaluation split, records
corpus identity, token/window counts and held-out loss/perplexity, verifies the
serialized checkpoint, and atomically replaces only the requested candidate
file. Training requires a valid provenance corpus and both train and eval data.

Example:

```bash
python -m nova_core.original_brain.cli v2-pretrain --data approved-corpus.jsonl --checkpoint artifacts/nova-v2-base.pt --device cpu
```

### V1.4 — conversation fine-tuning

`supervised_v2.py` supports approved multi-turn conversation records. It
constructs a separate supervised example for each assistant turn and masks
user/system context from the loss. The trainer can initialise from a verified
V2 pretraining checkpoint and reports held-out assistant-response metrics.

### V1.5 — instruction fine-tuning

The same supervised trainer supports explicitly stage-labelled
prompt/response instruction examples. It requires `training_stage` to be
`instruction`, masks prompt tokens from the loss, evaluates on held-out
instruction responses, and can warm-start from a previous verified V2
checkpoint.

Example conversation stage:

```bash
python -m nova_core.original_brain.cli v2-supervised --data approved-corpus.jsonl --initial-checkpoint artifacts/nova-v2-base.pt --checkpoint artifacts/nova-v2-conversation.pt --stage conversation --device cpu
```

Example instruction stage:

```bash
python -m nova_core.original_brain.cli v2-supervised --data approved-corpus.jsonl --initial-checkpoint artifacts/nova-v2-conversation.pt --checkpoint artifacts/nova-v2-instruction.pt --stage instruction --device cpu
```

All V2 training is explicit and offline. It never fetches or approves data,
reads private production conversations, promotes a model, or deploys a
checkpoint. The architecture and tiny CI training fixtures demonstrate
software behaviour only. A useful assistant still requires a large,
rights-cleared, diverse Hindi/English corpus, suitable compute, real training,
independent held-out benchmarks, latency/resource tests and human evaluation.
**V1.2–V1.5 implementation is committed and CI-verified.** Real-world
training evidence remains a separate requirement.


## V1.6–V2.0 independent-learning and qualification foundations

These five milestones add distinct data, preference, tool-use, adversarial and
release-evidence capabilities. They remain offline research components on
`nova-original-brain`; none is wired into production.

### V1.6 — reproducible corpus audit

`data_audit.py` produces a read-only report with an exact corpus SHA-256,
record/character/byte totals, split/language/stage/licence/source distributions,
duplicate locations and the existing corpus validator's errors. It never
approves records or changes data. The report is a reproducibility and review
aid, not a factual-quality or licence certificate.

### V1.7 — preference-data foundation

`preference_dataset.py` validates approved chosen/rejected response pairs,
their provenance, supported licence labels, HTTPS source references, distinct
responses and train/evaluation prompt isolation. It produces an exact dataset
manifest. This milestone prepares reviewed preference data; it does not yet
claim a trained DPO/RLHF model or automatically infer human preferences.

### V1.8 — tool-use trace foundation

`tool_traces.py` validates approved demonstrations against an explicit
registered-tool allowlist, rejects credential-bearing argument keys, checks
confirmation state for protected actions, and requires separate train/eval
records. It only validates traces; it does not execute tools or grant NOVA
runtime permissions.

### V1.9 — adversarial privacy and action-claim probes

`adversarial_eval.py` checks candidate outputs against explicit canary-secret
leakage probes and detects a small set of false-completion claims for
unauthorised protected actions. Results are fingerprinted. These are
deterministic heuristic probes, not a complete penetration test, security
review, or broad safety benchmark.

### V2.0 — evidence-based independent-brain release gate

`release_v2.py` requires immutable hashes for the checkpoint, corpus,
held-out set, preference set and tool-trace set; a real training-run identifier;
passing benchmark categories; corpus audit; adversarial probes; human review;
security review; and rollback evidence. Passing only makes a candidate
eligible for Master's review. The gate cannot approve, promote, deploy or
switch the production brain.

Run the milestone regression tests:

```bash
python -m unittest nova_core.original_brain.test_v16_v20 -v
```

**V1.6–V2.0 software foundation status:** implemented; CI verification pending.
**Independent assistant status:** not yet qualified. No real large-scale
pretraining, preference optimisation, production tool-use training, independent
human evaluation or replacement run has been performed by these code changes.
A green CI run verifies software behaviour only. Production Gemini and the
existing NOVA application remain untouched.


## V2.1 — real training operations

V2.1 adds reusable operations around the existing V2 pretraining and
supervised fine-tuning engines without duplicating those trainers:

- `training_infrastructure.py` reports available CPU/CUDA hardware, validates
  a requested device and precision, estimates parameter and fp32 weight
  storage, and calculates effective batch size. The memory figure is weights
  only, not a promise that a full training run will fit.
- The same module verifies V2 checkpoint architecture, tokenizer metadata,
  tensor presence and finite weights, and reports a SHA-256 fingerprint.
- `TrainingRunLedger` records running/completed/failed offline experiments,
  exact dataset and checkpoint hashes, configuration and metrics in SQLite.
  It stores metadata only and never promotes or deploys a checkpoint.
- `preference_training_v2.py` implements Direct Preference Optimisation
  (DPO) using an immutable frozen reference model, approved train/evaluation
  preference pairs, response-only log probabilities, finite-gradient checks,
  held-out preference accuracy and atomic candidate checkpoint writing.
  It refuses to overwrite a candidate and does not register, promote or deploy.
- `training_ops.py` provides command-line hardware planning, checkpoint
  inspection and DPO candidate training.

Examples:

```bash
python -m nova_core.original_brain.training_ops plan --device auto
python -m nova_core.original_brain.training_ops inspect-checkpoint --checkpoint path/to/model.pt
python -m nova_core.original_brain.training_ops dpo --data approved-preferences.jsonl --initial-checkpoint base.pt --candidate-checkpoint dpo-candidate.pt --device cuda
python -m unittest nova_core.original_brain.test_training_infrastructure -v
```

V2.1 is a software-infrastructure milestone. It does not mean that a large
Hindi/English corpus has been acquired, that a capable model has been trained,
or that Gemini has been replaced. GPU availability is detected, not provisioned;
large-scale training still requires an external compute environment and
sufficient licensed data. All candidate work remains isolated from production.


## V2.2 — reproducible dataset engineering

V2.2 adds `dataset_engineering.py` around the existing provenance-aware
curation, corpus validation and data-audit modules. It does not replace them.

- Builds a deterministic prepared corpus from explicitly approved records only;
  pending and rejected material is excluded and counted.
- Validates source and licence URLs, accepted licence labels, language metadata,
  curriculum stage, minimum text length and duplicate-normalised text.
- Splits at the source-URL group level, so records from one source cannot be
  distributed across train and evaluation. The seed makes the result repeatable.
- Writes canonical JSONL atomically and refuses to overwrite existing output
  unless the caller explicitly opts in.
- Generates a dataset manifest with exact SHA-256, byte/record counts, split
  sizes, language/stage distributions, source-group leakage checks and optional
  tokenizer token counts/fingerprint.
- Verifies a prepared dataset against a previously generated manifest.
- Does not grant approval, verify the truth of a licence, fetch material,
  certify factual correctness, train a model, or touch production.

Examples:

```bash
python -m nova_core.original_brain.dataset_engineering prepare --source reviewed-inbox-export.jsonl --output prepared-corpus.jsonl --eval-fraction 0.1 --seed 42
python -m nova_core.original_brain.dataset_engineering manifest --dataset prepared-corpus.jsonl
python -m unittest nova_core.original_brain.test_dataset_engineering -v
```

V2.2 is dataset-engineering software. A real reviewed corpus still needs to be
assembled and licensed, and its quality and language balance must be inspected
before any large-scale training run.

## V2.3 — verified checkpoint lineage

V2.3 connects the existing training-run and dataset evidence to the actual
model artifact without duplicating either subsystem. `checkpoint_lineage.py`
creates a deterministic sidecar manifest containing:

- Exact SHA-256 hashes for the checkpoint and training dataset.
- A canonical tokenizer-metadata fingerprint and the model architecture/config.
- The training stage, training configuration and held-out metrics supplied by
  the completed run.
- The exact parent checkpoint hash for supervised or preference fine-tuning.

The verifier checks artifact bytes, architecture, model config, tokenizer
fingerprint and parent lineage. Sidecars are written atomically and are not
overwritten unless explicitly requested. Invalid JSON values, unsupported
architectures, missing weights and non-finite tensors are rejected.

Example:

```python
from nova_core.original_brain.checkpoint_lineage import (
    build_checkpoint_manifest, write_checkpoint_manifest,
    verify_checkpoint_manifest,
)

manifest = build_checkpoint_manifest(
    "candidate.pt", "prepared-corpus.jsonl",
    stage="conversation",
    training_config={"epochs": 2, "seed": 11},
    metrics={"heldout_loss": 1.25},
    parent_checkpoint_path="base.pt",
)
write_checkpoint_manifest("candidate.manifest.json", manifest)
report = verify_checkpoint_manifest(
    "candidate.manifest.json", "candidate.pt", "prepared-corpus.jsonl",
    parent_checkpoint_path="base.pt",
)
```

V2.3 provides artifact provenance and tamper detection. It does not certify
model quality, prove that metrics are truthful, promote a checkpoint, or
deploy/switch production. Training evidence must be supplied from the actual
run, and all candidate work remains isolated from production.

## V2.4–V3.0 integrated capability roadmap and audit

The following milestones deliberately reuse capabilities already present in the
package. A milestone is not considered complete merely because a version label
exists; its tests must pass, and model-quality claims require real training and
held-out evidence.

### V2.4 — incremental inference

`cached_inference_v2.py` adds request-local per-layer key/value caching for
`NovaLanguageModelV2`. It supports prompt prefill, single-token decoding and
multi-token continuation with an explicit causal mask. Cache shape, batch,
layer-count and context limits are validated. The cache is ephemeral and is
not written into checkpoints. `V2CachedGenerator` currently provides bounded
greedy decoding. Cached logits are tested against the uncached full forward
path. This is an inference implementation, not a speed claim; benchmark on
target hardware before claiming a measured latency improvement.

### V2.5 — conversation intelligence foundation

The existing `supervised_v2.py` conversation stage builds assistant-turn
training examples from approved multi-turn records, masks prompt/context tokens
from the loss, and evaluates on held-out assistant responses. The persistent
conversation store and candidate runtime preserve bounded multi-turn history.
These components provide the training and runtime foundations; conversational
quality still depends on the real approved corpus and training run.

### V2.6 — tool intelligence foundation

The existing `agent.py` provides an explicitly allowlisted, bounded,
replanning tool loop with per-step confirmation gates and visible failure
observations. `tool_traces.py` validates approved demonstrations against the
tool allowlist and credential-key checks. V2.1 preference training supplies
DPO support. Training on tool traces does not itself grant runtime permissions;
execution remains restricted to explicitly registered handlers.

### V2.7 — memory intelligence foundation

The existing memory and semantic-memory modules provide persistent reviewed
memory, lexical and optional learned semantic retrieval, association links,
hybrid ranking and retrieval diagnostics. `IntegratedBrain` composes these
stores with response generation. Memory retrieval is not the same as a model
having learned a personal fact into its weights; persistent memory remains a
separate, inspectable store.

### V2.8 — reliability and adversarial evaluation

The existing capability-validation, candidate-validation, adversarial and
release-evidence modules cover synthetic capability probes, held-out benchmark
gates, canary leakage probes, false protected-action claims and evidence
completeness. These tests are not a complete security audit or proof of
hallucination-free behaviour. Realistic independent test sets and human review
remain necessary.

### V2.9 — independent candidate integration

The existing `candidate_runtime.py`, `candidate_api` and conversation store
compose a checkpoint-backed generator with the integrated cognitive runtime
and durable conversations. The candidate remains isolated; integration does
not automatically promote or deploy it.

### V3.0 — original-brain release candidate

The existing `release_v2.py` and release-readiness evidence gates define the
owner-review boundary. V3.0 requires a real trained checkpoint, exact dataset
and tokenizer lineage, held-out capability results, latency/resource evidence,
human evaluation, security review and rollback evidence. A green software CI
run alone does not satisfy these requirements. The gate cannot switch the
production Gemini-backed assistant. Only Master can approve a later replacement
after reviewing actual results.

**V2.4 implementation status:** KV-cached inference and correctness tests are
added to the isolated branch; CI must pass before this milestone is marked
green. **V2.5–V3.0:** the listed software foundations already exist and are
covered by the existing suite, but the final V3.0 trained-model qualification
remains pending real-world training and evidence.


## Teacher-authored curriculum to V2 training bridge

`curriculum_training_compiler.py` converts reviewed teacher-authored lesson JSONL
into the V2 supervised instruction schema. It does not approve lessons. Each
lesson must already have:

- `owner_approved: true` and `approved_for_training: true`;
- an owner-assigned `train`, `validation`, or `eval` split;
- a distinct, HTTPS source URL and verified allowlisted licence metadata;
- a unique lesson ID and complete explanation, example, prompt and reference answer.

The compiler rejects a pending lesson, a missing split, a source URL shared across
splits, unsupported licence evidence, and any corpus failing the existing
provenance/leakage validator. It writes an exact-byte SHA-256 approval manifest
for the separate `approved_training_runner.py`. The manifest is an authorization
for that exact dataset, not a training command.

Example (only after individually reviewing and annotating the source lessons):

```bash
python -m nova_core.original_brain.curriculum_training_compiler \
  --source reviewed-lessons.jsonl \
  --output artifacts/approved-instruction.jsonl \
  --manifest artifacts/approved-instruction.manifest.json \
  --owner-approved
```

The current teacher batches are still curriculum-only and pending review, so they
cannot be compiled by this command as-is. No V2 base checkpoint is currently
stored in this repository branch. Training therefore cannot start until a valid
base checkpoint is supplied separately. The compiler and tests do not train,
create a checkpoint, promote a model, or touch production.
