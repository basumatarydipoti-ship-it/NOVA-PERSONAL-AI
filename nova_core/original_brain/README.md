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
- The byte tokenizer is deterministic, lossless for UTF-8 text, and has no external vocabulary dependency.
- Experiences are not automatically treated as training data.
- Dataset records must explicitly set `approved_for_training: true`; private conversations are excluded by default.
- Training is an explicit offline action. Nothing starts automatically.
- Model versions must be evaluated before promotion; the current production brain remains untouched.

## Neural foundation

- `identity.py`: founder provenance and required form of address.
- `tokenizer.py`: byte-level tokenizer with BOS/EOS tokens.
- `model.py`: compact causal Transformer with next-token prediction and generation.
- `dataset.py`: JSONL loader and fixed-length token windows with an approval gate.
- `training.py`: deterministic offline training loop and atomic checkpoint saving.
- `test_neural_foundation.py`: identity, tokenizer and dataset-gate smoke tests.

Install the optional research dependency in a separate development environment:

```bash
python -m pip install -r nova_core/original_brain/requirements-neural.txt
```

A JSONL training file contains one JSON object per line:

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

Run the package tests with:

```bash
python -m unittest nova_core.original_brain.test_neural_foundation -v
```

## Important limitations

This is an untrained starter model, not yet a useful conversational assistant. A byte tokenizer is inefficient, and a small randomly initialized Transformer will produce poor text until it has a sufficiently large, carefully curated dataset and substantial training. No model has been trained or deployed by adding these files.

## Planned layers

1. Neural foundation: improve tokenizer, model, training and evaluation.
2. Cognitive runtime: context assembly, reasoning, planning and tool routing.
3. Memory: durable facts and episodic records with provenance and correction support.
4. Learning: experience capture, feedback labels, curated datasets, offline training and evaluation.
5. Serving: versioned independent inference API with health and model metadata.
6. Promotion: benchmark, test, then explicitly approve a checkpoint before serving it.

## Current status

The first trainable neural foundation is implemented on the isolated research branch. It is not connected to production NOVA, has no trained checkpoint, and has not been deployed.
