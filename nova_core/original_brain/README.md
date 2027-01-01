# NOVA Original Brain

An isolated research implementation of NOVA's independently developed intelligence stack.
This package is intentionally separate from the production Gemini-backed runtime.

## Development principles

- No external model-provider SDK or API is required by this package.
- The first milestone is architecture, data contracts, and evaluation—not pretending a scaffold is already a capable language model.
- Experiences are not automatically treated as training data.
- Training candidates require explicit approval and must pass privacy and quality checks.
- Model versions must be evaluated before promotion; the current production brain remains untouched.

## Planned layers

1. Neural foundation: tokenizer, model definition, training pipeline, checkpoints.
2. Cognitive runtime: context assembly, reasoning loop, planning, and tool routing.
3. Memory: durable facts and episodic records with provenance and correction support.
4. Learning: experience capture, feedback labels, curated datasets, offline training, evaluation.
5. Serving: versioned local inference API with health and model metadata.

## Current status

This is the isolated foundation only. It does not yet contain a trained model, inference engine, automatic training loop, or production integration.
