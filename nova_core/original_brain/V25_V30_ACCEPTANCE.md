# V2.5–V3.0 consolidated acceptance

This acceptance suite reuses the existing conversation, agent, memory,
adversarial-evaluation, candidate-runtime, and release-gate implementations.
It deliberately adds no second implementation of those subsystems.

Run it with:

```bash
python -m unittest nova_core.original_brain.test_milestone_acceptance -v
```

| Milestone | Existing capability exercised |
| --- | --- |
| V2.5 | Multi-turn conversation continuity and SQLite persistence across restart |
| V2.6 | Explicit tool registry, tool execution, and observation-driven replanning |
| V2.7 | Persistent memory through the integrated brain composition root |
| V2.8 | Canary-leak and false protected-action-claim probes |
| V2.9 | Isolated candidate runtime with durable conversation state |
| V3.0 | Release-evidence gate rejects incomplete evidence and never switches production |

A passing suite means the **software integration checks** pass. It does not
mean the neural model has been trained or that a release candidate is ready.
Synthetic fixtures are not a substitute for a real Hindi-English corpus,
training run, held-out benchmarks, human evaluation, security review, and
rollback evidence. Production Gemini remains untouched until Master explicitly
approves a fully evidenced replacement.
