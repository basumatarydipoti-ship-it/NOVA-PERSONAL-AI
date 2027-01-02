"""V3.2–V3.5 connected software acceptance tests.

Tiny synthetic fixtures exercise real module hand-offs only. They are not
training data, model-quality evidence, or a claim of replacement readiness.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .dataset_engineering import build_dataset_manifest
from .memory import MemoryStore
from .model_v2 import NovaV2Config
from .pretraining_v2 import PretrainingConfig, train_v2_pretraining
from .semantic_benchmark import SemanticBenchmarkCase, evaluate_semantic_benchmark
from .semantic_index import SemanticMemoryIndex
from .semantic_memory import SemanticMemoryEncoder, SemanticPair, SemanticTrainingConfig
from .supervised_v2 import SupervisedTrainingConfig, train_v2_supervised
from .tokenizer import ByteTokenizer


class V32V35PipelineAcceptanceTests(unittest.TestCase):
    def _write_corpus(self, path: Path) -> None:
        rows = []
        # Each source is isolated to one split. Both supervised stages have
        # train and held-out examples; all records are explicitly approved.
        specs = [
            ("en", "conversation", "train"),
            ("hi", "conversation", "train"),
            ("en", "conversation", "eval"),
            ("hi", "conversation", "eval"),
            ("en", "conversation", "validation"),
            ("hi", "conversation", "validation"),
            ("en", "instruction", "train"),
            ("hi", "instruction", "train"),
            ("en", "instruction", "eval"),
            ("hi", "instruction", "eval"),
            ("en", "instruction", "validation"),
            ("hi", "instruction", "validation"),
        ]
        for index, (language, stage, split) in enumerate(specs):
            row = {
                "text": (
                    f"Training document {index} contains useful language examples. "
                    "This synthetic text is only for software integration tests."
                ),
                "source_title": f"Synthetic fixture {index}",
                "source_url": f"https://example.org/source/{index}",
                "license": "CC-BY-4.0",
                "license_url": "https://example.org/license",
                "language": language,
                "split": split,
                "approved_for_training": True,
                "training_stage": stage,
            }
            if stage == "conversation":
                row["messages"] = [
                    {"role": "user", "content": f"Question number {index}?"},
                    {"role": "assistant", "content": f"Answer number {index}."},
                ]
            else:
                row["prompt"] = f"Explain concept number {index}."
                row["response"] = f"Concept number {index} is explained here."
            rows.append(row)
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def test_v32_to_v35_connected_research_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "approved-fixture.jsonl"
            self._write_corpus(corpus)

            # V3.2: exact-byte manifest and provenance/split audit.
            manifest = build_dataset_manifest(corpus, ByteTokenizer())
            self.assertTrue(manifest["validation_passed"])
            self.assertEqual(manifest["records"], 12)
            self.assertFalse(manifest["source_group_leakage"])
            self.assertEqual(manifest["languages"], {"en": 6, "hi": 6})

            # V3.3: actual tiny base-model training and held-out evaluation.
            tokenizer = ByteTokenizer()
            config = NovaV2Config(
                vocab_size=tokenizer.vocab_size,
                max_sequence_length=64,
                width=16,
                layers=1,
                heads=2,
                ffn_multiplier=2.0,
            )
            base = root / "base.pt"
            pretrain = train_v2_pretraining(
                corpus, base, model_config=config, tokenizer=tokenizer,
                training_config=PretrainingConfig(epochs=1, batch_size=1, seed=7),
            )
            self.assertTrue(base.exists())
            self.assertGreater(pretrain["steps"], 0)
            self.assertTrue(pretrain["heldout"]["loss"] >= 0)

            # V3.4: conversation then instruction SFT, each warm-starting from
            # the preceding checkpoint and evaluating on its held-out split.
            conversation = root / "conversation.pt"
            conv_report = train_v2_supervised(
                corpus, conversation, model_config=config, tokenizer=tokenizer,
                stage="conversation",
                training_config=SupervisedTrainingConfig(epochs=1, batch_size=1, seed=8),
                initial_checkpoint_path=base,
            )
            instruction = root / "instruction.pt"
            inst_report = train_v2_supervised(
                corpus, instruction, model_config=config, tokenizer=tokenizer,
                stage="instruction",
                training_config=SupervisedTrainingConfig(epochs=1, batch_size=1, seed=9),
                initial_checkpoint_path=conversation,
            )
            self.assertTrue(conversation.exists() and instruction.exists())
            self.assertGreater(conv_report["heldout"]["response_tokens"], 0)
            self.assertGreater(inst_report["heldout"]["response_tokens"], 0)

            # V3.5: train a separate semantic memory encoder, benchmark retrieval,
            # and verify an index can find active memories and detect staleness.
            train_pairs = [
                SemanticPair("solar plant revenue", "income from a solar farm", True, True, "synthetic-train"),
                SemanticPair("motorcycle maintenance", "servicing a bike engine", True, True, "synthetic-train"),
                SemanticPair("solar plant revenue", "banana bread recipe", False, True, "synthetic-train"),
                SemanticPair("motorcycle maintenance", "ocean weather report", False, True, "synthetic-train"),
            ]
            eval_pairs = [
                SemanticPair("family budget plan", "household spending plan", True, True, "synthetic-eval"),
                SemanticPair("python programming", "writing software in Python", True, True, "synthetic-eval"),
                SemanticPair("family budget plan", "mountain photography", False, True, "synthetic-eval"),
                SemanticPair("python programming", "garden soil preparation", False, True, "synthetic-eval"),
            ]
            encoder = SemanticMemoryEncoder(
                SemanticTrainingConfig(input_dim=128, embedding_dim=16, epochs=2, batch_size=4, seed=11)
            )
            losses = encoder.fit(train_pairs, validation_pairs=eval_pairs)
            self.assertTrue(encoder.is_trained)
            self.assertTrue(losses)
            benchmark = evaluate_semantic_benchmark(
                encoder,
                [SemanticBenchmarkCase(
                    query="household spending",
                    candidates=("family budget plan", "mountain photography"),
                    relevant_indices=frozenset({0}),
                    group="en",
                    approved=True,
                    source="synthetic-evaluation",
                )],
                k=2,
            )
            self.assertEqual(benchmark["cases"], 1)

            store = MemoryStore(root / "memories.sqlite")
            store.add("Family budget plan and monthly household spending.", tags=("finance",))
            store.add("Motorcycle maintenance schedule and service notes.", tags=("vehicle",))
            index = SemanticMemoryIndex.build(store, encoder)
            found = index.search("household spending plan", store, encoder, limit=2)
            self.assertTrue(found)
            index_path = root / "memory-index.pt"
            index.save(index_path)
            loaded = SemanticMemoryIndex.load(index_path)
            self.assertEqual(len(loaded.entries), 2)
            store.add("A newly added memory makes the old index stale.")
            with self.assertRaises(RuntimeError):
                loaded.search("new memory", store, encoder)

    def test_manifest_refuses_unapproved_or_leaking_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            self._write_corpus(path)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            rows[0]["approved_for_training"] = False
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_dataset_manifest(path)


if __name__ == "__main__":
    unittest.main()
