import json
import tempfile
import unittest
from pathlib import Path

from .candidate_pipeline import evaluate_v2_checkpoint
from .model_v2 import NovaV2Config, NovaLanguageModelV2
from .tokenizer import ByteTokenizer, tokenizer_to_dict


class CandidatePipelineTests(unittest.TestCase):
    def test_v2_heldout_evaluation_reports_response_metrics(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenizer = ByteTokenizer()
            config = NovaV2Config(vocab_size=tokenizer.vocab_size, max_sequence_length=128,
                                  width=32, layers=1, heads=4)
            model = NovaLanguageModelV2(config)
            checkpoint = root / "base.pt"
            payload = model.checkpoint_payload()
            payload["tokenizer"] = tokenizer_to_dict(tokenizer)
            torch.save(payload, checkpoint)
            dataset = root / "data.jsonl"
            records = []
            for split, suffix in (("train", "train"), ("validation", "validation"), ("eval", "heldout")):
                records.append({
                    "source_title": "fixture", "source_url": "https://example.org/fixture-" + suffix,
                    "license": "CC-BY-4.0", "license_url": "https://example.org/license",
                    "split": split, "approved_for_training": True, "training_stage": "instruction",
                    "prompt": "Explain a solar cell.", "response": "It converts light into electricity.",
                    "text": f"Explain a solar cell. It converts light into electricity. {suffix}",
                })
            dataset.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            metrics = evaluate_v2_checkpoint(dataset=dataset, checkpoint=checkpoint, stage="instruction")
        self.assertGreater(metrics["tokens"], 0)
        self.assertGreater(metrics["examples"], 0)
        self.assertGreater(metrics["perplexity"], 0)


if __name__ == "__main__":
    unittest.main()
