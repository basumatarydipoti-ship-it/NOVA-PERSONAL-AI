"""Tests for corpus provenance validation and quality reporting."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .corpus import analyze_corpus, validate_corpus


def record(text: str, *, split: str, source_url: str) -> dict:
    return {
        "text": text,
        "approved_for_training": True,
        "source_title": "Reviewed sample",
        "source_url": source_url,
        "license": "CC0-1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "split": split,
    }


class CorpusQualityTests(unittest.TestCase):
    def write_rows(self, root: Path, rows: list[dict]) -> Path:
        path = root / "corpus.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def test_report_counts_hindi_english_and_mixed_scripts_by_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_rows(Path(directory), [
                record("नमस्ते दुनिया", split="train", source_url="https://example.org/hi"),
                record("Hello world", split="validation", source_url="https://example.org/en"),
                record("Hello नमस्ते", split="eval", source_url="https://example.org/mix"),
            ])
            report = analyze_corpus(path)
            self.assertEqual(report["approved_records"], 3)
            self.assertEqual(report["script_profiles"]["devanagari"], 1)
            self.assertEqual(report["script_profiles"]["latin"], 1)
            self.assertEqual(report["script_profiles"]["mixed"], 1)
            self.assertEqual(report["split_script_profiles"]["validation"]["latin"], 1)
            self.assertEqual(report["split_script_profiles"]["eval"]["mixed"], 1)
            self.assertGreater(report["utf8_bytes"], report["characters"])

    def test_validator_rejects_normalized_duplicate_and_source_split_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_rows(Path(directory), [
                record("NOVA learns English", split="train", source_url="https://example.org/shared"),
                record("  nova   learns ENGLISH  ", split="eval", source_url="https://example.org/shared"),
            ])
            errors = validate_corpus(path)["errors"]
            self.assertTrue(any("duplicate text detected" in error for error in errors))
            self.assertTrue(any("across multiple data splits" in error for error in errors))

    def test_validator_rejects_user_prompt_leakage_across_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            train = record("A short answer about arithmetic.", split="train", source_url="https://example.org/train")
            evaluation = record("A different answer about arithmetic.", split="eval", source_url="https://example.org/eval")
            train["messages"] = [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "Four."}]
            evaluation["messages"] = [{"role": "user", "content": "  what is 2+2  "}, {"role": "assistant", "content": "It equals four."}]
            path = self.write_rows(Path(directory), [train, evaluation])
            errors = validate_corpus(path)["errors"]
            self.assertTrue(any("normalized user prompt" in error for error in errors))

    def test_validator_normalizes_hindi_prompt_punctuation(self):
        with tempfile.TemporaryDirectory() as directory:
            train = record("Hindi training response.", split="train", source_url="https://example.org/train-hi")
            evaluation = record("Hindi evaluation response.", split="eval", source_url="https://example.org/eval-hi")
            train["messages"] = [{"role": "user", "content": "Mujhe गणित समझाओ!"}, {"role": "assistant", "content": "Theek hai."}]
            evaluation["messages"] = [{"role": "user", "content": "mujhe गणित समझाओ"}, {"role": "assistant", "content": "Chalo."}]
            path = self.write_rows(Path(directory), [train, evaluation])
            errors = validate_corpus(path)["errors"]
            self.assertTrue(any("normalized user prompt" in error for error in errors))

    def test_distinct_prompts_across_splits_pass_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            train = record("Training text about arithmetic.", split="train", source_url="https://example.org/train")
            evaluation = record("Evaluation text about geometry.", split="eval", source_url="https://example.org/eval")
            train["messages"] = [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "Four."}]
            evaluation["messages"] = [{"role": "user", "content": "What is a triangle?"}, {"role": "assistant", "content": "A three-sided polygon."}]
            path = self.write_rows(Path(directory), [train, evaluation])
            self.assertEqual(validate_corpus(path)["errors"], [])

    def test_distinct_sources_and_text_pass_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_rows(Path(directory), [
                record("Training sample Hindi नमस्ते", split="train", source_url="https://example.org/train"),
                record("Evaluation sample English hello", split="eval", source_url="https://example.org/eval"),
            ])
            result = validate_corpus(path)
            self.assertEqual(result["errors"], [])
            self.assertEqual(result["train_records"], 1)
            self.assertEqual(result["eval_records"], 1)


if __name__ == "__main__":
    unittest.main()
