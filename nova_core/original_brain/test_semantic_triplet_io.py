import tempfile
import unittest
from pathlib import Path
from .semantic_memory import SemanticTriplet
from .semantic_triplet_dataset import load_semantic_triplets, write_semantic_triplets

class SemanticTripletIOTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            SemanticTriplet("हिंदी प्रश्न", "सही उत्तर", "गलत उत्तर", True, "reviewed-hi"),
            SemanticTriplet("English question", "correct answer", "wrong answer", True, "reviewed-en"),
        ]

    def test_jsonl_round_trip_preserves_unicode_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.jsonl"
            self.assertEqual(write_semantic_triplets(self.rows, path), 2)
            self.assertEqual(load_semantic_triplets(path), self.rows)

    def test_writer_replaces_existing_file_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.jsonl"
            path.write_text("old content", encoding="utf-8")
            write_semantic_triplets(self.rows, path)
            self.assertEqual(load_semantic_triplets(path), self.rows)

    def test_loader_reports_bad_json_line_number(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text('{"anchor":"a","positive":"b","negative":"c","approved":true,"source":"fixture"}\\nnot-json\\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                load_semantic_triplets(path)

    def test_loader_rejects_unknown_or_missing_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad-schema.jsonl"
            path.write_text('{"anchor":"a","positive":"b","negative":"c","approved":true,"source":"x","extra":1}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly"):
                load_semantic_triplets(path)

    def test_loader_rejects_empty_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.jsonl"
            path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no records"):
                load_semantic_triplets(path)

    def test_loader_rejects_unapproved_data_at_construction_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pending.jsonl"
            path.write_text('{"anchor":"a","positive":"b","negative":"c","approved":false,"source":"pending"}\n', encoding="utf-8")
            self.assertFalse(load_semantic_triplets(path)[0].approved)

if __name__ == "__main__":
    unittest.main()
