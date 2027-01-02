import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .curation import MaterialCuration
from .wikimedia_corpus import collect_candidates


class WikimediaCorpusTests(unittest.TestCase):
    def test_articles_enter_pending_inbox_without_approval_or_training(self):
        page_text = "This is a reviewed-looking encyclopaedia extract. " * 20
        responses = [
            {"query": {"search": [{"pageid": 7}]}},
            {"query": {"pages": [{
                "pageid": 7, "title": "Example article",
                "fullurl": "https://en.wikipedia.org/wiki/Example_article",
                "extract": page_text,
            }]}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "inbox.sqlite3"
            with patch("nova_core.original_brain.wikimedia_corpus._api", side_effect=responses):
                result = collect_candidates(
                    database, language="en", queries=["science"], pause_seconds=0,
                )
            items = MaterialCuration(database).list("pending")
            self.assertEqual(result["pages_added_pending"], 1)
            self.assertEqual(result["training_started"], False)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].status, "pending")
            self.assertEqual(items[0].license_name, "CC-BY-SA-4.0")

    def test_rejects_unsupported_language(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                collect_candidates(Path(directory) / "inbox.sqlite3",
                                   language="as", queries=["science"])


if __name__ == "__main__":
    unittest.main()
