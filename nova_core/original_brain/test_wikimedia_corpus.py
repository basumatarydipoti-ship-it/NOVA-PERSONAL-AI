import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .curation import MaterialCuration
from .wikimedia_corpus import collect_candidates


class WikimediaCorpusTests(unittest.TestCase):
    def test_articles_enter_pending_inbox_with_revision_and_verified_licence(self):
        page_text = "This is a reviewed-looking encyclopaedia extract. " * 20
        responses = [
            {"query": {"search": [{"pageid": 7}]}},
            {"query": {"pages": [{
                "pageid": 7, "title": "Example article",
                "fullurl": "https://en.wikipedia.org/wiki/Example_article",
                "extract": page_text, "revisions": [{"revid": 12345}],
            }]}},
        ]
        attribution = {"license": {"name": "CC BY-SA 4.0", "url": "https://creativecommons.org/licenses/by-sa/4.0/"}}
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "inbox.sqlite3"
            with patch("nova_core.original_brain.wikimedia_corpus._api", side_effect=responses), patch(
                "nova_core.original_brain.wikimedia_corpus._attribution", return_value=attribution
            ):
                result = collect_candidates(database, language="en", queries=["science"], pause_seconds=0)
            items = MaterialCuration(database).list("pending")
            self.assertEqual(result["pages_added_pending"], 1)
            self.assertFalse(result["training_started"])
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].status, "pending")
            self.assertEqual(items[0].license_name, "CC-BY-SA-4.0")
            self.assertEqual(items[0].stage, "knowledge")
            self.assertIn("oldid=12345", items[0].source_url)


    def test_attribution_licence_title_variant_is_recognized(self):
        from .wikimedia_corpus import _license_details

        payload = {
            "license": {
                "title": "Creative Commons Attribution-ShareAlike 4.0 International",
                "url": "https://creativecommons.org/licenses/by-sa/4.0/",
            }
        }
        self.assertEqual(
            _license_details(payload),
            ("CC-BY-SA-4.0", "https://creativecommons.org/licenses/by-sa/4.0/"),
        )


    def test_page_metadata_endpoint_license_shape_is_supported(self):
        from .wikimedia_corpus import _attribution, _license_details

        payload = {
            "title": "Earth",
            "license": {
                "title": "Creative Commons Attribution-Share Alike 4.0",
                "url": "https://creativecommons.org/licenses/by-sa/4.0/deed.en",
            },
        }
        with patch("nova_core.original_brain.wikimedia_corpus._request_json", return_value=payload) as request:
            result = _attribution("en", "Earth")
        self.assertEqual(
            result["license"],
            payload["license"],
        )
        self.assertIn("/w/rest.php/v1/page/Earth/bare", request.call_args.args[0])
        self.assertEqual(
            _license_details(result),
            ("CC-BY-SA-4.0", "https://creativecommons.org/licenses/by-sa/4.0/deed.en"),
        )

    def test_collection_rejects_invalid_curriculum_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                collect_candidates(
                    Path(directory) / "inbox.sqlite3", language="en",
                    queries=["science"], stage="reasoning",
                )

    def test_unknown_licence_is_skipped(self):
        page_text = "This is a reviewed-looking encyclopaedia extract. " * 20
        responses = [
            {"query": {"search": [{"pageid": 8}]}},
            {"query": {"pages": [{
                "pageid": 8, "title": "Unknown licence",
                "fullurl": "https://en.wikipedia.org/wiki/Unknown_licence",
                "extract": page_text, "revisions": [{"revid": 99}],
            }]}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "inbox.sqlite3"
            with patch("nova_core.original_brain.wikimedia_corpus._api", side_effect=responses), patch(
                "nova_core.original_brain.wikimedia_corpus._attribution",
                return_value={"license": {"name": "Unknown", "url": "https://example.com/license"}},
            ):
                result = collect_candidates(database, language="en", queries=["science"], pause_seconds=0)
            self.assertEqual(result["licence_not_accepted_skipped"], 1)
            self.assertEqual(MaterialCuration(database).list("pending"), [])


    def test_search_retries_transient_wikimedia_busy_error(self):
        from .wikimedia_corpus import _api

        with patch(
            "nova_core.original_brain.wikimedia_corpus._request_json",
            side_effect=[
                RuntimeError("Wikimedia API error cirrussearch-too-busy-error: busy"),
                {"query": {"search": []}},
            ],
        ) as request, patch("nova_core.original_brain.wikimedia_corpus.time.sleep") as sleep:
            result = _api("en", {"action": "query", "list": "search"})
        self.assertEqual(result, {"query": {"search": []}})
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(2)

    def test_rejects_unsupported_language(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                collect_candidates(Path(directory) / "inbox.sqlite3", language="as", queries=["science"])


if __name__ == "__main__":
    unittest.main()
