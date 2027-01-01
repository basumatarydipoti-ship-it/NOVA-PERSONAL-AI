"""Tests for read-only OERSI metadata discovery."""
from __future__ import annotations

import json
import unittest
from urllib.parse import parse_qs, urlparse

from .discovery import OERSIDiscovery, OERSI_SEARCH_ENDPOINT


class OERSIDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def fake_fetch(url, *, timeout, max_bytes):
            self.calls.append((url, timeout, max_bytes))
            return json.dumps({
                "hits": {"hits": [
                    {"_id": "r1", "_source": {
                        "name": {"en": "Open algebra"},
                        "mainEntityOfPage": {"@id": "https://resource.example.org/algebra"},
                        "description": "A reviewed candidate resource.",
                        "inlanguage": "en",
                        "license": {"name": "CC BY 4.0", "@id": "https://creativecommons.org/licenses/by/4.0/"},
                        "sourceOrganization": {"name": "Example University"},
                    }},
                    {"_id": "r2", "_source": {
                        "name": "Hindi grammar",
                        "url": "http://insecure.example.org/page",
                        "inlanguage": "hi",
                    }},
                    {"_id": "r3", "_source": {
                        "name": "No language metadata",
                        "url": "https://resource.example.org/unknown",
                    }},
                ]}
            }).encode()

        self.discovery = OERSIDiscovery(fetcher=fake_fetch)

    def test_search_returns_metadata_without_downloading_or_approving(self):
        results = self.discovery.search("algebra", language="en", limit=5)
        self.assertEqual(len(results), 1)
        item = results[0]
        self.assertEqual(item.title, "Open algebra")
        self.assertEqual(item.resource_url, "https://resource.example.org/algebra")
        self.assertEqual(item.license_name, "CC BY 4.0")
        self.assertEqual(item.license_url, "https://creativecommons.org/licenses/by/4.0/")
        self.assertEqual(item.provider, "Example University")
        self.assertEqual(item.record_id, "r1")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(urlparse(self.calls[0][0]).hostname, "oersi.org")
        self.assertEqual(parse_qs(urlparse(self.calls[0][0]).query), {"q": ["algebra"], "size": ["5"]})

    def test_language_filter_does_not_guess_missing_language(self):
        results = self.discovery.search("grammar", language="hi")
        self.assertEqual([item.title for item in results], ["Hindi grammar"])
        self.assertIsNone(results[0].resource_url)

    def test_unfiltered_search_keeps_records_but_rejects_non_https_resource_url(self):
        results = self.discovery.search("learning")
        self.assertEqual(len(results), 3)
        self.assertIsNone(results[1].resource_url)
        self.assertIsNone(results[2].language)

    def test_invalid_query_language_and_limit_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "query"):
            self.discovery.search(" ")
        with self.assertRaisesRegex(ValueError, "language"):
            self.discovery.search("math", language="fr")
        with self.assertRaisesRegex(ValueError, "limit"):
            self.discovery.search("math", limit=100)


if __name__ == "__main__":
    unittest.main()
