"""Tests for NOVA's human-reviewed learning-source catalogue."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from .source_catalogue import SourceCatalogue, seed_reference_sources


class SourceCatalogueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.catalogue = SourceCatalogue(Path(self.temp.name) / "sources.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def add(self, **changes):
        values = dict(
            name="Open learning library",
            homepage_url="https://learn.example.org/",
            languages=("en",),
            stages=("language", "knowledge"),
            description="Candidate educational source",
        )
        values.update(changes)
        return self.catalogue.add_candidate(**values)

    def test_new_source_is_candidate_and_not_allowlisted(self):
        item = self.add()
        self.assertEqual(item.status, "candidate")
        self.assertEqual(self.catalogue.approved_hosts(), frozenset())

    def test_filters_by_language_stage_and_status(self):
        self.add()
        self.add(
            name="Hindi conversation library",
            homepage_url="https://hindi.example.org/",
            languages=("hi",),
            stages=("conversation",),
        )
        self.assertEqual(len(self.catalogue.list(language="en", stage="language")), 1)
        self.assertEqual(len(self.catalogue.list(language="hi", stage="conversation")), 1)
        self.assertEqual(self.catalogue.list(status="approved"), [])

    def test_approval_requires_explicit_accepted_license(self):
        item = self.add()
        with self.assertRaisesRegex(ValueError, "accepted"):
            self.catalogue.review(item.source_id, approve=True)
        with self.assertRaisesRegex(ValueError, "accepted"):
            self.catalogue.review(
                item.source_id, approve=True, license_name="Unknown",
                license_url="https://example.org/license",
            )

    def test_approved_source_contributes_exact_host(self):
        item = self.add()
        reviewed = self.catalogue.review(
            item.source_id, approve=True, license_name="CC-BY-4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            note="Exact source page and licence terms checked manually.",
        )
        self.assertEqual(reviewed.status, "approved")
        self.assertEqual(self.catalogue.approved_hosts(), frozenset({"learn.example.org"}))

    def test_rejected_source_never_contributes_host(self):
        item = self.add()
        self.catalogue.review(item.source_id, approve=False, note="Not suitable.")
        self.assertEqual(self.catalogue.approved_hosts(), frozenset())

    def test_rejects_http_and_invalid_metadata(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            self.add(homepage_url="http://learn.example.org/")
        with self.assertRaisesRegex(ValueError, "languages"):
            self.add(languages=("fr",))
        with self.assertRaisesRegex(ValueError, "curriculum"):
            self.add(stages=("unknown",))

    def test_reference_seed_is_candidate_only_and_idempotent(self):
        self.assertEqual(seed_reference_sources(self.catalogue), 4)
        self.assertEqual(seed_reference_sources(self.catalogue), 0)
        self.assertEqual(len(self.catalogue.list(status="candidate")), 4)
        self.assertEqual(self.catalogue.approved_hosts(), frozenset())

    def test_duplicate_url_and_second_review_are_rejected(self):
        item = self.add()
        with self.assertRaisesRegex(ValueError, "already"):
            self.add()
        self.catalogue.review(item.source_id, approve=False)
        with self.assertRaisesRegex(ValueError, "only candidate"):
            self.catalogue.review(item.source_id, approve=False)


if __name__ == "__main__":
    unittest.main()
