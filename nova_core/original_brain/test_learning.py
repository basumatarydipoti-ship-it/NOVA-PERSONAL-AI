"""Tests for the human-reviewed self-learning queue."""
import json
import tempfile
import unittest
from pathlib import Path

from .experience import Experience, ExperienceKind
from .learning import LearningQueue


class LearningQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.queue = LearningQueue(self.root / "learning.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def experience(self, **changes):
        values = dict(
            kind=ExperienceKind.CORRECTION,
            summary="NOVA should answer in Hindi and English.",
            source="user feedback",
            consent_for_training=True,
            explicit_correction=True,
        )
        values.update(changes)
        return Experience(**values)

    def test_capture_is_pending_even_when_eligible(self):
        item = self.queue.capture(self.experience())
        self.assertEqual(item.status, "pending")
        self.assertEqual(self.queue.get(item.experience.experience_id).status, "pending")

    def test_unconsented_experience_cannot_be_approved(self):
        item = self.queue.capture(self.experience(consent_for_training=False))
        with self.assertRaises(ValueError):
            self.queue.review(item.experience.experience_id, approve=True)
        self.assertEqual(self.queue.get(item.experience.experience_id).status, "pending")

    def test_explicit_review_approves_eligible_experience(self):
        item = self.queue.capture(self.experience())
        reviewed = self.queue.review(item.experience.experience_id, approve=True, note="Correction verified.")
        self.assertEqual(reviewed.status, "approved")
        self.assertEqual(reviewed.review_note, "Correction verified.")

    def test_rejected_experience_is_not_exported(self):
        item = self.queue.capture(self.experience())
        self.queue.review(item.experience.experience_id, approve=False, note="Not useful.")
        output = self.root / "dataset.jsonl"
        count = self.queue.export_approved(
            output, source_title="Reviewed NOVA feedback",
            source_url="https://example.org/feedback",
            license_name="CC0-1.0",
            license_url="https://creativecommons.org/publicdomain/zero/1.0/",
        )
        self.assertEqual(count, 0)
        self.assertFalse(output.exists())

    def test_export_contains_only_approved_records_and_provenance(self):
        approved = self.queue.capture(self.experience())
        rejected = self.queue.capture(self.experience(summary="Discard this example."))
        self.queue.review(approved.experience.experience_id, approve=True)
        self.queue.review(rejected.experience.experience_id, approve=False)
        output = self.root / "datasets" / "approved.jsonl"
        count = self.queue.export_approved(
            output, source_title="Reviewed NOVA feedback",
            source_url="https://example.org/feedback",
            license_name="CC0-1.0",
            license_url="https://creativecommons.org/publicdomain/zero/1.0/",
        )
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(count, 1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["experience_id"], approved.experience.experience_id)
        self.assertTrue(rows[0]["approved_for_training"])
        self.assertEqual(rows[0]["split"], "train")

    def test_recall_returns_only_approved_relevant_experiences(self):
        approved = self.queue.capture(self.experience(
            summary="NOVA should answer in Hindi and English."
        ))
        pending = self.queue.capture(self.experience(
            summary="NOVA should use a concise Hindi response."
        ))
        rejected = self.queue.capture(self.experience(
            summary="NOVA should answer in Hindi and English."
        ))
        self.queue.review(approved.experience.experience_id, approve=True)
        self.queue.review(rejected.experience.experience_id, approve=False)

        matches = self.queue.retrieve_approved("NOVA Hindi English language")
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].item.experience.experience_id,
                         approved.experience.experience_id)
        self.assertEqual(matches[0].matched_terms, ("english", "hindi", "nova"))
        self.assertGreater(matches[0].score, 0)

    def test_recall_limit_and_query_validation(self):
        with self.assertRaises(ValueError):
            self.queue.retrieve_approved("")
        with self.assertRaises(ValueError):
            self.queue.retrieve_approved("NOVA", limit=0)
        with self.assertRaises(ValueError):
            self.queue.retrieve_approved("NOVA", limit=True)

    def test_export_rejects_incomplete_provenance(self):
        with self.assertRaises(ValueError):
            self.queue.export_approved(
                self.root / "dataset.jsonl", source_title="",
                source_url="https://example.org", license_name="CC0-1.0",
                license_url="https://creativecommons.org/publicdomain/zero/1.0/",
            )

    def test_only_pending_items_can_be_reviewed_once(self):
        item = self.queue.capture(self.experience())
        self.queue.review(item.experience.experience_id, approve=False)
        with self.assertRaises(ValueError):
            self.queue.review(item.experience.experience_id, approve=True)


if __name__ == "__main__":
    unittest.main()
