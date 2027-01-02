import tempfile
import unittest
from pathlib import Path

from nova_core.original_brain.knowledge_library import KnowledgeLibrary


class KnowledgeLibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.library = KnowledgeLibrary(Path(self.temp.name) / "library.sqlite3", chunk_chars=240, overlap=30)

    def tearDown(self):
        self.temp.cleanup()

    def add(self, text=None):
        return self.library.add_document(
            "Python basics",
            text or ("Python functions use def to define reusable blocks. " * 8),
            source_url="https://docs.example.org/python",
            license_name="CC-BY-4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            language="en",
            category="programming",
        )

    def test_pending_documents_are_not_searchable(self):
        doc = self.add()
        self.assertEqual(doc.status, "pending")
        self.assertEqual(self.library.search("Python functions"), [])
        self.assertEqual(self.library.stats()["pending"], 1)

    def test_approved_document_is_searchable_with_provenance(self):
        doc = self.add()
        self.library.review(doc.document_id, approve=True)
        matches = self.library.search("Python functions")
        self.assertTrue(matches)
        self.assertEqual(matches[0].document_id, doc.document_id)
        self.assertEqual(matches[0].source_url, "https://docs.example.org/python")
        self.assertEqual(matches[0].license_name, "CC-BY-4.0")

    def test_rejected_document_never_appears(self):
        doc = self.add()
        self.library.review(doc.document_id, approve=False)
        self.assertEqual(self.library.search("Python functions"), [])

    def test_duplicate_content_is_rejected(self):
        self.add()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.add()

    def test_bad_provenance_and_language_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            self.library.add_document(
                "Bad source", "This is enough text " * 10,
                source_url="http://example.org", license_name="CC-BY-4.0",
                license_url="https://creativecommons.org/licenses/by/4.0/",
                language="en", category="general",
            )
        with self.assertRaisesRegex(ValueError, "language"):
            self.library.add_document(
                "Bad language", "This is enough text " * 10,
                source_url="https://example.org", license_name="CC-BY-4.0",
                license_url="https://creativecommons.org/licenses/by/4.0/",
                language="fr", category="general",
            )

    def test_only_pending_documents_can_be_reviewed(self):
        doc = self.add()
        self.library.review(doc.document_id, approve=True)
        with self.assertRaisesRegex(ValueError, "only pending"):
            self.library.review(doc.document_id, approve=False)

    def test_search_limit_is_bounded(self):
        with self.assertRaises(ValueError):
            self.library.search("Python", limit=101)


if __name__ == "__main__":
    unittest.main()
