"""Tests for bounded, allowlisted material acquisition."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from .acquisition import MaterialAcquirer
from .curation import MaterialCuration


class MaterialAcquirerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.queue = MaterialCuration(Path(self.temp.name) / "curation.sqlite3")
        self.calls = []

        def fake_fetch(url, *, timeout, max_bytes):
            self.calls.append((url, timeout, max_bytes))
            return url, "text/html", (
                b"<html><head><title>Test</title><script>secret()</script></head>"
                b"<body><h1>Hindi learning</h1><p>Namaste and hello learning text.</p>"
                b"<style>.hidden{display:none}</style></body></html>"
            )

        self.fetcher = fake_fetch
        self.acquirer = MaterialAcquirer(
            self.queue,
            allowed_hosts={"example.org"},
            fetcher=self.fetcher,
            timeout_seconds=5,
            max_bytes=4096,
        )

    def tearDown(self):
        self.temp.cleanup()

    def acquire(self, **changes):
        values = dict(
            url="https://example.org/open-course",
            source_title="Reviewed open course",
            license_name="CC0-1.0",
            license_url="https://creativecommons.org/publicdomain/zero/1.0/",
            language="en",
            stage="language",
        )
        values.update(changes)
        return self.acquirer.acquire(**values)

    def test_fetches_allowlisted_page_and_keeps_it_pending(self):
        item = self.acquire()
        self.assertEqual(item.status, "pending")
        self.assertIn("Hindi learning", item.text)
        self.assertIn("Namaste and hello", item.text)
        self.assertNotIn("secret()", item.text)
        self.assertNotIn(".hidden", item.text)
        self.assertEqual(len(self.queue.list("pending")), 1)
        self.assertEqual(self.calls[0][1:], (5, 4096))

    def test_rejects_non_https_and_unlisted_hosts_before_fetch(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            self.acquire(url="http://example.org/course")
        with self.assertRaisesRegex(ValueError, "allowlist"):
            self.acquire(url="https://other.example/course")
        self.assertEqual(self.calls, [])

    def test_rejects_redirect_to_another_host(self):
        def redirected(url, *, timeout, max_bytes):
            return "https://evil.example/material", "text/plain", b"some readable text " * 5

        acquirer = MaterialAcquirer(
            self.queue, allowed_hosts={"example.org"}, fetcher=redirected
        )
        with self.assertRaisesRegex(ValueError, "different or insecure"):
            acquirer.acquire(
                "https://example.org/page",
                source_title="Test",
                license_name="CC0-1.0",
                license_url="https://creativecommons.org/publicdomain/zero/1.0/",
                language="en",
                stage="language",
            )

    def test_rejects_unsupported_content_type(self):
        def pdf_fetch(url, *, timeout, max_bytes):
            return url, "application/pdf", b"%PDF"

        acquirer = MaterialAcquirer(
            self.queue, allowed_hosts={"example.org"}, fetcher=pdf_fetch
        )
        with self.assertRaisesRegex(ValueError, "HTML and plain-text"):
            acquirer.acquire(
                "https://example.org/file.pdf",
                source_title="Test",
                license_name="CC0-1.0",
                license_url="https://creativecommons.org/publicdomain/zero/1.0/",
                language="en",
                stage="language",
            )

    def test_rejects_oversized_payload(self):
        def large_fetch(url, *, timeout, max_bytes):
            return url, "text/plain", b"x" * (max_bytes + 1)

        acquirer = MaterialAcquirer(
            self.queue, allowed_hosts={"example.org"},
            fetcher=large_fetch, max_bytes=1024,
        )
        with self.assertRaisesRegex(ValueError, "size limit"):
            acquirer.acquire(
                "https://example.org/large",
                source_title="Test",
                license_name="CC0-1.0",
                license_url="https://creativecommons.org/publicdomain/zero/1.0/",
                language="en",
                stage="language",
            )


if __name__ == "__main__":
    unittest.main()
