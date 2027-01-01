"""Tests for the operator-facing OERSI discovery CLI."""
from __future__ import annotations

import contextlib
import io
import json
import unittest
from unittest.mock import patch

from .cli import main
from .discovery import DiscoveredResource


class DiscoveryCliTests(unittest.TestCase):
    def test_discover_prints_metadata_and_does_not_need_a_dataset(self):
        resource = DiscoveredResource(
            title="Open algebra",
            resource_url="https://example.org/algebra",
            description="Open learning resource",
            language="en",
            license_name="CC BY 4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            provider="Example University",
            record_id="resource-1",
            metadata={"name": "Open algebra"},
        )
        output = io.StringIO()
        with patch("nova_core.original_brain.cli.OERSIDiscovery") as discovery:
            discovery.return_value.search.return_value = [resource]
            with contextlib.redirect_stdout(output):
                status = main([
                    "discover", "--query", "algebra", "--language", "en", "--limit", "5"
                ])

        self.assertEqual(status, 0)
        discovery.return_value.search.assert_called_once_with(
            "algebra", language="en", limit=5
        )
        payload = json.loads(output.getvalue())
        self.assertEqual(payload[0]["title"], "Open algebra")
        self.assertEqual(payload[0]["resource_url"], "https://example.org/algebra")
        self.assertEqual(payload[0]["metadata"], {"name": "Open algebra"})

    def test_discover_parser_rejects_unsupported_language(self):
        with self.assertRaises(SystemExit):
            main(["discover", "--query", "algebra", "--language", "fr"])


if __name__ == "__main__":
    unittest.main()
