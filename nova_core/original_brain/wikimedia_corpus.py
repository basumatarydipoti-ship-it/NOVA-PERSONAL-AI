"""Collect Wikimedia article text into NOVA's pending curation inbox.

All fetched material remains pending. This module never approves or trains on
Wikimedia text automatically; a reviewer must inspect page-specific notices,
imported-content attribution and licence suitability before approval.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .curation import MaterialCuration

LICENSE = "CC-BY-SA-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
API = {"en": "https://en.wikipedia.org/w/api.php", "hi": "https://hi.wikipedia.org/w/api.php"}
USER_AGENT = "NOVA-PrivateResearchCorpus/1.0 (contact: repository maintainer)"


def _api(language: str, params: dict, *, timeout: int = 20) -> dict:
    if language not in API:
        raise ValueError("language must be en or hi")
    url = API[language] + "?" + urlencode({"format": "json", "formatversion": 2, **params})
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict) or "error" in payload:
        raise RuntimeError("Wikimedia API returned an invalid response")
    return payload


def collect_candidates(
    database: str | Path,
    *,
    language: str,
    queries: list[str],
    per_query: int = 10,
    pause_seconds: float = 0.2,
) -> dict:
    """Fetch article extracts into the pending inbox; no auto-approval."""
    if language not in API:
        raise ValueError("language must be en or hi")
    if not queries or any(not isinstance(q, str) or not q.strip() for q in queries):
        raise ValueError("at least one non-empty search query is required")
    if not 1 <= per_query <= 50 or pause_seconds < 0:
        raise ValueError("invalid collection limits")
    inbox = MaterialCuration(database)
    added = duplicates = short = 0
    pages_seen = set()
    for query in queries:
        search = _api(language, {
            "action": "query", "list": "search", "srsearch": query,
            "srlimit": per_query, "srnamespace": 0,
        })
        results = search.get("query", {}).get("search", [])
        pageids = [str(row.get("pageid")) for row in results if row.get("pageid") is not None]
        if not pageids:
            continue
        details = _api(language, {
            "action": "query", "pageids": "|".join(pageids),
            "prop": "extracts|info", "explaintext": 1, "exsectionformat": "plain",
            "inprop": "url",
        })
        for page in details.get("query", {}).get("pages", []):
            pageid = page.get("pageid")
            extract = page.get("extract", "")
            title = page.get("title", "")
            source_url = page.get("fullurl", "")
            if pageid in pages_seen or not isinstance(extract, str) or len(extract.strip()) < 500:
                short += 1
                continue
            pages_seen.add(pageid)
            try:
                inbox.add(
                    extract.strip(), source_title=title, source_url=source_url,
                    license_name=LICENSE, license_url=LICENSE_URL,
                    language=language, stage="language",
                )
                added += 1
            except ValueError as exc:
                if "duplicate" in str(exc):
                    duplicates += 1
                else:
                    raise
        if pause_seconds:
            time.sleep(pause_seconds)
    return {
        "language": language, "queries": len(queries), "pages_added_pending": added,
        "duplicates_skipped": duplicates, "short_or_repeated_skipped": short,
        "approval_required": True, "training_started": False,
        "review_note": "Inspect each article for imported text, page-specific licence notices and attribution before approval.",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Collect pending Wikimedia text for NOVA review")
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--language", choices=("en", "hi"), required=True)
    parser.add_argument("--query", action="append", required=True)
    parser.add_argument("--per-query", type=int, default=10)
    args = parser.parse_args(argv)
    print(json.dumps(collect_candidates(
        args.database, language=args.language, queries=args.query,
        per_query=args.per_query,
    ), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
