"""Collect revision-pinned Wikimedia candidates into NOVA's pending curation inbox.

Per-page licence metadata is read from Wikimedia's Attribution API. If the API
cannot confirm a licence already accepted by NOVA's corpus policy, that page is
skipped. Nothing is approved or trained automatically.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .corpus import ALLOWED_LICENSES
from .curation import MaterialCuration

API = {"en": "https://en.wikipedia.org/w/api.php", "hi": "https://hi.wikipedia.org/w/api.php"}
PAGE_METADATA_API = {
    "en": "https://en.wikipedia.org/w/rest.php/v1/page/",
    "hi": "https://hi.wikipedia.org/w/rest.php/v1/page/",
}
USER_AGENT = "NOVA-PrivateResearchCorpus/1.1 (https://github.com/basumatarydipoti-ship-it/NOVA-PERSONAL-AI)"
LICENSE_ALIASES = {
    "CC BY-SA 4.0": "CC-BY-SA-4.0",
    "CC-BY-SA-4.0": "CC-BY-SA-4.0",
    "Creative Commons Attribution-ShareAlike 4.0": "CC-BY-SA-4.0",
    "Creative Commons Attribution-ShareAlike 4.0 International": "CC-BY-SA-4.0",
    "Creative Commons Attribution-Share Alike 4.0": "CC-BY-SA-4.0",
    "Creative Commons Attribution-Share Alike 4.0 International": "CC-BY-SA-4.0",
    "CC BY 4.0": "CC-BY-4.0",
    "CC-BY-4.0": "CC-BY-4.0",
    "Creative Commons Attribution 4.0": "CC-BY-4.0",
    "Creative Commons Attribution 4.0 International": "CC-BY-4.0",
    "CC0 1.0": "CC0-1.0",
    "CC0-1.0": "CC0-1.0",
}


def _request_json(url: str, *, timeout: int = 20) -> dict:
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Wikimedia returned non-object JSON: {type(payload).__name__}")
    if "error" in payload:
        error = payload.get("error")
        if isinstance(error, dict):
            code = str(error.get("code", "unknown"))[:100]
            info = str(error.get("info", "no details"))[:500]
            raise RuntimeError(f"Wikimedia API error {code}: {info}")
        raise RuntimeError(f"Wikimedia API error: {str(error)[:500]}")
    return payload


def _api(language: str, params: dict, *, timeout: int = 20) -> dict:
    if language not in API:
        raise ValueError("language must be en or hi")
    url = API[language] + "?" + urlencode({"format": "json", "formatversion": 2, **params})
    # Wikimedia search can temporarily return cirrussearch-too-busy-error.
    # Retry only this transient condition; preserve all other API failures.
    for attempt in range(4):
        try:
            return _request_json(url, timeout=timeout)
        except RuntimeError as exc:
            if "cirrussearch-too-busy-error" not in str(exc) or attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("Wikimedia API retry loop exhausted")


def _attribution(language: str, title: str, *, timeout: int = 20) -> dict:
    """Read explicit licence metadata from MediaWiki REST v1.

    The beta attribution endpoint returned no accepted licence in the first
    collection run. The page metadata endpoint exposes a documented license
    object with title and URL; unknown or non-HTTPS values still fail closed.
    """
    if language not in PAGE_METADATA_API:
        raise ValueError("language must be en or hi")
    url = PAGE_METADATA_API[language] + quote(title.replace(" ", "_"), safe="") + "/bare"
    return _request_json(url, timeout=timeout)


def _license_details(payload: dict) -> tuple[str, str] | None:
    """Extract a known licence label and its URL; fail closed on unknown shapes."""
    candidates = []
    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key.lower() == "license":
                    candidates.append(child)
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(payload)
    for candidate in candidates:
        items = candidate if isinstance(candidate, list) else [candidate]
        for item in items:
            if isinstance(item, dict):
                # Attribution API versions may expose the human-readable licence
                # as name, title, or identifier. Accept only an explicit HTTPS deed URL.
                name = (item.get("name") or item.get("title") or item.get("license_name")
                        or item.get("identifier") or item.get("id"))
                url = item.get("url") or item.get("href") or item.get("license_url")
            elif isinstance(item, str):
                name, url = item, None
            else:
                continue
            normalized = LICENSE_ALIASES.get(str(name).strip()) if name else None
            if normalized in ALLOWED_LICENSES and isinstance(url, str) and url.startswith("https://"):
                return normalized, url
    return None


def collect_candidates(
    database: str | Path,
    *,
    language: str,
    queries: list[str],
    per_query: int = 10,
    pause_seconds: float = 0.5,
    stage: str = "knowledge",
) -> dict:
    """Fetch article extracts into pending review, requiring per-page licence evidence."""
    if language not in API:
        raise ValueError("language must be en or hi")
    if not queries or any(not isinstance(q, str) or not q.strip() for q in queries):
        raise ValueError("at least one non-empty search query is required")
    if not 1 <= per_query <= 50 or pause_seconds < 0:
        raise ValueError("invalid collection limits")
    if stage not in {"language", "knowledge"}:
        raise ValueError("Wikimedia collection stage must be language or knowledge")
    inbox = MaterialCuration(database)
    added = duplicates = short = unlicensed = failed_attribution = 0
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
            "prop": "extracts|info|revisions", "explaintext": 1,
            "exsectionformat": "plain", "inprop": "url",
            "rvprop": "ids",
        })
        for page in details.get("query", {}).get("pages", []):
            pageid = page.get("pageid")
            extract = page.get("extract", "")
            title = page.get("title", "")
            source_url = page.get("fullurl", "")
            revisions = page.get("revisions", [])
            revision_id = revisions[0].get("revid") if revisions and isinstance(revisions[0], dict) else None
            if pageid in pages_seen or not isinstance(extract, str) or len(extract.strip()) < 500 or not revision_id:
                short += 1
                continue
            pages_seen.add(pageid)
            try:
                attribution = _attribution(language, title)
            except Exception:
                failed_attribution += 1
                continue
            licence = _license_details(attribution)
            if not licence:
                unlicensed += 1
                continue
            license_name, license_url = licence
            pinned_url = source_url + ("&" if "?" in source_url else "?") + "oldid=" + str(revision_id)
            try:
                inbox.add(
                    extract.strip(), source_title=f"{title} (revision {revision_id})",
                    source_url=pinned_url, license_name=license_name,
                    license_url=license_url, language=language, stage=stage,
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
        "licence_not_accepted_skipped": unlicensed,
        "attribution_api_failures": failed_attribution,
        "approval_required": True, "training_started": False,
        "review_note": "Review article content, imported-text notices and attribution before approval. Each source URL is pinned to the fetched revision.",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Collect pending Wikimedia text for NOVA review")
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--language", choices=("en", "hi"), required=True)
    parser.add_argument("--query", action="append", required=True)
    parser.add_argument("--per-query", type=int, default=10)
    parser.add_argument("--stage", choices=("language", "knowledge"), default="knowledge")
    args = parser.parse_args(argv)
    print(json.dumps(collect_candidates(
        args.database, language=args.language, queries=args.query,
        per_query=args.per_query, stage=args.stage,
    ), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
