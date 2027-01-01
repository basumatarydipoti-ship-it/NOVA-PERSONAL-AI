"""Read-only discovery of individual OER records through the OERSI index.

Search returns metadata only. It never downloads resource content, approves a
licence, adds material to the curation inbox, or triggers model training.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

OERSI_SEARCH_ENDPOINT = "https://oersi.org/resources/api/search/oer_data/_search"
DEFAULT_TIMEOUT_SECONDS = 12
DEFAULT_MAX_RESPONSE_BYTES = 1_000_000
_ALLOWED_HOST = "oersi.org"


@dataclass(frozen=True)
class DiscoveredResource:
    title: str
    resource_url: str | None
    description: str
    language: str | None
    license_name: str | None
    license_url: str | None
    provider: str | None
    record_id: str | None
    metadata: dict


def _fetch_json(url: str, *, timeout: int, max_bytes: int) -> bytes:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != _ALLOWED_HOST:
        raise ValueError("discovery requests must use the official OERSI HTTPS endpoint")
    request = Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "NOVA-OER-Discovery/1.0"},
    )
    opener = build_opener(_NoRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            if response.geturl() != url:
                raise ValueError("OERSI discovery redirects are not followed")
            content_type = response.headers.get_content_type().lower()
            if content_type != "application/json":
                raise ValueError("OERSI discovery returned a non-JSON response")
            payload = response.read(max_bytes + 1)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise ValueError(f"OERSI discovery failed: {exc}") from exc
    if len(payload) > max_bytes:
        raise ValueError("OERSI response exceeds the configured size limit")
    return payload


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _plain(value) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        for item in value:
            found = _plain(item)
            if found:
                return found
    if isinstance(value, dict):
        for key in ("value", "text", "en", "und", "label", "name", "@id", "url", "contentUrl", "content_url"):
            if key in value:
                found = _plain(value[key])
                if found:
                    return found
    return None


def _field(record: dict, *names: str) -> str | None:
    for name in names:
        if name in record:
            found = _plain(record[name])
            if found:
                return found
    return None


def _resource_url(record: dict) -> str | None:
    value = _field(
        record, "mainEntityOfPage", "url", "resource_url", "landing_page", "landingPage",
        "source_url", "id", "identifier", "@id", "homepage",
    )
    if not value:
        return None
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        return None
    return value


def _https_value(value) -> str | None:
    if isinstance(value, str):
        candidate = value.strip()
        parsed = urlparse(candidate)
        return candidate if parsed.scheme == "https" and parsed.hostname else None
    if isinstance(value, list):
        for item in value:
            found = _https_value(item)
            if found:
                return found
    if isinstance(value, dict):
        for key in ("@id", "url", "href", "license_url", "licenseUrl"):
            if key in value:
                found = _https_value(value[key])
                if found:
                    return found
        for item in value.values():
            found = _https_value(item)
            if found:
                return found
    return None


def _license_metadata(record: dict) -> tuple[str | None, str | None]:
    raw = record.get("license", record.get("licence", record.get("rights")))
    label = _field(record, "license_name", "licenseName", "licence_name")
    raw_text = _plain(raw)
    if label is None and raw_text and not raw_text.startswith(("https://", "http://")):
        label = raw_text
    url = _field(record, "license_url", "licence_url", "licenseUrl", "rights_url")
    if url is None:
        url = _https_value(raw)
    return label, url


def _language_matches(record_language: str | None, requested: str | None) -> bool:
    if requested is None:
        return True
    if not record_language:
        return False
    value = record_language.casefold()
    if requested == "hi":
        return value in {"hi", "hin", "hindi"} or value.startswith("hi-")
    return value in {"en", "eng", "english"} or value.startswith("en-")


class OERSIDiscovery:
    """Search OERSI's metadata index and return unapproved resource candidates."""

    def __init__(
        self,
        *,
        fetcher: Callable[..., bytes] | None = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        if timeout_seconds < 1 or max_response_bytes < 1024:
            raise ValueError("timeout and response-size limit must be positive")
        self.fetcher = fetcher or _fetch_json
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes

    def search(
        self, query: str, *, language: str | None = None, limit: int = 10
    ) -> list[DiscoveredResource]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search query is required")
        if language not in {None, "hi", "en"}:
            raise ValueError("language must be hi, en or omitted")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 25:
            raise ValueError("limit must be between 1 and 25")

        params = urlencode({"q": query.strip(), "size": limit})
        url = OERSI_SEARCH_ENDPOINT + "?" + params
        payload = self.fetcher(
            url, timeout=self.timeout_seconds, max_bytes=self.max_response_bytes
        )
        try:
            data = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("OERSI returned invalid JSON") from exc

        hits = data.get("hits", {}).get("hits", []) if isinstance(data, dict) else []
        results: list[DiscoveredResource] = []
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            record = hit.get("_source")
            if not isinstance(record, dict):
                continue
            language_value = _field(record, "inlanguage", "inLanguage", "language", "languages")
            if not _language_matches(language_value, language):
                continue
            license_name, license_url = _license_metadata(record)
            results.append(
                DiscoveredResource(
                    title=_field(record, "name", "title", "resource_title") or "Untitled resource",
                    resource_url=_resource_url(record),
                    description=_field(record, "description", "abstract", "summary") or "",
                    language=language_value,
                    license_name=license_name,
                    license_url=license_url,
                    provider=_field(record, "sourceOrganization", "publisher", "provider", "creator", "source"),
                    record_id=_field(hit, "_id", "id"),
                    metadata=record,
                )
            )
        return results


__all__ = ["DiscoveredResource", "OERSIDiscovery", "OERSI_SEARCH_ENDPOINT"]
