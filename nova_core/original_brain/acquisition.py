"""Bounded, allowlisted HTTPS acquisition for NOVA's reviewed material inbox.

Only explicitly supplied URLs on an explicitly configured host allowlist are
retrieved. Redirects are rejected. Fetched text is always pending review.
"""
from __future__ import annotations

from html.parser import HTMLParser
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .curation import Material, MaterialCuration

DEFAULT_TIMEOUT_SECONDS = 12
DEFAULT_MAX_BYTES = 1_000_000
_ALLOWED_CONTENT_TYPES = {"text/html", "text/plain"}


class _TextExtractor(HTMLParser):
    """Extract readable text while ignoring executable and non-content elements."""

    _BLOCKED = {"script", "style", "noscript", "svg", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._blocked_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._BLOCKED:
            self._blocked_depth += 1
        elif tag.lower() in {"p", "div", "br", "li", "h1", "h2", "h3", "section"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._BLOCKED and self._blocked_depth:
            self._blocked_depth -= 1
        elif tag.lower() in {"p", "div", "li", "h1", "h2", "h3", "section"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._blocked_depth and data.strip():
            self.parts.append(data.strip())

    def text(self) -> str:
        return " ".join(" ".join(self.parts).split())


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _fetch_https(url: str, *, timeout: int, max_bytes: int) -> tuple[str, str, bytes]:
    opener = build_opener(_NoRedirect())
    request = Request(
        url,
        headers={
            "User-Agent": "NOVA-Learning-Material-Research/1.0",
            "Accept": "text/html,text/plain;q=0.9",
        },
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            final_url = response.geturl()
            content_type = response.headers.get_content_type().lower()
            payload = response.read(max_bytes + 1)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise ValueError(f"source retrieval failed: {exc}") from exc
    if len(payload) > max_bytes:
        raise ValueError("source exceeds the configured download-size limit")
    return final_url, content_type, payload


class MaterialAcquirer:
    """Fetch a caller-selected page and place extracted text into human review."""

    def __init__(
        self,
        curation: MaterialCuration,
        *,
        allowed_hosts: set[str] | frozenset[str],
        fetcher: Callable[..., tuple[str, str, bytes]] | None = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        if not isinstance(curation, MaterialCuration):
            raise TypeError("curation must be a MaterialCuration instance")
        hosts = {host.strip().lower().rstrip(".") for host in allowed_hosts if host.strip()}
        if not hosts:
            raise ValueError("configure at least one exact allowed source host")
        if timeout_seconds < 1 or max_bytes < 1024:
            raise ValueError("timeout and byte limit are too small")
        self.curation = curation
        self.allowed_hosts = frozenset(hosts)
        self.fetcher = fetcher or _fetch_https
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes

    def acquire(
        self,
        url: str,
        *,
        source_title: str,
        license_name: str,
        license_url: str,
        language: str,
        stage: str,
    ) -> Material:
        """Retrieve one explicit URL; metadata is supplied by the reviewer, not guessed."""
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower().rstrip(".")
        if parsed.scheme != "https" or not host or parsed.username or parsed.password:
            raise ValueError("source URL must be a plain HTTPS URL without embedded credentials")
        if host not in self.allowed_hosts:
            raise ValueError("source host is not on the configured allowlist")

        final_url, content_type, payload = self.fetcher(
            url, timeout=self.timeout_seconds, max_bytes=self.max_bytes
        )
        final = urlparse(final_url)
        final_host = (final.hostname or "").lower().rstrip(".")
        if final.scheme != "https" or final_host != host:
            raise ValueError("retrieval returned a different or insecure URL")
        if content_type not in _ALLOWED_CONTENT_TYPES:
            raise ValueError("only HTML and plain-text sources are supported")
        if len(payload) > self.max_bytes:
            raise ValueError("source exceeds the configured download-size limit")

        charset = "utf-8"
        if content_type == "text/html":
            extractor = _TextExtractor()
            extractor.feed(payload.decode(charset, errors="replace"))
            text = extractor.text()
        else:
            text = payload.decode(charset, errors="replace").strip()
        if len(text) < 20:
            raise ValueError("source did not contain enough readable text")

        return self.curation.add(
            text,
            source_title=source_title,
            source_url=final_url,
            license_name=license_name,
            license_url=license_url,
            language=language,
            stage=stage,
        )


__all__ = [
    "DEFAULT_MAX_BYTES",
    "DEFAULT_TIMEOUT_SECONDS",
    "MaterialAcquirer",
]
