"""Fetch a public page and return readable text plus the final URL."""

from __future__ import annotations

import ipaddress
from typing import Any, Callable
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from utils.config import Settings
from utils.error_handler import ErrorType, ToolError, classify_request_exception

HttpGet = Callable[..., requests.Response]
_USER_AGENT = "AutonomousResearchAgent/1.0 (educational take-home; contact: local)"


class WebpageReader:
    """Open an http(s) URL and extract visible text."""

    def __init__(self, settings: Settings, http_get: HttpGet | None = None) -> None:
        self.settings = settings
        self._get = http_get or requests.get

    def read(self, url: str) -> dict[str, Any]:
        cleaned = self._validate_url(url)
        try:
            response = self._get(
                cleaned,
                timeout=self.settings.page_timeout_seconds,
                headers={"User-Agent": _USER_AGENT},
                allow_redirects=True,
            )
        except requests.RequestException as exc:
            raise classify_request_exception(exc, "read_webpage") from exc

        final_url = str(getattr(response, "url", cleaned) or cleaned)
        if urlparse(final_url).scheme not in {"http", "https"}:
            raise ToolError(
                ErrorType.INVALID_INPUT,
                "The page redirected to a non-web address.",
                "read_webpage",
            )
        status_code = int(getattr(response, "status_code", 0) or 0)
        if status_code >= 400:
            raise ToolError(
                ErrorType.HTTP_ERROR,
                f"The page returned HTTP {status_code}.",
                "read_webpage",
                recoverable=status_code >= 500,
            )

        content_type = str(response.headers.get("Content-Type", ""))
        title, text = self._extract(response.text or "", content_type)
        if not text:
            raise ToolError(
                ErrorType.EMPTY_RESULTS,
                "The page did not contain readable text.",
                "read_webpage",
                recoverable=True,
            )
        limit = self.settings.max_page_chars
        return {
            "url": final_url,
            "title": title,
            "text": text[:limit],
            "truncated": len(text) > limit,
            "status_code": status_code,
        }

    @staticmethod
    def _validate_url(url: str) -> str:
        if not isinstance(url, str) or not url.strip():
            raise ToolError(
                ErrorType.INVALID_INPUT,
                "A webpage URL is required.",
                "read_webpage",
            )
        cleaned = url.strip()
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ToolError(
                ErrorType.INVALID_INPUT,
                "Only absolute http and https URLs can be read.",
                "read_webpage",
            )
        if _is_private_host(parsed.hostname or ""):
            raise ToolError(
                ErrorType.INVALID_INPUT,
                "Local and private network addresses cannot be read.",
                "read_webpage",
                recoverable=False,
            )
        return cleaned

    @staticmethod
    def _extract(raw: str, content_type: str) -> tuple[str, str]:
        if "html" not in content_type.lower() and content_type:
            compact = " ".join(raw.split())
            return "", compact
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        text = " ".join(soup.get_text(" ").split())
        return title, text


def _is_private_host(hostname: str) -> bool:
    """Block localhost and private/loopback/link-local IP literals (basic SSRF guard).

    This checks the hostname text only. It does not resolve DNS, so a public name
    that points at a private address is not caught (listed under limitations).
    """
    host = hostname.strip().lower().rstrip(".")
    if not host:
        return True
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_reserved
        or address.is_multicast
        or address.is_unspecified
    )
