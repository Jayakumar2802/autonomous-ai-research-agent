"""Live web search through the Tavily REST API."""

from __future__ import annotations

from typing import Any, Callable

import requests

from utils.config import Settings
from utils.error_handler import ErrorType, ToolError, classify_request_exception
from utils.fault_injection import FaultInjector

SEARCH_URL = "https://api.tavily.com/search"
HttpPost = Callable[..., requests.Response]


class WebSearchTool:
    """Search the public web and return titles, URLs, and snippets."""

    def __init__(
        self,
        settings: Settings,
        fault_injector: FaultInjector,
        http_post: HttpPost | None = None,
    ) -> None:
        self.settings = settings
        self.fault_injector = fault_injector
        self._post = http_post or requests.post

    def search(self, query: str, max_results: int | None = None) -> dict[str, Any]:
        self.fault_injector.check_search()
        cleaned = self._validate_query(query)
        limit = self._validate_limit(max_results)
        if not self.settings.tavily_api_key:
            raise ToolError(
                ErrorType.API_ERROR,
                "TAVILY_API_KEY is not configured. Add it to the .env file.",
                "web_search",
                recoverable=False,
            )
        try:
            response = self._post(
                SEARCH_URL,
                json={
                    "query": cleaned,
                    "max_results": limit,
                    "search_depth": "basic",
                    "include_answer": False,
                    "include_raw_content": False,
                },
                headers={
                    "Authorization": f"Bearer {self.settings.tavily_api_key}",
                    "Content-Type": "application/json",
                },
                timeout=self.settings.search_timeout_seconds,
            )
        except requests.RequestException as exc:
            raise classify_request_exception(exc, "web_search") from exc

        if response.status_code == 401:
            raise ToolError(
                ErrorType.API_ERROR,
                "Tavily rejected the API key.",
                "web_search",
                recoverable=False,
            )
        if response.status_code == 429:
            raise ToolError(
                ErrorType.API_ERROR,
                "Tavily rate limit was reached.",
                "web_search",
                recoverable=True,
            )
        if response.status_code >= 400:
            raise ToolError(
                ErrorType.HTTP_ERROR,
                f"Tavily returned HTTP {response.status_code}.",
                "web_search",
                recoverable=response.status_code >= 500,
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise ToolError(
                ErrorType.API_ERROR,
                "Tavily returned a response that was not valid JSON.",
                "web_search",
                recoverable=True,
            ) from exc

        results = []
        for item in body.get("results") or []:
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            snippet = str(item.get("content") or item.get("snippet") or "").strip()
            if not url:
                continue
            results.append({"title": title or url, "url": url, "snippet": snippet[:500]})

        if not results:
            raise ToolError(
                ErrorType.EMPTY_RESULTS,
                f"The web search for '{cleaned}' returned no results.",
                "web_search",
                recoverable=True,
            )
        return {"query": cleaned, "result_count": len(results), "results": results}

    @staticmethod
    def _validate_query(query: str) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ToolError(
                ErrorType.INVALID_INPUT,
                "The search query must be a non-empty string.",
                "web_search",
            )
        cleaned = " ".join(query.split())
        if len(cleaned) < 2 or len(cleaned) > 400:
            raise ToolError(
                ErrorType.INVALID_INPUT,
                "The search query must be between 2 and 400 characters.",
                "web_search",
            )
        return cleaned

    def _validate_limit(self, max_results: int | None) -> int:
        if max_results is None:
            return self.settings.max_search_results
        try:
            value = int(max_results)
        except (TypeError, ValueError) as exc:
            raise ToolError(
                ErrorType.INVALID_INPUT,
                "max_results must be an integer from 1 to 5.",
                "web_search",
            ) from exc
        if value < 1 or value > 5:
            raise ToolError(
                ErrorType.INVALID_INPUT,
                "max_results must be an integer from 1 to 5.",
                "web_search",
            )
        return value
