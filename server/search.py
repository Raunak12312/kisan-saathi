"""Internet search for questions the farm data cannot answer.

The language model gets one tool, ``web_search``. When it calls the tool,
the server (never the model itself) runs the search and hands back a short
text list of results, which the model turns into a spoken answer.

Searches go to DuckDuckGo through the ``ddgs`` package: free, no account
and no API key. Only the search phrase the model writes is sent, never the
farm data or the recorded voice. ``WEB_SEARCH=off`` disables it completely.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

log = logging.getLogger(__name__)

#: The tool definition the language model sees (Ollama / OpenAI function format).
WEB_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the internet for information that is NOT in the farm data: weather, "
            "mandi (market) prices, government schemes, news, crop diseases, or any general "
            "question you are not sure about."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A short search phrase, preferably in English",
                }
            },
            "required": ["query"],
        },
    },
}


class SearchError(RuntimeError):
    """Raised when the search service cannot be reached or fails."""


@dataclass(frozen=True)
class SearchResult:
    """One search hit."""

    title: str
    url: str
    snippet: str

    @property
    def source(self) -> str:
        """The website's name (``"commodityonline.com"``), or ``""`` for relative links."""
        host = urlparse(self.url).netloc.lower()
        return host.removeprefix("www.")


class WebSearch(Protocol):
    """Anything that can search the web."""

    name: str

    def search(self, query: str, *, max_results: int = 4) -> list[SearchResult]:
        """Return up to *max_results* hits for *query* (an empty list if none)."""
        ...


class DuckDuckGoSearch:
    """DuckDuckGo text search via ``ddgs`` (no API key)."""

    name = "duckduckgo"

    def __init__(
        self, *, region: str = "in-en", timeout_s: float = 10.0, retry_delay_s: float = 0.7
    ) -> None:
        """*region* biases results, e.g. ``"in-en"`` for India."""
        self.region = region
        self.timeout_s = timeout_s
        self.retry_delay_s = retry_delay_s

    def search(self, query: str, *, max_results: int = 4) -> list[SearchResult]:
        """Search DuckDuckGo; "no results" is an empty list, other failures raise.

        DuckDuckGo sometimes answers "no results" for a query that works a
        moment later, so an empty answer is retried once.
        """
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException

        raw: list[dict] = []
        for attempt in range(2):
            try:
                raw = DDGS(timeout=int(self.timeout_s)).text(
                    query, region=self.region, max_results=max_results
                )
                break
            except DDGSException as exc:
                if "no results" not in str(exc).lower():
                    raise SearchError(f"Web search failed: {exc}") from exc
                if attempt == 0:
                    time.sleep(self.retry_delay_s)
            except Exception as exc:  # network errors from the HTTP client underneath
                raise SearchError(f"Web search failed: {exc}") from exc
        return [
            SearchResult(
                title=str(r.get("title", "")).strip(),
                url=str(r.get("href", "")).strip(),
                snippet=str(r.get("body", "")).strip(),
            )
            for r in raw[:max_results]
        ]


def format_results(results: list[SearchResult], *, max_chars: int = 1800) -> str:
    """Search results as compact text for the model (kept short for a 4096-token context)."""
    if not results:
        return (
            "No results found for this search. You may search once more with a different, "
            "shorter phrase; otherwise tell the farmer you could not find it."
        )
    lines = []
    for i, r in enumerate(results, 1):
        source = f" (source: {r.source})" if r.source else ""
        lines.append(f"{i}. {r.title}{source}: {r.snippet}")
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"
