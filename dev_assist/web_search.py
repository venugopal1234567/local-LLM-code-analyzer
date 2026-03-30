"""Web search via DuckDuckGo + full page content extraction."""

from __future__ import annotations

import logging
import concurrent.futures
from typing import List, Optional

logger = logging.getLogger(__name__)

_WEB_TRIGGER_WORDS = {
    "latest", "recent", "today", "now", "news",
    "trending", "what is", "who is",
    "when did", "how to install", "download", "price", "cost", "weather", "war",
    "conflict", "election", "market", "stock", "crypto",
}

# Codebase signals — skip web search even if a trigger word matched
_CODE_SIGNALS = {
    "migrate", "migration", "codebase", "project", "feature", "function", "class",
    "service", "model", "controller", "route", "handler", "dto", "schema",
    "file", "module", "import", "refactor", "implement", "add to", "move to",
    "how does", "explain", "show me", "generate", "both codebases", "in the",
}

_MAX_PAGE_CHARS = 8000   # cap per page to avoid overwhelming the LLM
_FETCH_TIMEOUT = 8       # seconds per page fetch


def needs_web_search(query: str) -> bool:
    """Heuristic: return True if the query likely needs fresh web data."""
    q = query.lower()
    if any(sig in q for sig in _CODE_SIGNALS):
        return False
    return any(kw in q for kw in _WEB_TRIGGER_WORDS)


def _fetch_page_text(url: str) -> Optional[str]:
    """Fetch a URL and extract clean readable text using trafilatura."""
    try:
        import httpx
        import trafilatura

        resp = httpx.get(
            url,
            timeout=_FETCH_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; dev-assist/1.0)"},
        )
        resp.raise_for_status()
        text = trafilatura.extract(
            resp.text,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )
        if text:
            return text[:_MAX_PAGE_CHARS]
    except Exception as exc:
        logger.debug("Failed to fetch %s: %s", url, exc)
    return None


def search(query: str, max_results: int = 6, fetch_content: bool = True) -> List[dict]:
    """
    Search DuckDuckGo and return enriched results:
      [{"title": ..., "href": ..., "body": ..., "full_text": ...}, ...]

    If fetch_content=True, fetches full page text for the top results in parallel.
    """
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            logger.warning("ddgs not installed. Run: pip install ddgs")
            return []

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as exc:
        logger.warning("Web search failed: %s", exc)
        return []

    if not results or not fetch_content:
        return results

    # Fetch full page content in parallel (top 4 results)
    urls = [r.get("href", "") for r in results[:4] if r.get("href")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(_fetch_page_text, url): url for url in urls}
        page_texts: dict[str, str] = {}
        for future in concurrent.futures.as_completed(futures):
            url = futures[future]
            text = future.result()
            if text:
                page_texts[url] = text

    for r in results:
        r["full_text"] = page_texts.get(r.get("href", ""), "")

    return results


def build_web_context(results: List[dict]) -> str:
    """
    Format search results into a rich context block for the LLM.
    Uses full page text when available, falls back to the snippet.
    """
    if not results:
        return ""
    blocks = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "")
        href = r.get("href", "")
        full_text = r.get("full_text", "").strip()
        snippet = r.get("body", "").strip()
        content = full_text if full_text else snippet
        blocks.append(f"[{i}] {title}\nURL: {href}\n\n{content}")
    return "\n\n---\n\n".join(blocks)
