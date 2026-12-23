"""Tavily live corporate & regulatory legal news adapter (env-configured, zero hardcoded keys)."""

import os
from typing import Any, Dict, List
from urllib.parse import urlparse
import requests
from langsmith import traceable
from .config import load_dotenv


def _safe_http_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    return url if parsed.scheme in ("http", "https") and parsed.netloc else ""


class TavilyNewsAdapter:
    def __init__(self, api_key: str | None = None):
        load_dotenv()
        self.api_key = os.environ.get("TAVILY_API_KEY") if api_key is None else api_key

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @traceable(run_type="tool", name="tavily_legal_news_search")
    def search_legal_news(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        if not self.api_key:
            return {
                "live": False,
                "status": "TAVILY_API_KEY_NOT_SET",
                "message": "Set TAVILY_API_KEY in .env to enable live SEBI/RBI/MCA/Supreme Court news search.",
                "query": query,
                "results": [],
            }

        try:
            resp = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.api_key,
                    "query": f"{query} India corporate law Supreme Court SEBI RBI",
                    "topic": "news",
                    "search_depth": "basic",
                    "max_results": max_results,
                },
                timeout=20,
            )
        except requests.RequestException as exc:
            return {
                "live": False,
                "status": "NETWORK_ERROR",
                "message": f"Tavily request failed: {type(exc).__name__}",
                "query": query,
                "results": [],
            }

        if not resp.ok:
            return {
                "live": False,
                "status": f"HTTP_{resp.status_code}",
                "message": "Tavily API returned an error response.",
                "query": query,
                "results": [],
            }
        try:
            data = resp.json()
        except ValueError:
            return {"live": False, "status": "INVALID_JSON", "message": "Malformed Tavily JSON.", "query": query, "results": []}

        items: List[Dict[str, str]] = []
        for r in data.get("results", []):
            url = _safe_http_url(str(r.get("url", "")))
            if not url or "tavily.com/knowledge/" in url.lower():
                continue
            items.append(
                {
                    "title": str(r.get("title", "")).strip(),
                    "url": url,
                    "published_date": str(r.get("published_date", "")),
                    "snippet": str(r.get("content", ""))[:280],
                }
            )
        return {"live": True, "status": "OK", "query": query, "results": items}
