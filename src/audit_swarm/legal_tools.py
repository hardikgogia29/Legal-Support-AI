"""
SSRF-Safe Legal URL Fetcher & Structured Tool Registry.
Every tool returns a standardized ToolCallResult so the UI and Tool-Call Eval
can inspect exact args, latency, status, and returned payload.
"""

import ipaddress
import re
import socket
import time
from dataclasses import dataclass
from typing import Any, Dict, List
from urllib.parse import urlparse
import requests
from langsmith import traceable

from .guardrails import _contains_injection
from .news_adapter import TavilyNewsAdapter

MAX_FETCH_BYTES = 512 * 1024  # 512 KB cap
TAG_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>|<[^>]+>", re.I | re.S)


@dataclass
class ToolCallResult:
    tool_name: str
    args: Dict[str, Any]
    ok: bool
    status: str
    latency_ms: float
    payload: Any
    error: str = ""

    def to_trace_dict(self) -> Dict[str, Any]:
        preview = str(self.payload)[:180] if self.ok else self.error
        return {
            "tool": self.tool_name,
            "ok": self.ok,
            "status": self.status,
            "latency_ms": self.latency_ms,
            "args": self.args,
            "preview": preview,
        }


def _is_public_http_url(url: str) -> tuple[bool, str]:
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False, "INVALID_SCHEME_OR_HOST"
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        return False, "BLOCKED_LOCALHOST"
    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False, "BLOCKED_PRIVATE_IP"
    except socket.gaierror:
        return False, "DNS_RESOLUTION_FAILED"
    return True, "OK"


@traceable(run_type="tool", name="fetch_legal_url")
def fetch_legal_url(url: str, timeout: int = 12) -> ToolCallResult:
    """Safely fetch a public HTTP/HTTPS legal/regulatory webpage with SSRF & injection guards."""
    t0 = time.perf_counter()
    safe, reason = _is_public_http_url(url)
    if not safe:
        return ToolCallResult(
            tool_name="fetch_legal_url",
            args={"url": url},
            ok=False,
            status=reason,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            payload=None,
            error=f"URL rejected by SSRF policy: {reason}",
        )
    try:
        with requests.get(
            url,
            timeout=timeout,
            stream=True,
            headers={"User-Agent": "LegalEvidenceAuditSwarm/0.2"},
        ) as resp:
            if not resp.ok:
                return ToolCallResult(
                    tool_name="fetch_legal_url",
                    args={"url": url},
                    ok=False,
                    status=f"HTTP_{resp.status_code}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    payload=None,
                    error=f"Remote server returned HTTP {resp.status_code}",
                )
            chunks: List[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=16 * 1024):
                if chunk:
                    chunks.append(chunk)
                    total += len(chunk)
                    if total >= MAX_FETCH_BYTES:
                        break
            raw = b"".join(chunks).decode("utf-8", errors="replace")
    except requests.RequestException as exc:
        return ToolCallResult(
            tool_name="fetch_legal_url",
            args={"url": url},
            ok=False,
            status="NETWORK_ERROR",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            payload=None,
            error=type(exc).__name__,
        )

    clean = re.sub(r"\s+", " ", TAG_RE.sub(" ", raw)).strip()[:4000]
    if _contains_injection(clean):
        return ToolCallResult(
            tool_name="fetch_legal_url",
            args={"url": url},
            ok=False,
            status="PROMPT_INJECTION_DETECTED",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            payload=None,
            error="Blocked: suspicious instruction override inside fetched webpage.",
        )

    return ToolCallResult(
        tool_name="fetch_legal_url",
        args={"url": url},
        ok=True,
        status="OK",
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        payload={"url": url, "chars": len(clean), "text": clean},
    )


def tool_search_tavily_news(query: str, max_results: int = 3) -> ToolCallResult:
    t0 = time.perf_counter()
    adapter = TavilyNewsAdapter()
    res = adapter.search_legal_news(query, max_results=max_results)
    return ToolCallResult(
        tool_name="search_tavily_news",
        args={"query": query, "max_results": max_results},
        ok=bool(res.get("live")),
        status=str(res.get("status", "UNKNOWN")),
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        payload=res.get("results", []),
        error="" if res.get("live") else str(res.get("message", "")),
    )
