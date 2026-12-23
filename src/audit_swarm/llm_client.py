"""Live Gemini REST client with retry, exponential backoff, and model fallback."""

import json
import os
import re
import time
from typing import Any, Dict, Iterator, List, Sequence
import requests
from langsmith import traceable

from .config import get_gemini_api_key, get_gemini_model, load_dotenv
from .guardrails import redact_pii
from .models import ExtractedFact, SourceDocument
from .prompts import FACT_EXTRACTOR_SYSTEM_PROMPT
from .verification import verify_span

DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-flash-lite-latest",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
)
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}


class GeminiClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        fallback_models: Sequence[str] = DEFAULT_FALLBACK_MODELS,
        max_retries: int = 1,
    ):
        self.api_key = api_key or get_gemini_api_key()
        self.model = model or get_gemini_model()
        # Preserve order while deduplicating primary + fallback models
        seen = set()
        self.models: List[str] = []
        for m in (self.model, *fallback_models):
            if m and m not in seen:
                seen.add(m)
                self.models.append(m)
        self.max_retries = max_retries
        self.last_model_used: str | None = None
        self.last_usage: Dict[str, int] = {}
        self.last_ttft_ms: float = 0.0

        if not self.api_key:
            raise RuntimeError(
                "[ACTION REQUIRED] GEMINI_API_KEY is not set. "
                "Set it in your environment or .env file."
            )

    @traceable(run_type="llm", name="gemini_generate_content")
    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.0,
        response_mime_type: str | None = None,
    ) -> str:
        gen_cfg: Dict[str, Any] = {"temperature": temperature}
        if response_mime_type:
            gen_cfg["responseMimeType"] = response_mime_type

        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        last_err: str = "Unknown Gemini error"
        for model_name in self.models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            for attempt in range(self.max_retries + 1):
                try:
                    resp = requests.post(
                        url,
                        headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                        json=payload,
                        timeout=25,
                    )
                except requests.RequestException as exc:
                    last_err = f"Network error for model '{model_name}': {type(exc).__name__}"
                    if attempt < self.max_retries:
                        time.sleep(0.5 * (2**attempt))
                        continue
                    break

                if resp.ok:
                    try:
                        data = resp.json()
                    except ValueError:
                        last_err = f"Gemini '{model_name}' returned non-JSON body"
                        break
                    candidates = data.get("candidates", [])
                    if not candidates:
                        last_err = f"Gemini '{model_name}' returned no candidates"
                        break
                    parts = candidates[0].get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in parts)
                    if not text.strip():
                        last_err = f"Gemini '{model_name}' returned empty text (safety/finish={candidates[0].get('finishReason')})"
                        break
                    self.last_model_used = model_name
                    usage = data.get("usageMetadata", {}) or {}
                    self.last_usage = {
                        "prompt_tokens": int(usage.get("promptTokenCount", 0) or 0),
                        "output_tokens": int(usage.get("candidatesTokenCount", 0) or 0),
                        "total_tokens": int(usage.get("totalTokenCount", 0) or 0),
                    }
                    return text

                last_err = f"HTTP {resp.status_code} for model '{model_name}'"
                if resp.status_code in TRANSIENT_HTTP_CODES and attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                break

        raise RuntimeError(f"All Gemini models failed. Last error: {last_err}")

    def stream_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        """Stream text tokens via Gemini SSE (`streamGenerateContent?alt=sse`) and record real TTFT."""
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        last_err = "Unknown Gemini streaming error"
        for model_name in self.models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:streamGenerateContent?alt=sse"
            t_start = time.perf_counter()
            got_any_token = False
            try:
                with requests.post(
                    url,
                    headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                    json=payload,
                    stream=True,
                    timeout=30,
                ) as resp:
                    if not resp.ok:
                        last_err = f"HTTP {resp.status_code} for model '{model_name}'"
                        continue
                    self.last_model_used = model_name
                    for raw_line in resp.iter_lines(decode_unicode=True):
                        if not raw_line or not raw_line.startswith("data:"):
                            continue
                        body = raw_line[5:].strip()
                        if not body or body == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(body)
                        except json.JSONDecodeError:
                            continue
                        usage = chunk.get("usageMetadata")
                        if usage:
                            self.last_usage = {
                                "prompt_tokens": int(usage.get("promptTokenCount", 0) or 0),
                                "output_tokens": int(usage.get("candidatesTokenCount", 0) or 0),
                                "total_tokens": int(usage.get("totalTokenCount", 0) or 0),
                            }
                        candidates = chunk.get("candidates", [])
                        if not candidates:
                            continue
                        parts = candidates[0].get("content", {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in parts)
                        if text:
                            if not got_any_token:
                                self.last_ttft_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                                got_any_token = True
                            yield text
                if got_any_token:
                    return
                last_err = f"Gemini '{model_name}' yielded zero tokens"
            except requests.RequestException as exc:
                last_err = f"Stream network error for '{model_name}': {type(exc).__name__}"
                if got_any_token:
                    return
                continue

        raise RuntimeError(f"All Gemini streaming models failed. Last error: {last_err}")

    def extract_verified_facts(self, doc: SourceDocument, max_chars: int = 6000) -> tuple[List[ExtractedFact], Dict[str, Any]]:
        excerpt = doc.content[:max_chars]
        redacted_excerpt, pii_redactions = redact_pii(excerpt)
        truncated = len(doc.content) > max_chars

        system_prompt = FACT_EXTRACTOR_SYSTEM_PROMPT
        raw = self.generate_text(
            prompt=f"DOC_ID: {doc.doc_id}\nEXCERPT:\n{redacted_excerpt}",
            system_instruction=system_prompt,
            temperature=0.0,
            response_mime_type="application/json",
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE | re.DOTALL)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Malformed JSON from Gemini: {exc}") from exc
        if not isinstance(parsed, list):
            raise RuntimeError("Expected JSON array of facts from Gemini.")

        verified_facts: List[ExtractedFact] = []
        rejected: List[Dict[str, str]] = []
        match_kinds: Dict[str, int] = {"EXACT": 0, "SOFT_WHITESPACE": 0, "TOO_SHORT": 0, "NO_MATCH": 0}

        for i, item in enumerate(parsed, start=1):
            if not isinstance(item, dict) or not item.get("statement") or not item.get("source_span"):
                rejected.append({"fact_id": f"F{i}", "reason": "INVALID_SCHEMA"})
                continue
            ok, kind = verify_span(doc.content, str(item["source_span"]), mode="soft_whitespace")
            match_kinds[kind] = match_kinds.get(kind, 0) + 1
            if ok:
                verified_facts.append(
                    ExtractedFact(
                        fact_id=str(item.get("fact_id") or f"F{i}"),
                        doc_id=doc.doc_id,
                        statement=str(item["statement"]),
                        source_span=str(item["source_span"]),
                        is_electronic_evidence=bool(item.get("is_electronic_evidence", False)),
                    )
                )
            else:
                rejected.append({"fact_id": str(item.get("fact_id") or f"F{i}"), "reason": kind})

        meta = {
            "model_used": self.last_model_used or self.model,
            "truncated": truncated,
            "pii_redactions": pii_redactions,
            "total_proposed": len(parsed),
            "verified_count": len(verified_facts),
            "rejected": rejected,
            "match_kinds": match_kinds,
        }
        return verified_facts, meta
