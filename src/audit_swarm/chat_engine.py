"""
End-to-End Conversational Legal Evidence Audit Engine.
Wires together:
  1. Default-deny Guardrails (domain + injection + PII redaction)
  2. Temporal Statutory Router (IPC/CrPC/IEA < 2024-07-01 <= BNS/BNSS/BSA)
  3. Hybrid Retrieval (BM25 + Dense SVD-128 + RRF + Reranker) over real SC judgments
  4. Optional Live Tavily News Search (SEBI / RBI / MCA / Supreme Court)
  5. Live Gemini Synthesis (Client Clarity View or Lawyer Audit View)
  6. Deterministic Verifier / Citation Trace + Append-Only Audit Metadata
"""

import hashlib
import os
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, Iterator, List, Optional
from langsmith import traceable

from .config import CUTOFF_DATE, load_dotenv
from .graph import build_audit_graph, create_sqlite_checkpointer
from .guardrails import GuardrailDecision, _contains_injection, evaluate_input_guardrails, redact_pii
from .hybrid_retrieval import HybridRetriever
from .llm_client import GeminiClient
from .models import LegalRegime
from .news_adapter import TavilyNewsAdapter
from .prompts import build_chat_system_prompt
from .telemetry import TelemetryTracker
from .verification import verify_span

DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), "%Y-%m-%d"),
    (re.compile(r"\b(\d{2})-(\d{2})-(\d{4})\b"), "%d-%m-%Y"),
    (re.compile(r"\b(\d{2})/(\d{2})/(\d{4})\b"), "%d/%m/%Y"),
]

NEWS_TRIGGER_WORDS = {"sebi", "rbi", "mca", "nclt", "latest", "recent", "news", "amendment", "2025", "2026", "corporate"}


@dataclass
class ChatTurnResult:
    answer: str
    blocked: bool = False
    block_category: str = "OK"
    regime: Optional[str] = None
    elec_cert_required: Optional[str] = None
    offence_date_used: Optional[str] = None
    citations: List[Dict[str, Any]] = field(default_factory=list)
    news_items: List[Dict[str, str]] = field(default_factory=list)
    pii_redactions: List[str] = field(default_factory=list)
    doc_sha256: Optional[str] = None
    span_checks: List[Dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    model_used: str = ""
    raw_error: Optional[str] = None
    graph_trace: List[str] = field(default_factory=list)


OFFENCE_CONTEXT_RE = re.compile(
    r"(?:offence|offense|incident|crime|committed|occurred|alleged\s+act)\D{0,35}?"
    r"(\d{4}-\d{2}-\d{2}|\d{2}-\d{2}-\d{4}|\d{2}/\d{2}/\d{4})",
    re.I,
)

CRIMINAL_EVIDENCE_WORDS = {
    "fir", "offence", "offense", "ipc", "bns", "crpc", "bnss", "bsa", "iea",
    "cctv", "cdr", "electronic", "certificate", "65b", "63", "witness", "theft",
    "fraud", "bail", "chargesheet", "conviction", "seizure", "admissibility",
}


def _parse_any_date(token: str) -> Optional[date]:
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(token, fmt).date()
        except ValueError:
            continue
    return None


def detect_date_in_text(text: str) -> Optional[date]:
    """Prefer dates tied to offence/incident keywords over FIR registration dates."""
    if not text:
        return None
    m_off = OFFENCE_CONTEXT_RE.search(text)
    if m_off:
        dt = _parse_any_date(m_off.group(1))
        if dt is not None:
            return dt
    for pat, fmt in DATE_PATTERNS:
        m = pat.search(text)
        if m:
            try:
                return datetime.strptime(m.group(0), fmt).date()
            except ValueError:
                continue
    return None


def resolve_regime(offence_date: Optional[date]) -> tuple[str, str]:
    if offence_date is None:
        return "UNKNOWN_OFFENCE_DATE", "Check offence/FIR date (< 2024-07-01: Sec 65B IEA; >= 2024-07-01: Sec 63 BSA)"
    if offence_date >= CUTOFF_DATE:
        return LegalRegime.MODERN_BNS.value, "Section 63 BSA 2023"
    return LegalRegime.LEGACY_IPC.value, "Section 65B IEA 1872"


class LegalAuditChatEngine:
    def __init__(self, retriever: HybridRetriever, checkpointer: Optional[Any] = None):
        load_dotenv()
        self.retriever = retriever
        self.news = TavilyNewsAdapter()
        self.checkpointer = checkpointer or create_sqlite_checkpointer()
        self.graph = build_audit_graph(checkpointer=self.checkpointer)
        self.telemetry = TelemetryTracker()
        self._llm: Optional[GeminiClient] = None

    @property
    def llm(self) -> GeminiClient:
        if self._llm is None:
            self._llm = GeminiClient()
        return self._llm

    def _prepare_turn(
        self,
        user_query: str,
        persona: str,
        offence_date: Optional[date],
        uploaded_doc_text: str,
        use_live_news: bool,
        top_k: int,
        thread_id: Optional[str],
        conversation_history: str,
    ) -> Dict[str, Any]:
        active_thread_id = thread_id or hashlib.sha256(user_query.encode("utf-8")).hexdigest()[:12]
        inferred_dt = offence_date or detect_date_in_text(user_query) or detect_date_in_text(uploaded_doc_text)
        graph_out = self.graph.invoke(
            {
                "query": user_query,
                "offence_date": inferred_dt.isoformat() if inferred_dt else None,
                "doc_text": uploaded_doc_text[:8000] if uploaded_doc_text else "",
                "max_retries": 2,
            },
            config={"configurable": {"thread_id": active_thread_id}},
        )
        graph_trace = list(graph_out.get("trace", []))
        if graph_out.get("verdict") == "BLOCKED":
            return {
                "blocked": True,
                "block_category": graph_out.get("guardrail_category", "BLOCKED"),
                "block_reason": graph_out.get("final_response", "Blocked by guardrail."),
                "active_thread_id": active_thread_id,
                "graph_trace": graph_trace,
            }

        safe_query = graph_out.get("sanitized_query") or user_query
        redactions = list(graph_out.get("pii_redactions", []))
        doc_hash: Optional[str] = None
        safe_doc = ""
        if uploaded_doc_text.strip():
            if _contains_injection(uploaded_doc_text[:8000]):
                return {
                    "blocked": True,
                    "block_category": "PROMPT_INJECTION",
                    "block_reason": "Blocked by guardrail (PROMPT_INJECTION): suspicious instruction override detected inside uploaded document.",
                    "active_thread_id": active_thread_id,
                    "graph_trace": graph_trace,
                }
            doc_hash = hashlib.sha256(uploaded_doc_text.encode("utf-8")).hexdigest()
            safe_doc, doc_pii = redact_pii(uploaded_doc_text[:8000])
            redactions.extend(p for p in doc_pii if p not in redactions)

        effective_dt = offence_date or detect_date_in_text(safe_query) or detect_date_in_text(safe_doc)
        regime, elec_cert = resolve_regime(effective_dt)

        hits = self.retriever.search_reranked(safe_query, top_k=top_k)
        citations: List[Dict[str, Any]] = []
        context_blocks: List[str] = []
        for rank, (idx, score) in enumerate(hits, start=1):
            d = self.retriever.docs[idx]
            citations.append(
                {
                    "rank": rank,
                    "doc_id": d.doc_id,
                    "score": round(score, 4),
                    "decision_date": d.meta.get("decision_date"),
                    "regime": d.meta.get("legal_regime"),
                    "snippet": d.text[:450],
                }
            )
            context_blocks.append(f"[PRECEDENT {rank} | decision_date={d.meta.get('decision_date')}]\n{d.text[:550]}")

        news_items: List[Dict[str, str]] = []
        wants_news = use_live_news and any(w in safe_query.lower() for w in NEWS_TRIGGER_WORDS)
        if wants_news and self.news.configured:
            news_res = self.news.search_legal_news(safe_query, max_results=3)
            if news_res.get("live"):
                news_items = news_res.get("results", [])
                for i, item in enumerate(news_items, start=1):
                    context_blocks.append(
                        f"[LIVE NEWS {i} | {item.get('published_date')}]\n{item.get('title')}: {item.get('snippet')}"
                    )

        if safe_doc:
            context_blocks.insert(0, f"[UPLOADED CASE DOCUMENT | SHA256={doc_hash[:12]}]\n{safe_doc}")

        q_tokens = set(re.findall(r"[a-z0-9]+", (safe_query + " " + safe_doc[:1000]).lower()))
        is_criminal_or_evidence = bool(q_tokens & CRIMINAL_EVIDENCE_WORDS) or (offence_date is not None)
        sys_prompt = build_chat_system_prompt(persona=persona, is_criminal_or_evidence=is_criminal_or_evidence)

        history_block = f"RECENT THREAD HISTORY:\n{conversation_history}\n\n" if conversation_history.strip() else ""
        prompt = (
            f"{history_block}"
            f"USER QUESTION: {safe_query}\n"
            f"RESOLVED OFFENCE DATE: {effective_dt.isoformat() if effective_dt else 'Not specified'}\n"
            f"ASSIGNED REGIME: {regime}\n"
            f"ELECTRONIC EVIDENCE CERT RULE: {elec_cert}\n\n"
            f"CONTEXT:\n" + ("\n\n".join(context_blocks) if context_blocks else "No matching precedents found.")
        )
        return {
            "blocked": False,
            "active_thread_id": active_thread_id,
            "graph_trace": graph_trace,
            "safe_doc": safe_doc,
            "doc_hash": doc_hash,
            "redactions": sorted(set(redactions)),
            "effective_dt": effective_dt,
            "regime": regime,
            "elec_cert": elec_cert,
            "citations": citations,
            "news_items": news_items,
            "sys_prompt": sys_prompt,
            "prompt": prompt,
        }

    def stream_answer(
        self,
        user_query: str,
        persona: str = "Client (Plain Language)",
        offence_date: Optional[date] = None,
        uploaded_doc_text: str = "",
        use_live_news: bool = True,
        top_k: int = 4,
        thread_id: Optional[str] = None,
        conversation_history: str = "",
    ) -> tuple[Iterator[str], Dict[str, Any]]:
        """Return (token_stream, mutable_meta_dict) populated once streaming completes."""
        t0 = time.perf_counter()
        prep = self._prepare_turn(
            user_query, persona, offence_date, uploaded_doc_text, use_live_news, top_k, thread_id, conversation_history
        )
        meta: Dict[str, Any] = {
            "blocked": prep["blocked"],
            "block_category": prep.get("block_category", "OK"),
            "regime": prep.get("regime", "BLOCKED"),
            "elec_cert_required": prep.get("elec_cert"),
            "offence_date_used": prep["effective_dt"].isoformat() if prep.get("effective_dt") else None,
            "citations": prep.get("citations", []),
            "news_items": prep.get("news_items", []),
            "pii_redactions": prep.get("redactions", []),
            "doc_sha256": prep.get("doc_hash"),
            "graph_trace": prep["graph_trace"],
            "model_used": "",
            "ttft_ms": 0.0,
            "latency_ms": 0.0,
            "full_text": "",
        }
        if prep["blocked"]:
            def _blocked_gen() -> Iterator[str]:
                lat = round((time.perf_counter() - t0) * 1000.0, 1)
                meta["latency_ms"] = lat
                meta["full_text"] = prep["block_reason"]
                self.telemetry.log_turn(
                    prep["active_thread_id"], persona, "BLOCKED", "guardrail",
                    0, 0, lat, True, prep["block_category"], 0, 0,
                )
                yield prep["block_reason"]
            return _blocked_gen(), meta

        def _token_gen() -> Iterator[str]:
            parts: List[str] = []
            raw_error: Optional[str] = None
            try:
                for tok in self.llm.stream_text(
                    prompt=prep["prompt"],
                    system_instruction=prep["sys_prompt"],
                    temperature=0.1,
                ):
                    parts.append(tok)
                    yield tok
                meta["model_used"] = self.llm.last_model_used or self.llm.model
                meta["ttft_ms"] = self.llm.last_ttft_ms
            except Exception as exc:
                raw_error = str(exc)[:220]
                meta["model_used"] = "fallback_deterministic"
                fallback = (
                    f"**Live LLM unavailable right now** (`{raw_error}`). Deterministic audit:\n"
                    f"- **Regime:** `{prep['regime']}` | **Cert:** `{prep['elec_cert']}`"
                )
                parts.append(fallback)
                yield fallback
            full = "".join(parts)
            lat = round((time.perf_counter() - t0) * 1000.0, 1)
            meta["full_text"] = full
            meta["latency_ms"] = lat
            usage = self.llm.last_usage if (self._llm is not None and raw_error is None) else {}
            self.telemetry.log_turn(
                prep["active_thread_id"], persona, prep["regime"], meta["model_used"],
                int(usage.get("prompt_tokens", 0)), int(usage.get("output_tokens", 0)),
                lat, False, "OK", len(prep["citations"]), len(prep["news_items"]),
            )

        return _token_gen(), meta

    @traceable(
        run_type="chain",
        name="legal_support_ai_turn",
        metadata={
            "agent_id": os.getenv("LANGSMITH_AGENT_ID", "legal-support-ai"),
            "environment": os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "local"),
        },
    )
    def answer(
        self,
        user_query: str,
        persona: str = "Client (Plain Language)",
        offence_date: Optional[date] = None,
        uploaded_doc_text: str = "",
        use_live_news: bool = True,
        top_k: int = 4,
        thread_id: Optional[str] = None,
        conversation_history: str = "",
    ) -> ChatTurnResult:
        t0 = time.perf_counter()
        active_thread_id = thread_id or hashlib.sha256(user_query.encode("utf-8")).hexdigest()[:12]

        # 1. Execute compiled LangGraph StateGraph with persistent SQLite checkpointer
        graph_out = self.graph.invoke(
            {
                "query": user_query,
                "offence_date": (
                    (offence_date or detect_date_in_text(user_query) or detect_date_in_text(uploaded_doc_text)).isoformat()
                    if (offence_date or detect_date_in_text(user_query) or detect_date_in_text(uploaded_doc_text))
                    else None
                ),
                "doc_text": uploaded_doc_text[:8000] if uploaded_doc_text else "",
                "max_retries": 2,
            },
            config={"configurable": {"thread_id": active_thread_id}},
        )
        graph_trace = list(graph_out.get("trace", []))
        if graph_out.get("verdict") == "BLOCKED":
            lat = round((time.perf_counter() - t0) * 1000.0, 1)
            self.telemetry.log_turn(
                active_thread_id, persona, "BLOCKED", "guardrail",
                0, 0, lat, True, graph_out.get("guardrail_category", "BLOCKED"), 0, 0,
            )
            return ChatTurnResult(
                answer=graph_out.get("final_response", "Blocked by guardrail."),
                blocked=True,
                block_category=graph_out.get("guardrail_category", "BLOCKED"),
                graph_trace=graph_trace,
                latency_ms=lat,
            )

        safe_query = graph_out.get("sanitized_query") or user_query
        redactions = list(graph_out.get("pii_redactions", []))

        # 2. Sanitize, injection-screen, & hash optional uploaded case document
        doc_hash: Optional[str] = None
        safe_doc = ""
        if uploaded_doc_text.strip():
            if _contains_injection(uploaded_doc_text[:8000]):
                return ChatTurnResult(
                    answer="Blocked by guardrail (PROMPT_INJECTION): suspicious instruction override detected inside uploaded document.",
                    blocked=True,
                    block_category="PROMPT_INJECTION",
                    graph_trace=graph_trace,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                )
            doc_hash = hashlib.sha256(uploaded_doc_text.encode("utf-8")).hexdigest()
            safe_doc, doc_pii = redact_pii(uploaded_doc_text[:8000])
            redactions.extend(p for p in doc_pii if p not in redactions)

        # 3. Temporal Statutory Router (uses explicit offence_date, else extracts from query/doc)
        effective_dt = offence_date or detect_date_in_text(safe_query) or detect_date_in_text(safe_doc)
        regime, elec_cert = resolve_regime(effective_dt)

        # 4. Hybrid Retrieval over real Supreme Court judgments
        hits = self.retriever.search_reranked(safe_query, top_k=top_k)
        citations: List[Dict[str, Any]] = []
        context_blocks: List[str] = []
        for rank, (idx, score) in enumerate(hits, start=1):
            d = self.retriever.docs[idx]
            cit_obj = {
                "rank": rank,
                "doc_id": d.doc_id,
                "score": round(score, 4),
                "decision_date": d.meta.get("decision_date"),
                "regime": d.meta.get("legal_regime"),
                "snippet": d.text[:450],
            }
            citations.append(cit_obj)
            context_blocks.append(f"[PRECEDENT {rank} | decision_date={d.meta.get('decision_date')}]\n{d.text[:550]}")

        # 5. Live Tavily Corporate/Regulatory News (when enabled & relevant)
        news_items: List[Dict[str, str]] = []
        q_lower = safe_query.lower()
        wants_news = use_live_news and any(w in q_lower for w in NEWS_TRIGGER_WORDS)
        if wants_news and self.news.configured:
            news_res = self.news.search_legal_news(safe_query, max_results=3)
            if news_res.get("live"):
                news_items = news_res.get("results", [])
                for i, item in enumerate(news_items, start=1):
                    context_blocks.append(
                        f"[LIVE NEWS {i} | {item.get('published_date')}]\n{item.get('title')}: {item.get('snippet')}"
                    )

        if safe_doc:
            context_blocks.insert(0, f"[UPLOADED CASE DOCUMENT | SHA256={doc_hash[:12]}]\n{safe_doc}")

        # 6. Persona- & domain-appropriate live Gemini synthesis (versioned rubric prompts)
        q_tokens = set(re.findall(r"[a-z0-9]+", (safe_query + " " + safe_doc[:1000]).lower()))
        is_criminal_or_evidence = bool(q_tokens & CRIMINAL_EVIDENCE_WORDS) or (offence_date is not None)
        sys_prompt = build_chat_system_prompt(persona=persona, is_criminal_or_evidence=is_criminal_or_evidence)

        history_block = f"RECENT THREAD HISTORY:\n{conversation_history}\n\n" if conversation_history.strip() else ""
        prompt = (
            f"{history_block}"
            f"USER QUESTION: {safe_query}\n"
            f"RESOLVED OFFENCE DATE: {effective_dt.isoformat() if effective_dt else 'Not specified'}\n"
            f"ASSIGNED REGIME: {regime}\n"
            f"ELECTRONIC EVIDENCE CERT RULE: {elec_cert}\n\n"
            f"CONTEXT:\n" + ("\n\n".join(context_blocks) if context_blocks else "No matching precedents found.")
        )

        try:
            answer_text = self.llm.generate_text(prompt=prompt, system_instruction=sys_prompt, temperature=0.1)
            model_used = self.llm.last_model_used or self.llm.model
            raw_error = None
        except Exception as exc:
            model_used = "fallback_deterministic"
            raw_error = str(exc)[:220]
            answer_text = (
                f"**Live LLM unavailable right now** (`{raw_error}`). Here is the deterministic audit result:\n\n"
                f"- **Assigned Regime:** `{regime}`\n"
                f"- **Electronic Evidence Certificate:** `{elec_cert}`\n"
                f"- **Top Retrieved Precedents:** {len(citations)} matched from Supreme Court catalog."
            )

        # 7. Verify uploaded-doc quote check if a quoted phrase appears in answer
        span_checks: List[Dict[str, Any]] = []
        if safe_doc:
            for quote in re.findall(r'"([^"]{12,180})"', answer_text)[:5]:
                ok, kind = verify_span(uploaded_doc_text, quote, mode="soft_whitespace")
                span_checks.append({"quote": quote, "verified": ok, "kind": kind})

        lat = round((time.perf_counter() - t0) * 1000.0, 1)
        usage = self.llm.last_usage if (self._llm is not None and raw_error is None) else {}
        self.telemetry.log_turn(
            active_thread_id, persona, regime, model_used,
            int(usage.get("prompt_tokens", 0)), int(usage.get("output_tokens", 0)),
            lat, False, "OK", len(citations), len(news_items),
        )
        return ChatTurnResult(
            answer=answer_text,
            blocked=False,
            block_category="OK",
            regime=regime,
            elec_cert_required=elec_cert,
            offence_date_used=effective_dt.isoformat() if effective_dt else None,
            citations=citations,
            news_items=news_items,
            pii_redactions=sorted(set(redactions)),
            doc_sha256=doc_hash,
            span_checks=span_checks,
            latency_ms=lat,
            model_used=model_used,
            raw_error=raw_error,
            graph_trace=graph_trace,
        )
