"""
Real LangGraph StateGraph Orchestrator with:
  - Typed state schema (GraphAuditState)
  - Conditional routing edges (NOT a linear chain!):
      1. guardrail_node --(blocked)--> reject_node --> END
                        --(allowed)--> temporal_router_node
      2. temporal_router_node --(LEGACY_IPC)--> legacy_mapper_node --> retrieve_node
                              --(MODERN_BNS)--> modern_mapper_node --> retrieve_node
                              --(UNKNOWN)-----> retrieve_node
      3. retrieve_node --> extract_verify_node --> verifier_gate_node
      4. verifier_gate_node --(PASS)--------------> respond_node --> END
                            --(RETRY, cyclic!)----> extract_verify_node
                            --(HUMAN_ESCALATION)--> escalate_node --> END
  - Persistence checkpointer: MemorySaver() (thread_id resumable state)
"""

import sqlite3
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .config import CUTOFF_DATE, get_data_dir
from .guardrails import evaluate_input_guardrails
from .models import LegalRegime
from .verification import verify_span


class GraphAuditState(TypedDict, total=False):
    query: str
    offence_date: Optional[str]  # ISO YYYY-MM-DD
    doc_text: str
    guardrail_allowed: bool
    guardrail_category: str
    guardrail_reason: str
    sanitized_query: str
    pii_redactions: List[str]
    regime: str
    elec_cert_required: str
    statutory_notes: str
    citations: List[Dict[str, Any]]
    proposed_spans: List[str]
    verified_spans: List[str]
    rejected_spans: List[str]
    retry_count: int
    max_retries: int
    verdict: Literal["PASS", "RETRY", "HUMAN_ESCALATION", "BLOCKED"]
    final_response: str
    trace: List[str]


def _append_trace(state: GraphAuditState, node: str) -> List[str]:
    return [*state.get("trace", []), node]


def guardrail_node(state: GraphAuditState) -> Dict[str, Any]:
    dec = evaluate_input_guardrails(state.get("query", ""))
    return {
        "guardrail_allowed": dec.allowed,
        "guardrail_category": dec.category,
        "guardrail_reason": dec.reason,
        "sanitized_query": dec.sanitized_text,
        "pii_redactions": dec.redactions,
        "retry_count": 0,
        "trace": ["guardrail"],  # reset per turn so persistent thread_id doesn't append stale traces
    }


def reject_node(state: GraphAuditState) -> Dict[str, Any]:
    return {
        "verdict": "BLOCKED",
        "final_response": f"Blocked ({state.get('guardrail_category')}): {state.get('guardrail_reason')}",
        "trace": _append_trace(state, "reject"),
    }


def temporal_router_node(state: GraphAuditState) -> Dict[str, Any]:
    raw_dt = state.get("offence_date")
    if not raw_dt:
        return {
            "regime": "UNKNOWN_OFFENCE_DATE",
            "elec_cert_required": "PENDING_OFFENCE_DATE",
            "trace": _append_trace(state, "temporal_router"),
        }
    dt = date.fromisoformat(raw_dt[:10])
    if dt >= CUTOFF_DATE:
        return {
            "regime": LegalRegime.MODERN_BNS.value,
            "elec_cert_required": "Section 63 BSA 2023",
            "trace": _append_trace(state, "temporal_router"),
        }
    return {
        "regime": LegalRegime.LEGACY_IPC.value,
        "elec_cert_required": "Section 65B IEA 1872",
        "trace": _append_trace(state, "temporal_router"),
    }


def legacy_mapper_node(state: GraphAuditState) -> Dict[str, Any]:
    return {
        "statutory_notes": "Pre-July 1, 2024: IPC 1860 / CrPC 1973 / IEA 1872 (electronic records u/s 65B IEA).",
        "trace": _append_trace(state, "legacy_mapper"),
    }


def modern_mapper_node(state: GraphAuditState) -> Dict[str, Any]:
    return {
        "statutory_notes": "On/after July 1, 2024: BNS 2023 / BNSS 2023 / BSA 2023 (electronic records u/s 63 BSA).",
        "trace": _append_trace(state, "modern_mapper"),
    }


def retrieve_node(state: GraphAuditState) -> Dict[str, Any]:
    # Placeholder hook — plug in HybridRetriever instance for live queries
    existing = state.get("citations", [])
    return {
        "citations": existing,
        "trace": _append_trace(state, "retrieve"),
    }


def extract_verify_node(state: GraphAuditState) -> Dict[str, Any]:
    doc_text = state.get("doc_text", "")
    proposed = state.get("proposed_spans", [])
    verified: List[str] = []
    rejected: List[str] = []

    if doc_text and proposed:
        for sp in proposed:
            ok, _kind = verify_span(doc_text, sp, mode="soft_whitespace")
            (verified if ok else rejected).append(sp)

    retry_count = state.get("retry_count", 0)
    if rejected:
        retry_count += 1

    return {
        "verified_spans": verified,
        "rejected_spans": rejected,
        "retry_count": retry_count,
        "trace": _append_trace(state, "extract_verify"),
    }


def verifier_gate_node(state: GraphAuditState) -> Dict[str, Any]:
    rejected = state.get("rejected_spans", [])
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)

    if not rejected:
        verdict: Literal["PASS", "RETRY", "HUMAN_ESCALATION"] = "PASS"
    elif retry_count < max_retries:
        verdict = "RETRY"
    else:
        verdict = "HUMAN_ESCALATION"

    return {
        "verdict": verdict,
        "trace": _append_trace(state, "verifier_gate"),
    }


def respond_node(state: GraphAuditState) -> Dict[str, Any]:
    return {
        "final_response": (
            f"PASS | Regime={state.get('regime')} | Cert={state.get('elec_cert_required')} | "
            f"Verified spans={len(state.get('verified_spans', []))}"
        ),
        "trace": _append_trace(state, "respond"),
    }


def escalate_node(state: GraphAuditState) -> Dict[str, Any]:
    return {
        "final_response": (
            f"HUMAN_ESCALATION after {state.get('retry_count')} retries: "
            f"{len(state.get('rejected_spans', []))} unverified citation(s) flagged."
        ),
        "trace": _append_trace(state, "escalate"),
    }


# ---------- Conditional Edge Routers ----------

def _route_after_guardrail(state: GraphAuditState) -> str:
    return "temporal_router" if state.get("guardrail_allowed") else "reject"


def _route_after_temporal(state: GraphAuditState) -> str:
    regime = state.get("regime")
    if regime == LegalRegime.LEGACY_IPC.value:
        return "legacy_mapper"
    if regime == LegalRegime.MODERN_BNS.value:
        return "modern_mapper"
    return "retrieve"


def _route_after_verifier(state: GraphAuditState) -> str:
    v = state.get("verdict")
    if v == "PASS":
        return "respond"
    if v == "RETRY":
        return "extract_verify"
    return "escalate"


def create_sqlite_checkpointer(db_path: Optional[Path] = None) -> SqliteSaver:
    """Create a persistent WAL-mode LangGraph SqliteSaver checkpointer."""
    target = db_path or (get_data_dir() / "langgraph_checkpoints.db")
    target.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(target), check_same_thread=False)
    con.execute("PRAGMA journal_mode = WAL;")
    con.execute("PRAGMA busy_timeout = 5000;")
    return SqliteSaver(con)


def build_audit_graph(
    checkpointer: Optional[Any] = None,
    retriever=None,
    news_adapter=None,
    llm_client=None,
):
    def _retrieve_node(state: GraphAuditState) -> Dict[str, Any]:
        existing = list(state.get("citations", []))
        if retriever is not None and state.get("sanitized_query"):
            hits = retriever.search_reranked(state["sanitized_query"], top_k=4)
            existing = [
                {
                    "rank": rank,
                    "doc_id": retriever.docs[idx].doc_id,
                    "score": round(score, 4),
                    "decision_date": retriever.docs[idx].meta.get("decision_date"),
                    "snippet": retriever.docs[idx].text[:450],
                }
                for rank, (idx, score) in enumerate(hits, start=1)
            ]
        return {"citations": existing, "trace": _append_trace(state, "retrieve")}

    def _extract_verify_node(state: GraphAuditState) -> Dict[str, Any]:
        doc_text = state.get("doc_text", "")
        proposed = list(state.get("proposed_spans", []))
        # If live LLM client is attached and caller didn't supply spans, extract real facts
        if llm_client is not None and doc_text and not proposed:
            from .models import SourceDocument

            tmp_doc = SourceDocument(doc_id="UPLOADED_DOC", doc_type="FIR", content=doc_text)
            facts, _meta = llm_client.extract_verified_facts(tmp_doc)
            proposed = [f.source_span for f in facts]

        verified: List[str] = []
        rejected: List[str] = []
        if doc_text and proposed:
            for sp in proposed:
                ok, _kind = verify_span(doc_text, sp, mode="soft_whitespace")
                (verified if ok else rejected).append(sp)

        retry_count = state.get("retry_count", 0)
        if rejected:
            retry_count += 1

        return {
            "proposed_spans": proposed,
            "verified_spans": verified,
            "rejected_spans": rejected,
            "retry_count": retry_count,
            "trace": _append_trace(state, "extract_verify"),
        }

    builder = StateGraph(GraphAuditState)

    builder.add_node("guardrail", guardrail_node)
    builder.add_node("reject", reject_node)
    builder.add_node("temporal_router", temporal_router_node)
    builder.add_node("legacy_mapper", legacy_mapper_node)
    builder.add_node("modern_mapper", modern_mapper_node)
    builder.add_node("retrieve", _retrieve_node)
    builder.add_node("extract_verify", _extract_verify_node)
    builder.add_node("verifier_gate", verifier_gate_node)
    builder.add_node("respond", respond_node)
    builder.add_node("escalate", escalate_node)

    builder.add_edge(START, "guardrail")
    builder.add_conditional_edges(
        "guardrail",
        _route_after_guardrail,
        {"temporal_router": "temporal_router", "reject": "reject"},
    )
    builder.add_edge("reject", END)

    builder.add_conditional_edges(
        "temporal_router",
        _route_after_temporal,
        {
            "legacy_mapper": "legacy_mapper",
            "modern_mapper": "modern_mapper",
            "retrieve": "retrieve",
        },
    )
    builder.add_edge("legacy_mapper", "retrieve")
    builder.add_edge("modern_mapper", "retrieve")
    builder.add_edge("retrieve", "extract_verify")
    builder.add_edge("extract_verify", "verifier_gate")

    builder.add_conditional_edges(
        "verifier_gate",
        _route_after_verifier,
        {
            "respond": "respond",
            "extract_verify": "extract_verify",  # genuine cyclic retry edge!
            "escalate": "escalate",
        },
    )
    builder.add_edge("respond", END)
    builder.add_edge("escalate", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


def get_graph_mermaid() -> str:
    app = build_audit_graph()
    return app.get_graph().draw_mermaid()
