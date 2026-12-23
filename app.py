"""
Legal Evidence Audit Swarm — Chatbot-First Production App (Streamlit).
Includes persistent SQLite multi-thread memory (LangGraph SqliteSaver + SQLiteThreadStore)
surviving browser refreshes and server restarts.
"""

import json
import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from audit_swarm.chat_engine import LegalAuditChatEngine
from audit_swarm.config import PROJECT_ROOT, get_data_dir
from audit_swarm.eval_hybrid import load_catalog_docs
from audit_swarm.file_safety import process_uploaded_file
from audit_swarm.hybrid_retrieval import HybridRetriever
from audit_swarm.rate_limiter import TokenBucketRateLimiter
from audit_swarm.thread_store import SQLiteThreadStore

st.set_page_config(page_title="Legal Evidence Audit Assistant", page_icon="⚖️", layout="wide")

db_path = get_data_dir() / "sc_catalog.duckdb"
reports_dir = PROJECT_ROOT / "reports"
manifest_path = PROJECT_ROOT / "golden_dataset" / "golden_test_v1.manifest.json"


@st.cache_resource(show_spinner="Loading Supreme Court judgment index & SQLite memory...")
def load_backend() -> tuple[LegalAuditChatEngine, SQLiteThreadStore, TokenBucketRateLimiter, int]:
    if not db_path.exists():
        raise FileNotFoundError("sc_catalog.duckdb not found. Run: python -m audit_swarm.bulk_catalog")
    docs = load_catalog_docs(db_path, max_docs=10_000)
    retriever = HybridRetriever(docs, dense_dims=128)
    store = SQLiteThreadStore()
    limiter = TokenBucketRateLimiter(rate_per_minute=12.0, burst_capacity=5.0)
    return LegalAuditChatEngine(retriever), store, limiter, len(docs)


try:
    engine, thread_store, rate_limiter, total_indexed = load_backend()
except Exception as exc:
    st.error(str(exc))
    st.stop()


def _ensure_active_thread(persona_default: str = "Client (Plain Language)") -> str:
    threads = thread_store.list_threads()
    if not threads:
        tid = thread_store.create_thread(title="New Audit Thread", persona=persona_default)
        st.session_state["active_thread_id"] = tid
        return tid
    active = st.session_state.get("active_thread_id")
    valid_ids = [t["thread_id"] for t in threads]
    if active not in valid_ids:
        active = valid_ids[0]
        st.session_state["active_thread_id"] = active
    return active


active_tid = _ensure_active_thread()

# ---------------- SIDEBAR: PERSISTENT THREADS + SETTINGS ----------------
with st.sidebar:
    st.header("🧵 Conversation Threads")
    if st.button("➕ New Thread", use_container_width=True):
        new_tid = thread_store.create_thread(title="New Audit Thread")
        st.session_state["active_thread_id"] = new_tid
        st.rerun()

    threads = thread_store.list_threads()
    tid_options = [t["thread_id"] for t in threads]
    tid_labels = {
        t["thread_id"]: f"{t['title']} ({t['message_count']} msgs)"
        for t in threads
    }
    selected_tid = st.selectbox(
        "Switch Saved Thread",
        options=tid_options,
        index=tid_options.index(active_tid),
        format_func=lambda tid: tid_labels.get(tid, tid),
    )
    if selected_tid != active_tid:
        st.session_state["active_thread_id"] = selected_tid
        st.rerun()

    active_thread = next((t for t in threads if t["thread_id"] == active_tid), None)
    with st.expander("Manage Current Thread"):
        new_name = st.text_input("Rename thread", value=active_thread["title"] if active_thread else "")
        col_r, col_d = st.columns(2)
        with col_r:
            if st.button("Save Name", use_container_width=True):
                thread_store.rename_thread(active_tid, new_name)
                st.rerun()
        with col_d:
            if st.button("Delete", type="secondary", use_container_width=True):
                thread_store.delete_thread(active_tid)
                st.session_state.pop("active_thread_id", None)
                st.rerun()

    st.divider()
    st.header("Audit Settings")
    persona = st.radio(
        "Answer Style",
        ["Client (Plain Language)", "Lawyer (Audit & Citations)"],
        index=0,
    )
    use_date = st.checkbox("Specify offence / FIR date", value=False)
    offence_date = st.date_input("Offence Date") if use_date else None
    use_live_news = st.checkbox("Include live news (Tavily)", value=True)
    uploaded = st.file_uploader("Upload FIR / Statement / Accounts (PDF, CSV, TXT)", type=["txt", "pdf", "csv"])
    uploaded_text = ""
    if uploaded is not None:
        safe_up = process_uploaded_file(uploaded.name, uploaded.read())
        if not safe_up.ok:
            st.error(f"🛡️ Upload Blocked: {safe_up.error}")
        else:
            uploaded_text = safe_up.text
            st.success(f"Loaded `{uploaded.name}` ({safe_up.file_type}, {safe_up.pages_or_rows} pages/rows, {len(uploaded_text):,} chars)")
            if safe_up.redactions:
                st.warning(f"Redacted PII/Financials: {', '.join(safe_up.redactions)}")
            for w in safe_up.warnings:
                st.warning(w)

    st.divider()
    st.caption(f"Active Thread ID: `{active_tid}` • Stored in SQLite (WAL).")
    st.caption("Built on 10.14M indexed Indian court judgments (SC 1950–2026 + HC 2020–2026).")


# ---------------- MAIN WORKSPACE ----------------
st.title("⚖️ Legal Evidence Audit Assistant")
st.caption("Persistent multi-thread legal research & evidence auditor (IPC ↔ BNS, hybrid search, live Tavily news, LangGraph SqliteSaver).")

tab_chat, tab_diag = st.tabs(["💬 Legal Assistant Chat", "📊 System Diagnostics & Evals"])

with tab_chat:
    persisted_msgs = thread_store.get_messages(active_tid)

    if not persisted_msgs:
        with st.chat_message("assistant"):
            st.markdown(
                f"Hi! I'm your **Legal Evidence Audit Assistant** (thread `{active_tid}` saved persistently in SQLite; "
                f"indexed over **{total_indexed:,}** recent Supreme Court judgments).\n\n"
                "**Try asking:**\n"
                "- *\"An FIR for laptop theft was filed on 2024-08-15 with CCTV on a USB drive and no certificate. What do I need?\"*\n"
                "- *\"What about Section 63 for that same USB drive?\"* (tests multi-turn thread memory!)\n"
                "- *\"What are the latest SEBI corporate governance updates?\"*"
            )

    for msg in persisted_msgs:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            meta = msg.get("meta")
            if meta:
                with st.expander(
                    f"🔍 Audit Trace • Regime: {meta.get('regime')} • {meta.get('latency_ms')} ms • Model: {meta.get('model_used')}"
                ):
                    st.write(f"**Thread ID:** `{active_tid}`")
                    st.write(f"**Offence Date Used:** `{meta.get('offence_date_used') or 'Not specified'}`")
                    st.write(f"**Electronic Evidence Cert Rule:** `{meta.get('elec_cert_required')}`")
                    if meta.get("graph_trace"):
                        st.write(f"**LangGraph Execution Trace:** `{' → '.join(meta['graph_trace'])}`")
                    if meta.get("pii_redactions"):
                        st.warning(f"PII redacted before LLM call: {', '.join(meta['pii_redactions'])}")
                    if meta.get("doc_sha256"):
                        st.code(f"Uploaded Doc SHA-256: {meta['doc_sha256']}", language="text")
                    if meta.get("citations"):
                        st.markdown("**Retrieved Supreme Court Precedents (Hybrid BM25 + Dense + RRF + Reranked):**")
                        for c in meta["citations"]:
                            st.markdown(f"- `#{c['rank']}` (`score={c['score']}`, `{c['decision_date']}`): {c['snippet'][:220]}...")
                    if meta.get("news_items"):
                        st.markdown("**Live Regulatory News (Tavily):**")
                        for item in meta["news_items"]:
                            if item.get("url"):
                                st.markdown(f"- **[{item['title']}]({item['url']})** ({item['published_date']})")
                            else:
                                st.markdown(f"- **{item['title']}**")
                    if meta.get("span_checks"):
                        st.markdown("**Uploaded Document Quote Verification:**")
                        st.json(meta["span_checks"])

    user_prompt = st.chat_input("Ask a legal question, follow up on this thread, or upload a PDF/CSV on the left...")
    if user_prompt:
        rl = rate_limiter.check(active_tid)
        if not rl.allowed:
            st.warning(f"⏳ Rate limit reached. Please retry in **{rl.retry_after_seconds}s**.")
            st.stop()
        # Auto-title thread from its first user message
        if not persisted_msgs and active_thread and active_thread["title"] == "New Audit Thread":
            thread_store.rename_thread(active_tid, user_prompt[:50].strip())

        recent_history = thread_store.get_recent_context(active_tid, limit=6)
        thread_store.append_message(active_tid, "user", user_prompt)

        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Running LangGraph (SqliteSaver), guardrails, hybrid retrieval & drafting answer..."):
                res = engine.answer(
                    user_query=user_prompt,
                    persona=persona,
                    offence_date=offence_date,
                    uploaded_doc_text=uploaded_text,
                    use_live_news=use_live_news,
                    thread_id=active_tid,
                    conversation_history=recent_history,
                )
            if res.blocked:
                st.error(res.answer)
                meta_obj = {
                    "regime": "BLOCKED",
                    "elec_cert_required": None,
                    "offence_date_used": None,
                    "graph_trace": res.graph_trace,
                    "latency_ms": res.latency_ms,
                    "model_used": "guardrail",
                }
            else:
                st.markdown(res.answer)
                meta_obj = {
                    "regime": res.regime,
                    "elec_cert_required": res.elec_cert_required,
                    "offence_date_used": res.offence_date_used,
                    "citations": res.citations,
                    "news_items": res.news_items,
                    "pii_redactions": res.pii_redactions,
                    "doc_sha256": res.doc_sha256,
                    "span_checks": res.span_checks,
                    "latency_ms": res.latency_ms,
                    "model_used": res.model_used,
                    "graph_trace": res.graph_trace,
                }
        thread_store.append_message(active_tid, "assistant", res.answer, meta=meta_obj)
        st.rerun()

with tab_diag:
    st.subheader("Live LLMOps Telemetry (SQLite + LangSmith Ready)")
    tel = engine.telemetry.get_summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Turns", tel["total_turns"])
    c2.metric("Blocked Turns", tel["blocked_turns"])
    c3.metric("Total Tokens", f"{tel['sum_total_tokens']:,}")
    c4.metric("Est. LLM Cost (USD)", f"${tel['total_est_cost_usd']:.5f}")
    if tel["recent_events"]:
        st.dataframe(tel["recent_events"], use_container_width=True)
    st.divider()
    st.subheader("Backend Evaluation & Audit Reports")
    for title, fname in [
        ("3-Layer Evaluation (RAG | Tools | End-to-End Agent)", "three_layer_eval_report.md"),
        ("Honest Unseen-Data Evaluation (Post-Audit)", "unseen_eval_report.md"),
        ("Hybrid Retrieval Benchmark (10,000 SC Judgments)", "hybrid_eval_report.md"),
        ("Chunk-Size & Strategy Benchmark", "chunking_eval_report.md"),
        ("20,000-Row Stress & Latency Benchmark", "stress_eval_20k.md"),
        ("DeepEval-Compatible Quality Report", "deepeval_report.md"),
    ]:
        p = reports_dir / fname
        if p.exists():
            with st.expander(title, expanded=(fname == "unseen_eval_report.md")):
                st.markdown(p.read_text(encoding="utf-8"))
    if manifest_path.exists():
        with st.expander("Locked Golden Dataset Manifest"):
            st.json(json.loads(manifest_path.read_text(encoding="utf-8")))
