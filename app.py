"""
Legal Evidence Audit Assistant — Clean ChatGPT-Style Streamlit Interface.
Backed by persistent SQLite multi-thread memory (LangGraph SqliteSaver + SQLiteThreadStore),
hybrid retrieval, default-deny guardrails, upload safety, and live Tavily corporate news.
"""

import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from audit_swarm.config import get_data_dir, load_dotenv

load_dotenv()

from audit_swarm.chat_engine import LegalAuditChatEngine
from audit_swarm.eval_hybrid import load_catalog_docs
from audit_swarm.file_safety import process_uploaded_file
from audit_swarm.hybrid_retrieval import HybridRetriever
from audit_swarm.rate_limiter import TokenBucketRateLimiter
from audit_swarm.thread_store import SQLiteThreadStore

st.set_page_config(
    page_title="Legal Support AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle ChatGPT-style polish for sidebar buttons & spacing
st.markdown(
    """
    <style>
    section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] { gap: 0.35rem; }
    section[data-testid="stSidebar"] button { text-align: left !important; justify-content: flex-start !important; border-radius: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)

db_path = get_data_dir() / "sc_catalog.duckdb"


@st.cache_resource(show_spinner="Loading legal research assistant...")
def load_backend() -> tuple[LegalAuditChatEngine, SQLiteThreadStore, TokenBucketRateLimiter, int]:
    if not db_path.exists():
        raise FileNotFoundError("Catalog database not found. Run: python -m audit_swarm.bulk_catalog")
    docs = load_catalog_docs(db_path, max_docs=10_000)
    retriever = HybridRetriever(docs, dense_dims=128)
    store = SQLiteThreadStore()
    limiter = TokenBucketRateLimiter(rate_per_minute=12.0, burst_capacity=5.0)
    return LegalAuditChatEngine(retriever), store, limiter, len(docs)


try:
    engine, thread_store, rate_limiter, _total_indexed = load_backend()
except Exception as exc:
    st.error(str(exc))
    st.stop()


def _ensure_active_thread() -> str:
    threads = thread_store.list_threads()
    if not threads:
        tid = thread_store.create_thread(title="New chat")
        st.session_state["active_thread_id"] = tid
        return tid
    active = st.session_state.get("active_thread_id")
    valid_ids = [t["thread_id"] for t in threads]
    if active not in valid_ids:
        active = valid_ids[0]
        st.session_state["active_thread_id"] = active
    return active


active_tid = _ensure_active_thread()

# ---------------- SIDEBAR: CHATGPT-STYLE THREADS ----------------
with st.sidebar:
    st.markdown("### ⚖️ Legal Support AI")
    if st.button("➕ New chat", use_container_width=True, type="primary"):
        new_tid = thread_store.create_thread(title="New chat")
        st.session_state["active_thread_id"] = new_tid
        st.rerun()

    st.markdown("##### Chats")
    threads = thread_store.list_threads()
    for t in threads:
        tid = t["thread_id"]
        is_active = tid == active_tid
        raw_title = (t["title"] or "New chat").strip()
        short_title = (raw_title[:24] + "…") if len(raw_title) > 25 else raw_title
        label = f"{'▸ ' if is_active else '💬 '}{short_title}"
        col_btn, col_del = st.columns([0.82, 0.18])
        with col_btn:
            if st.button(
                label,
                key=f"open_{tid}",
                use_container_width=True,
                type="secondary",
                help=raw_title,
            ):
                if not is_active:
                    st.session_state["active_thread_id"] = tid
                    st.rerun()
        with col_del:
            if st.button("🗑️", key=f"del_{tid}", help="Delete chat"):
                thread_store.delete_thread(tid)
                if is_active:
                    st.session_state.pop("active_thread_id", None)
                st.rerun()

    active_thread = next((t for t in threads if t["thread_id"] == active_tid), None)
    with st.expander("✏️ Rename current chat"):
        new_name = st.text_input(
            "Title",
            value=active_thread["title"] if active_thread else "",
            label_visibility="collapsed",
        )
        if st.button("Save", use_container_width=True):
            thread_store.rename_thread(active_tid, new_name)
            st.rerun()

    st.divider()
    with st.expander("⚙️ Settings", expanded=False):
        persona = st.radio(
            "Response Style",
            ["Client (Plain Language)", "Lawyer (Audit & Citations)"],
            index=0,
        )
        use_date = st.checkbox("Set offence / incident date", value=False)
        offence_date = st.date_input("Offence Date") if use_date else None
        use_live_news = st.checkbox("Include live regulatory news", value=True)

    uploaded = st.file_uploader(
        "📎 Attach FIR / PDF / CSV",
        type=["txt", "pdf", "csv"],
        help="Max 10 MB, 50 PDF pages. Sensitive financial & personal IDs are masked automatically.",
    )
    uploaded_text = ""
    if uploaded is not None:
        safe_up = process_uploaded_file(uploaded.name, uploaded.read())
        if not safe_up.ok:
            st.error(f"Upload blocked: {safe_up.error}")
        else:
            uploaded_text = safe_up.text
            st.caption(f"Attached `{uploaded.name}` ({safe_up.pages_or_rows} pages/rows)")
            if safe_up.redactions:
                st.caption(f"Masked: {', '.join(safe_up.redactions)}")
            for w in safe_up.warnings:
                st.caption(f"⚠️ {w}")

# ---------------- MAIN CHAT INTERFACE ----------------
st.markdown("## ⚖️ Legal Support AI")
st.caption("Indian legal research, FIR & evidence auditing (IPC/CrPC/IEA ↔ BNS/BNSS/BSA), and live corporate updates.")

persisted_msgs = thread_store.get_messages(active_tid)

if not persisted_msgs:
    with st.chat_message("assistant", avatar="⚖️"):
        st.markdown(
            "How can I help with your legal research or document today?\n\n"
            "- *\"An FIR for laptop theft was filed on 2024-08-15 with CCTV on a USB drive and no certificate. What do I need?\"*\n"
            "- *\"Compare IPC 379 vs BNS 303(2) for an offence committed on 2024-06-20.\"*\n"
            "- *\"What are the latest SEBI corporate governance updates?\"*"
        )

for msg in persisted_msgs:
    avatar = "⚖️" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        meta = msg.get("meta")
        if meta and msg["role"] == "assistant" and meta.get("regime") != "BLOCKED":
            has_sources = bool(meta.get("citations") or meta.get("news_items") or meta.get("elec_cert_required"))
            if has_sources:
                with st.expander("📎 Sources & Law Applied"):
                    if meta.get("offence_date_used"):
                        st.write(f"**Offence date:** `{meta['offence_date_used']}`")
                    if meta.get("regime") and meta.get("regime") != "UNKNOWN_OFFENCE_DATE":
                        st.write(f"**Applicable regime:** `{meta['regime']}`")
                    if meta.get("elec_cert_required") and meta.get("regime") != "UNKNOWN_OFFENCE_DATE":
                        st.write(f"**Electronic evidence certificate:** `{meta['elec_cert_required']}`")
                    if meta.get("pii_redactions"):
                        st.caption(f"Masked before processing: {', '.join(meta['pii_redactions'])}")
                    if meta.get("citations"):
                        st.markdown("**Supreme Court References:**")
                        for c in meta["citations"]:
                            st.markdown(f"- `{c.get('decision_date') or ''}` — {c['snippet'][:200]}…")
                    if meta.get("news_items"):
                        st.markdown("**Recent Regulatory Updates:**")
                        for item in meta["news_items"]:
                            if item.get("url"):
                                st.markdown(f"- [{item['title']}]({item['url']}) ({item['published_date']})")
                            else:
                                st.markdown(f"- {item['title']}")

user_prompt = st.chat_input("Message Legal Support AI...")
if user_prompt:
    rl = rate_limiter.check(active_tid)
    if not rl.allowed:
        st.warning(f"Please wait **{rl.retry_after_seconds}s** before sending another message.")
        st.stop()

    if not persisted_msgs and active_thread and active_thread["title"] in ("New chat", "New Audit Thread"):
        thread_store.rename_thread(active_tid, user_prompt[:48].strip())

    recent_history = thread_store.get_recent_context(active_tid, limit=6)
    thread_store.append_message(active_tid, "user", user_prompt)

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar="⚖️"):
        token_stream, stream_meta = engine.stream_answer(
            user_query=user_prompt,
            persona=persona,
            offence_date=offence_date,
            uploaded_doc_text=uploaded_text,
            use_live_news=use_live_news,
            thread_id=active_tid,
            conversation_history=recent_history,
        )
        full_answer = st.write_stream(token_stream)
        if not isinstance(full_answer, str):
            full_answer = stream_meta.get("full_text", "")
        if stream_meta.get("blocked"):
            meta_obj = {"regime": "BLOCKED"}
        else:
            meta_obj = {
                "regime": stream_meta.get("regime"),
                "elec_cert_required": stream_meta.get("elec_cert_required"),
                "offence_date_used": stream_meta.get("offence_date_used"),
                "citations": stream_meta.get("citations", []),
                "news_items": stream_meta.get("news_items", []),
                "pii_redactions": stream_meta.get("pii_redactions", []),
                "ttft_ms": stream_meta.get("ttft_ms", 0.0),
                "latency_ms": stream_meta.get("latency_ms", 0.0),
            }
    thread_store.append_message(active_tid, "assistant", full_answer, meta=meta_obj)
    st.rerun()
