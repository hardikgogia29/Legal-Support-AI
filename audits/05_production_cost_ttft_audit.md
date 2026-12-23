# 05 — Production Readiness, Latency, TTFT & Unit-Economics Audit

**Repository:** `legal-evidence-audit-swarm`  
**Audit Scope:** `src/audit_swarm/llm_client.py`, `src/audit_swarm/chat_engine.py`, `src/audit_swarm/news_adapter.py`, `src/audit_swarm/legal_tools.py`, `src/audit_swarm/thread_store.py`, `src/audit_swarm/graph.py`, `app.py`, `src/audit_swarm/config.py`, `reports/three_layer_eval_report.json`, `reports/deepeval_report.json`, `reports/stress_eval_20k.json`.  
**Verdict:** **NOT production-ready for multi-user or privileged legal workloads.** The deterministic core is fast (`0.028 ms` p50), but the live serving path has **blocking non-streaming generation (`TTFT == full latency`)**, **serial external I/O**, **no HTTP connection pooling or circuit breakers**, **SQLite concurrency hazards**, **zero token/cost telemetry**, and **no CI/CD or load/chaos test coverage**.

---

## 1. Streaming & Time-to-First-Token (TTFT)

### Verified Current Behavior
* **`src/audit_swarm/llm_client.py:68-76`**: Calls the non-streaming REST endpoint:
  ```python
  url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
  resp = requests.post(url, ..., json=payload, timeout=25)
  ```
  It waits for the entire JSON payload before returning a single character. It also uses bare `requests.post(...)` with no `requests.Session()` keep-alive pool, paying full TCP + TLS handshake overhead on every turn.
* **`app.py:194-215, 230`**: Wraps the synchronous `engine.answer(...)` call in `st.spinner(...)`, renders `st.markdown(res.answer)` only after completion, and then forces a full page `st.rerun()`.
* **Measured Impact (`reports/three_layer_eval_report.json`):**
  * **Without live news (`AGENT_P1_TRANSITIONAL`):** **TTFT = `6,777.1 ms` (~6.8 s)**
  * **With live news (`AGENT_P2_SEBI_NEWS`):** **TTFT = `17,374.8 ms` (~17.4 s)**
* **Worst-Case Hanging Tail (Verified from code):** `llm_client.py:14-18, 67-106` loops over **3 models** (`gemini-flash-lite-latest`, `gemini-3.5-flash`, `gemini-3-flash-preview`) with `max_retries=1` (2 attempts/model) × `timeout=25s` + `0.5s` backoff between retries = **`~151.5 s` worst-case LLM block**. Combined with Tavily `timeout=20s` (`news_adapter.py:44`), a single user turn can hang a Streamlit worker thread for **`~171.5 s`** before returning the deterministic fallback.

### Exact Fix Required
1. **Add `stream_text(...)` to `GeminiClient`** calling:
   ```
   POST https://generativelanguage.googleapis.com/v1beta/models/{model_name}:streamGenerateContent?alt=sse
   ```
   using a shared `requests.Session()` (or `httpx.AsyncClient` for FastAPI/async workers) with `stream=True`, separate `(connect_timeout=3.0, read_timeout=15.0)`, and iterating `resp.iter_lines()` to parse `data: {...}` SSE chunks and yield `candidates[0].content.parts[0].text` immediately.
2. **Capture `usageMetadata`** from the final SSE chunk (`promptTokenCount`, `candidatesTokenCount`, `totalTokenCount`) and log/return it in `ChatTurnResult`.
3. **Add `answer_stream(...)` to `LegalAuditChatEngine`** that yields status events / metadata first (regime, citations, news links), streams tokens live, and runs post-stream span verification (`verify_span`) after the final chunk completes.
4. **Update `app.py`** to render with `st.write_stream(...)` inside `with st.chat_message("assistant"):` (or move to FastAPI SSE + lightweight frontend if concurrent load > ~20 users). Remove the unnecessary post-stream `st.rerun()` unless sidebar state (new thread title) actually changed.

**Expected Result *(estimate)*:** Cuts perceived TTFT from **`6.8–17.4 s`** down to **`~0.6–1.5 s`** on non-news turns (after retrieval completes), and streams visible progress badges during Tavily fetches.

---

## 2. Measured End-to-End Latency Breakdown

Every number below is directly measured in the repository's eval reports unless marked *(estimate)*.

| Stage / Component | Source | Measured Latency | Notes |
|---|---|---|---|
| Guardrails (domain + injection + PII) | `stress_eval_20k.json` | **p50 `0.0201 ms`** / p95 `0.0311 ms` / p99 `0.0475 ms` | Negligible CPU cost (32,139 rows/s throughput across 20k rows). |
| Verbatim span verifier | `stress_eval_20k.json` | **p50 `0.0005 ms`** / p95 `0.0008 ms` / p99 `0.0016 ms` | Negligible CPU cost. |
| Temporal statutory router | `stress_eval_20k.json` | **p50 `0.0066 ms`** / p95 `0.0100 ms` / p99 `0.0221 ms` | Negligible CPU cost. |
| Combined deterministic row | `stress_eval_20k.json` | **p50 `0.0281 ms`** / p95 `0.0424 ms` / p99 `0.0796 ms` | DuckDB load `0.1 s`; 20k rows total `0.622 s`. |
| SSRF block checks (`localhost`, non-HTTP) | `three_layer_eval_report.json` | **`0.0 ms`** | Instant policy reject. |
| Public URL fetch (`fetch_legal_url`) | `three_layer_eval_report.json` | **`539.5 ms`** | Capped at 512 KB, 4,000 chars (`legal_tools.py:19, 114`). |
| **Tavily live news search** | `three_layer_eval_report.json` | **`5,625.3 ms` (~5.6 s)** | **Single biggest avoidable blocker.** Runs serially *after* retrieval and *before* Gemini (`chat_engine.py:181-208`). No TTL cache, no retry. |
| **Gemini generation (`gemini-flash-lite-latest`)** | `deepeval_report.json` (n=5) | **`1,544.0 – 5,104.6 ms`** (mean **`3,269.8 ms`**) | Blocking `:generateContent`; TTFT equals total gen time. |
| LLM-as-a-Judge (eval only, not in user path) | `deepeval_report.json` (n=5) | **`1,238.2 – 2,467.1 ms`** (mean **`1,711.3 ms`**) | Offline eval overhead only; do NOT put in live request path. |
| **End-to-End Agent — no news (`AGENT_P1_TRANSITIONAL`)** | `three_layer_eval_report.json` | **`6,777.1 ms` (~6.8 s)** | Includes LangGraph SQLite checkpoint write + hybrid retrieval + Gemini synthesis + cold TLS. |
| **End-to-End Agent — with news (`AGENT_P2_SEBI_NEWS`)** | `three_layer_eval_report.json` | **`17,374.8 ms` (~17.4 s)** | Dominated by serial Tavily (`~5.6 s`) + larger prompt Gemini generation + network variance. |

### Key Structural Waste Observed in Code
* **Double-gated, half-wired LangGraph (`chat_engine.py:134-146`, `graph.py:219-270`):** `LegalAuditChatEngine` calls `build_audit_graph(checkpointer=self.checkpointer)` with `retriever=None, news_adapter=None, llm_client=None`. So `graph.invoke(...)` writes full checkpoint rows (including up to `8,000` chars of `doc_text`!) to SQLite (`langgraph_checkpoints.db`) just to run guardrails and temporal routing, while retrieval and LLM generation execute outside the graph.
* **Serial independent I/O:** Hybrid retrieval (`chat_engine.py:181`) and Tavily search (`chat_engine.py:202`) have zero data dependency on each other but execute sequentially.
* **Unmeasured stages:** Neither `chat_engine.py` nor `three_layer_eval_report.json` logs per-step timing spans (`graph_ms`, `retrieval_ms`, `tavily_ms`, `llm_ttft_ms`, `llm_total_ms`, `verify_ms`).

---

## 3. Token & Cost Unit Economics

### Token Budget per `engine.answer(...)` Turn *(Estimates @ ~4 chars/token)*

| Prompt Component | Exact Code Cap / Source | Approx. Chars | Est. Tokens |
|---|---|---|---|
| System prompt (`sys_prompt` + persona style) | `chat_engine.py:217-245` | ~700 – 830 | **175 – 205** |
| Prompt scaffolding & metadata headers | `chat_engine.py:248-255` | ~320 – 480 | **80 – 120** |
| User question | User input | ~100 – 400 | **25 – 100** |
| 4 Supreme Court precedents | `chat_engine.py:195` (`d.text[:550]` × 4 + headers) | ~2,380 | **~595** |
| 3 Tavily live news snippets *(when triggered)* | `news_adapter.py:78` (`[:280]` + title/date/header × 3) | ~1,230 | **~310** |
| Uploaded case doc excerpt *(optional)* | `chat_engine.py:164, 173` (`[:8000]` + header) | up to ~8,050 | **up to ~2,015** |
| Thread history *(optional, `limit=6`)* | `thread_store.py:165-174` (`[:400]` × 6 + labels) | up to ~2,460 | **up to ~615** |
| **Total Input Tokens / Turn** | | | **~950 (light) / ~1,850 (typical) / ~3,950 (heavy)** |
| **Total Output Tokens / Turn** | Client vs. Lawyer structured response | | **~350 (light) / ~600 (typical) / ~850 (heavy)** |

> **Critical Blind Spot:** `llm_client.py` discards `data["usageMetadata"]` completely. Actual token usage per query is **0% instrumented**.

### Monthly Cost Projections — Paid Gemini Flash-Lite vs. Free Tier *(Estimates)*

> **Pricing Assumption *(verify against live Google AI billing page before budgeting)*:**  
> Illustrative Gemini Flash-Lite paid-tier reference rates of **`$0.10 / 1M input tokens`** and **`$0.40 / 1M output tokens`**.  
> Fallback models in `llm_client.py:16-17` (`gemini-3.5-flash`, `gemini-3-flash-preview`) cost roughly **3×–10× more** than Flash-Lite; if `gemini-flash-lite-latest` degrades, unmonitored fallback spikes unit costs.

#### A. Gemini LLM Token Cost Only

| Traffic Scenario | Per-Query Cost (est.) | 1,000 Queries/mo | 10,000 Queries/mo | 100,000 Queries/mo |
|---|---|---|---|---|
| **Light** (950 in / 350 out) | `$0.000235` | **$0.24** | **$2.35** | **$23.50** |
| **Typical** (1,850 in / 600 out) | `$0.000425` | **$0.43** | **$4.25** | **$42.50** |
| **Heavy w/ 8k doc** (3,950 in / 850 out) | `$0.000735` | **$0.74** | **$7.35** | **$73.50** |

#### B. Hidden Dominant Cost: Tavily Live Search *(Estimate)*
If 30% of queries match `NEWS_TRIGGER_WORDS` (`chat_engine.py:34`) and Tavily basic search costs **`~$0.008/call`** *(reference estimate; free tier covers ~1,000 credits/mo)*:
* **1,000 queries/mo** (300 searches): **~$0.00 – $2.40**
* **10,000 queries/mo** (3,000 searches): **~$16.00 – $24.00** (**~4×–6× the LLM bill!**)
* **100,000 queries/mo** (30,000 searches): **~$240.00** (**~5×–6× the LLM bill!**)

Without a TTL cache (e.g., 15–60 min keyed by normalized query) and tighter trigger gating (right now `"2025"`, `"2026"`, `"latest"`, `"recent"`, `"corporate"` trigger a 5.6 s paid Tavily call), Tavily will dominate both **latency** and **variable cost**.

### Free-Tier Limits & Legal Data-Privacy Risk (Blocker)
* **Rate Limits:** Gemini API Free Tier imposes strict per-minute (RPM) and per-day (RPD) quotas per model/project. Even a modest demo spike or 10 concurrent users will hit `HTTP 429`, triggering `llm_client.py`'s retry/fallback cascade (adding latency and silently jumping to fallback models that may also be rate-limited). At 10k–100k queries/mo, the free tier is **operationally unviable**.
* **Data Privacy & Retention (CRITICAL for Indian Legal Domain):** Under Google's Gemini API Terms, **Free Tier prompts and responses may be used to train/improve Google models and reviewed by human reviewers.** Uploading FIRs, police statements, client facts, or corporate accounts on a free-tier key violates basic attorney-client confidentiality expectations and creates DPDP Act 2023 exposure — even with regex PII redaction (`redact_pii` is best-effort and cannot strip uniquely identifying narrative facts, case numbers, or party relationships). **Paid tier billing ("zero training on customer data") is mandatory before accepting any real user documents.**

---

## 4. Missing Production Testing & Operational Gaps

| Gap | Verified Repo State | Concrete Risk | Required Test / Tooling |
|---|---|---|---|
| **Load & Concurrency Testing** | `eval_stress_20k.py` only benchmarks deterministic CPU regex/verifier functions in-process. Zero HTTP/UI load tests. | Unknown RPS ceiling, Streamlit session memory leaks, event-loop/thread starvation under 10–100 concurrent users. | **Locust or k6** targeting a dedicated API layer (or headless runner) with mocked + canary live LLM/Tavily profiles; report p50/p95/p99 TTFT and error rate. |
| **SQLite Concurrency vs. Postgres** | `thread_store.py:24-36` opens/closes a new SQLite connection per call + runs `MAX(seq)+1` without uniqueness constraints; `graph.py:213` shares a **single `sqlite3.Connection(..., check_same_thread=False)`** across all threads with **no mutex**; ephemeral disk breaks horizontal scaling. | `OperationalError: database is locked`, thread-safety corruption on shared `SqliteSaver` connection, lost state on container redeploy/restart. | Concurrent multi-thread write tests (`ThreadPoolExecutor`, 20+ writers) now; migrate `chat_threads`, `chat_messages`, and LangGraph checkpoints to **Postgres (`PostgresSaver`)** for multi-instance prod. |
| **Streaming / SSE Contract Tests** | No streaming endpoint exists yet. | Partial JSON breaks, dropped final `usageMetadata`, unclosed connections, duplicate UI chunks. | Automated contract tests validating SSE framing (`data:` chunks, `[DONE]`, error mid-stream, timeout abort, disconnect cleanup). |
| **Chaos / Failover Testing** | Zero fault-injection tests for Gemini `429`/`503`/timeout/empty-text or Tavily `5xx`/slow tarpits. | In production, retry loops can hold threads for `~151–171 s` (thundering herd / cascading outage). | Unit + integration chaos tests injecting `503`, `429`, read timeouts, malformed JSON; verify circuit breaker trips in `< 5 s` and deterministic fallback renders cleanly. |
| **CI/CD Workflow** | No `.github/workflows/` directory exists in the repository. | Regressions in guardrails, retrieval precision, or unit tests reach `main`/Docker builds unnoticed. | GitHub Actions workflow running `pytest`, golden dataset eval regression gate, `ruff`/lint, and Docker image build on every PR. |

---

## 5. Top 5 Concrete Fixes Ranked by ROI

| Rank | Fix | Effort | Impact (Latency / Cost / Reliability) |
|---|---|---|---|
| **1** | **Implement SSE streaming (`streamGenerateContent?alt=sse`) + `requests.Session` + `st.write_stream` + log `usageMetadata`.** | Low (1–2 days) | **Highest UX win:** Cuts perceived TTFT from `6.8–17.4 s` to `~0.6–1.5 s`, eliminates per-turn TLS handshakes, and finally measures real token costs. |
| **2** | **Parallelize Tavily & Hybrid Retrieval + add 30-min TTL cache & tighten `NEWS_TRIGGER_WORDS`.** | Low (0.5–1 day) | **Highest Cost & P95 win:** Hides retrieval latency behind Tavily, avoids `5.6 s` + `$0.008` calls on repeat/false-positive queries (e.g., `"2025"`, `"recent"`). |
| **3** | **Add fail-fast timeouts (`connect=3s, read=12s`), per-model circuit breaker, and remove `~151 s` retry storm in `llm_client.py`.** | Low (0.5 day) | **Prevents outage cascades:** Caps worst-case failure latency from `~171 s` down to `< 15 s` and protects worker threads under Gemini `429`/`503`. |
| **4** | **Move off Free Tier to Paid Gemini billing + switch `thread_store.py` & LangGraph checkpointer to Postgres (or add lock + stop storing 8k `doc_text` in SQLite checkpoints).** | Medium (2–4 days) | **Eliminates legal/privacy & data-corruption blockers:** Mandatory for real legal documents and horizontal scaling. |
| **5** | **Add GitHub Actions CI/CD + chaos/failover tests + k6/Locust load harness + per-stage latency spans.** | Medium (2–3 days) | **Locks in production readiness:** Catches regressions, validates timeout/fallback behavior, and establishes real RPS/SLO baselines. |

---

*Prepared from verified source code and benchmark artifacts on disk. Cost figures and external pricing tiers are explicitly labeled estimates based on illustrative reference rates and should be verified against current vendor billing sheets.*
