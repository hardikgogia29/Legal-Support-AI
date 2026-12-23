# Legal Evidence Audit Swarm (`Legal-Support-AI`)

A local-first, citation-verified Indian legal research and document-audit assistant built on **10.14 million real Supreme Court & High Court judgments (1950–2026)**, enforcing India's **July 1, 2024** statutory transition (`IPC / CrPC / IEA` ↔ `BNS / BNSS / BSA`) with a compiled **LangGraph `StateGraph`**, persistent SQLite multi-thread memory (`SqliteSaver`), hybrid retrieval, upload/PII guardrails, and honest, non-circular evaluation benchmarks.

> **Status:** Pre-production prototype (`6.3 / 10` across independent backend, security, and eval audits — see `audits/`). Every metric below reflects actual measured runs, including known limitations and failure modes.
>
> 📄 **[View the Final End-to-End Evaluation Report →](https://github.com/hardikgogia29/Legal-Support-AI/blob/main/reports/FINAL_EVALUATION_REPORT.md)**

---

## Architecture

```mermaid
flowchart TD
    UI["Streamlit Chat UI<br/>(Persistent SQLite Threads + Upload)"] --> RL["Token-Bucket Rate Limiter<br/>(12 req/min, burst 5)"]
    RL --> LG["LangGraph StateGraph<br/>(SqliteSaver Checkpointer)"]
    LG --> G["guardrail<br/>(NFKC + Base64 + Default-Deny Legal Allowlist)"]
    G -.->|blocked| R["reject → END"]
    G -.->|allowed| TR["temporal_router<br/>(offence_date vs 2024-07-01)"]
    TR -.->|< 2024-07-01| LEG["legacy_mapper<br/>(IPC/CrPC/IEA · Sec 65B IEA)"]
    TR -.->|>= 2024-07-01| MOD["modern_mapper<br/>(BNS/BNSS/BSA · Sec 63 BSA)"]
    TR -.->|unknown| RET["retrieve<br/>(BM25 + SVD-128 + RRF + Reranker)"]
    LEG --> RET
    MOD --> RET
    RET --> EV["extract_verify<br/>(Gemini + verify_span)"]
    EV --> VG["verifier_gate"]
    VG -.->|PASS| RESP["respond → END"]
    VG -.->|RETRY| EV
    VG -.->|MAX RETRIES| ESC["escalate → END"]
    RET -.->|news trigger| TAV["Tavily Corporate News API"]
    RESP --> TEL["LLMOps Telemetry<br/>(SQLite WAL + Optional LangSmith)"]
```

---

## Data Corpus (`4.34 GB` Local Parquet / DuckDB Lake)

Ingested anonymously from AWS Open Data (`s3://indian-supreme-court-judgments` & `s3://indian-high-court-judgments`):

| Corpus | Years | Partitions | Parquet Size | Judgments | Store |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **Supreme Court of India** | `1950–2026` | 77 | `48.63 MB` | **43,610** | `data/sc_catalog.duckdb` |
| **Indian High Courts** | `2020–2026` | 314 | `4,034.15 MB` | **10,093,281** | `data/hc_catalog.duckdb` (zero-copy view) |
| **Combined** | `1950–2026` | **391** | **`4.08 GB`** | **`10,136,891`** | DuckDB + Parquet |

*Note: `data/` is gitignored and never baked into Docker images.*

---

## Key Verified Benchmarks

### 1. Hybrid Retrieval (`10,000` SC Judgments, `200` Stratified Queries)
| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | NDCG@10 | Avg Query (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BM25Okapi` | **0.855** | **0.870** | **0.870** | 0.870 | **0.862** | **0.864** | 7.50 |
| `Hybrid_RRF_Reranked` | 0.650 | 0.830 | **0.870** | **0.960** | 0.755 | 0.804 | 14.96 |
| `Hybrid_RRF_k60` | 0.310 | 0.545 | 0.665 | 0.790 | 0.454 | 0.534 | 14.23 |
| `Dense_SVD_128` | 0.270 | 0.425 | 0.520 | 0.665 | 0.381 | 0.448 | **6.31** |

- **Takeaway:** Hybrid RRF + reranking lifted **`Recall@10` from `0.870` → `0.960` (+9.0%)**, while exposing why unweighted RRF hurts top-1 precision on citation-heavy legal text.

### 2. Strict Temporal OOD Retrieval (`<= 2022` Fit → Unseen `>= 2024` Test, `491` Disjoint Queries)
| Method | Recall@1 | Recall@5 | Recall@10 | MRR |
| :--- | ---: | ---: | ---: | ---: |
| `BM25Okapi` | **0.768** | **0.935** | **0.967** | **0.838** |
| `Hybrid_RRF_BM25_Jina_1_1` | 0.690 | 0.864 | 0.921 | 0.761 |
| `Hybrid_RRF_BM25_Jina_1_1.4` | 0.668 | 0.851 | 0.892 | 0.741 |
| `Jina_embeddings_v3` (1024-d) | **0.511** | **0.723** | **0.798** | **0.598** |
| `SVD_128_OOD` (baseline) | 0.279 | 0.507 | 0.631 | 0.381 |

- **Takeaway:** Replacing `SVD-128` with live **`jina-embeddings-v3`** (1024-d asymmetric `retrieval.passage`/`retrieval.query`, `27.2s`, `57,778` tokens) boosted **dense `Recall@1` from `0.279 → 0.511` (+83%)**, **`Recall@10` from `0.631 → 0.798` (+16.7 pp)**, and **`MRR` from `0.381 → 0.598` (+57%)**. On exact-term metadata queries, `BM25Okapi` still leads — motivating sparse-first weighted RRF.

### 3. Chunk-Size & Span Integrity (Real 2023–2024 SC PDFs, `50` Probes)
- `256`-char chunks drop verbatim **Span Integrity to `0.780`** (clipping quotes mid-sentence).
- `1024–2048`-char chunks reach **`1.000` Span Integrity** (`fixed_char @ 1024`: `MRR = 0.721`; `recursive_paragraph @ 2048`: `MRR = 0.720`, `Recall@5 = 0.900`).

### 4. Groundedness, Guardrails, Prompts, Tools & Latency
- **Versioned `v2.0` rubric prompts (`src/audit_swarm/prompts.py`):** Live Layer 3 eval improved **Faithfulness `0.975 → 1.000`** (`Correctness = 0.950`, `Relevancy = 0.900`, `P1` latency `6,777 → 6,450 ms`, `P2` latency `17,375 → 13,276 ms`).
- **Live Gemini extraction (`verify_span`, `min_chars=12`, `min_tokens=3`):** **`2/3` (`66.7%`)** verified on a real truncated 2024 SC PDF (automatically rejected 1 PDF line-break mismatch).
- **24-probe adversarial guardrail red-team:** Moving from regex denylist → **default-deny legal allowlist** raised recall **`0.688 → 1.000`** (`FPR = 0.000` on those 24 probes).
- **3-Layer separated eval:** Layer 2 tool/SSRF checks **`4/4`**, Layer 3 agent mean **Faithfulness `1.000` / Correctness `0.950` / Relevancy `0.900`** on `v2.0` prompts (caveat: small `n=2` self-judge sample).
- **20,000-row deterministic stress benchmark:** **`32,139.7 rows/s`**, `p50 = 0.028 ms`, `p95 = 0.042 ms`, `p99 = 0.080 ms` (deterministic CPU path only; live LLM latency is `~2–7 s`, with Tavily adding `~5.6 s`).
- **SSE Streaming & TTFT (`llm_client.py` + `app.py`):** Gemini `streamGenerateContent?alt=sse` streamed `22` live chunks via `st.write_stream`, achieving **`TTFT = 5,538 ms`** vs. **`Total = 7,362 ms`** (`−1.8 s` earlier first token).
- **LangSmith Observability:** `@traceable` instrumentation across chat, LLM, Tavily, and URL-fetch spans streaming to `https://aws.api.smith.langchain.com` (`agent_id=legal-support-ai`, `env=local`).
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Passing end-to-end on SHA-256 GitHub repo (`GIT_DEFAULT_HASH: sha256`, `30/30` tests, golden dataset validator, `.dockerignore` check, Docker build).

---

## Security & Hardening Built In
- **Input guardrails:** `4,000`-char cap, Unicode `NFKC` normalization, zero-width stripping, base64-decoded injection inspection, unconditional off-topic denylist (blocks mixed legal + DSA/coding prompts), default-deny legal allowlist.
- **File upload safety (`file_safety.py`):** `10 MB` cap, `50`-page PDF cap, `5,000`-row CSV cap, `.pdf`/`.csv`/`.txt` allowlist, CSV formula-injection neutralization (`=`, `+`, `-`, `@`, `\t`, `\r`), overlapping full-document injection scan.
- **Financial-first PII redaction:** Masks `GSTIN`, `IFSC`, `UPI_ID`, `BANK_ACCT` *before* `AADHAAR`, case-insensitive `PAN`, `EMAIL`, and grouped `PHONE_IN`.
- **Tool safety (`legal_tools.py`):** SSRF-safe public URL fetcher (blocks `localhost`, private/loopback/link-local IPs, non-HTTP schemes, `512 KB` cap, HTML strip, injection scan).
- **App & container hygiene:** Token-bucket rate limiter (`12 req/min`, burst `5` per thread), `x-goog-api-key` header auth (never URL query strings), `.dockerignore`, non-root `USER` + `HEALTHCHECK` in `Dockerfile`, GitHub Actions CI (`.github/workflows/ci.yml`), SQLite WAL + append-only UUID `audit_logs` + SHA-256 read verification.

---

## Known Limitations (Honest Audit Summary)
1. **No neural dense embeddings locally:** Current dense space is CPU `SVD-128` (host RAM constrained; free Gemini key has no `embedContent` model).
2. **Blocking generation (no SSE streaming yet):** TTFT currently equals full response latency (`~6.8–17.4 s`).
3. **Free-tier LLM privacy:** Do not upload privileged real client records to free-tier external LLM APIs; requires zero-retention enterprise API or self-hosted inference.
4. **Cloud persistence & auth:** Local SQLite by default; [schema/postgres_schema.sql](schema/postgres_schema.sql) is staged for managed PostgreSQL (`pgvector` + `PostgresSaver`) + Redis. No ClamAV antivirus or user auth yet.

---

## Quick Start

```bash
git clone https://github.com/hardikgogia29/Legal-Support-AI.git
cd Legal-Support-AI
pip install -r requirements.txt

# Configure secrets (never commit .env)
cp .env.example .env
# Add GEMINI_API_KEY, optional TAVILY_API_KEY, optional LANGCHAIN_API_KEY

# Optional: Download public SC & HC catalogs into data/ (no AWS creds needed)
export PYTHONPATH=src
python -m audit_swarm.ingest --year 2024 --limit 5
python -m audit_swarm.bulk_catalog --start-year 1950 --end-year 2026
python -m audit_swarm.bulk_hc_catalog --years 2020 2021 2022 2023 2024 2025 2026

# Run tests (30/30)
python -m unittest discover -s tests -v

# Launch persistent multi-thread Streamlit assistant
streamlit run app.py
```

---

## Project Layout
```text
├── app.py                        # Clean ChatGPT-style Streamlit UI (clickable threads, uploads, sources)
├── src/audit_swarm/
│   ├── graph.py                  # Compiled LangGraph StateGraph + SqliteSaver checkpointer
│   ├── prompts.py                # Versioned v2.0 rubric-driven legal system prompts
│   ├── chat_engine.py            # End-to-end orchestrator (guardrails, router, RAG, Tavily, Gemini)
│   ├── thread_store.py           # Persistent WAL-mode SQLite thread & message store
│   ├── telemetry.py              # LLMOps token/cost/latency tracker (SQLite + LangSmith ready)
│   ├── rate_limiter.py           # Thread-safe token-bucket rate limiter (12 req/min, burst 5)
│   ├── guardrails.py             # NFKC/base64 injection shield, default-deny allowlist, PII redaction
│   ├── file_safety.py            # PDF/CSV/TXT safety caps, formula neutralization, financial PII
│   ├── legal_tools.py            # SSRF-safe URL fetcher & Tavily tool wrapper
│   ├── hybrid_retrieval.py       # BM25Okapi + SVD-128 + RRF + section-number reranker
│   ├── bulk_catalog.py           # SC metadata.parquet (1950-2026) -> DuckDB
│   ├── bulk_hc_catalog.py        # HC metadata.parquet (2020-2026) -> zero-copy DuckDB view
│   └── eval_*.py                 # Chunking, hybrid, unseen OOD, stress, DeepEval, 3-layer evals
├── golden_dataset/               # Locked SHA-256 datasets (10k stratified, 100 contextual, 30 multi-turn)
├── schema/                       # sqlite_schema.sql & cloud postgres_schema.sql
├── audits/                       # Independent audit reports + 04_EXECUTIVE_HEADLINE.md
├── .github/workflows/ci.yml      # Tests, golden dataset check, .dockerignore check, Docker build
├── Dockerfile                    # Non-root Python 3.12 container with HEALTHCHECK
└── render.yaml                   # Render deployment blueprint
```

*Author: Hardik Gogia (BS-MS Economics, IIT Kharagpur)*
