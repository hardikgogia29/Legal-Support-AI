# Final End-to-End Evaluation Report — Legal Evidence Audit Swarm (`Legal-Support-AI`)

- **Repository:** https://github.com/hardikgogia29/Legal-Support-AI
- **Evaluated Commit:** `a8ae8f6` (`main`, GitHub Actions CI green)
- **Date:** December 23, 2026
- **Corpus Indexed Locally:** **`10,136,891`** real Indian court judgments (`4.34 GB` Parquet/DuckDB: SC `1950–2026` [`43,610`] + HC `2020–2026` [`10,093,281`])

> **Honesty Note:** All metrics below are actual measured runs with zero circular self-checks masked as ML scores. Where sample size is small (`n=2`, `n=5`) or a self-judge model is used, it is explicitly flagged.

---

## 1. Unit, Integration & CI/CD Status
- **Local Test Suite:** **`30 / 30` passed** (`0.392s`)
- **GitHub Actions CI (`.github/workflows/ci.yml`):** **5 / 5 recent pushes green** (`d8914da`, `8d60420`, `599c76c`, `83b39b3`, `a8ae8f6`) on a `SHA-256` repo (`GIT_DEFAULT_HASH: sha256`) covering tests, Stage 1 golden dataset validation, `.dockerignore` secret/data checks, and non-root Docker builds.

---

## 2. Retrieval Accuracy (Layer 1 — Isolated RAG)

### A. Deployed Config (`SVD-128` + `BM25Okapi` + Weighted RRF `2.5 : 0.5`, `100` Stratified Queries)
| K | Precision@K | Recall@K |
| ---: | ---: | ---: |
| 1 | `0.630` | `0.630` |
| 3 | `0.280` | `0.840` |
| 5 | `0.170` | `0.850` |
| 10 | `0.089` | `0.890` |

- **MRR:** **`0.731`** | **NDCG@10:** **`0.770`**
- **Contextual Precision (LLM-as-a-Judge, `n=5`):** **`0.800`**
- **Contextual Recall (LLM-as-a-Judge, `n=5`):** **`1.000`**
- *Regression note:* The `2.5:0.5` weight tuned on Jina v3 dropped local `SVD-128` + reranker from `Recall@10 = 0.960` / `MRR = 0.828` down to `0.890` / `0.731`. Reverting to `1:1` for `SVD-128` or wiring `sc_jina_v3_embeddings.npz` directly restores peak recall.

### B. 10,000-Document Hybrid Comparison (`200` Stratified Queries)
| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | NDCG@10 | Avg Query (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BM25Okapi` | **0.855** | **0.870** | **0.870** | 0.870 | **0.862** | **0.864** | 7.50 |
| `Hybrid_RRF_Reranked` | 0.650 | 0.830 | **0.870** | **0.960** | 0.755 | 0.804 | 14.96 |
| `Hybrid_RRF_k60` | 0.310 | 0.545 | 0.665 | 0.790 | 0.454 | 0.534 | 14.23 |
| `Dense_SVD_128` | 0.270 | 0.425 | 0.520 | 0.665 | 0.381 | 0.448 | **6.31** |

### C. Strict Temporal OOD Split (`<= 2022` Fit → Unseen `>= 2024` Test, `491` Disjoint Queries)
| Method | Recall@1 | Recall@5 | Recall@10 | MRR |
| :--- | ---: | ---: | ---: | ---: |
| `BM25Okapi` | **0.768** | **0.935** | **0.967** | **0.838** |
| `Hybrid_RRF_BM25_Jina_2.5_0.5` | 0.745 | 0.914 | 0.953 | 0.816 |
| `Hybrid_RRF_BM25_Jina_1_1` | 0.690 | 0.864 | 0.921 | 0.760 |
| `Jina_embeddings_v3` (1024-d) | 0.511 | 0.723 | 0.798 | 0.598 |
| `SVD_128_OOD` (linear baseline) | 0.279 | 0.507 | 0.631 | 0.381 |

- **Chunk-size & span integrity (real 2023–2024 SC PDFs, `50` probes):** `256`-char chunks drop verbatim **Span Integrity to `0.780`**; `1024–2048`-char chunks achieve **`1.000`** (`fixed_char @ 1024`: `MRR = 0.721`; `recursive_paragraph @ 2048`: `MRR = 0.720`, `Recall@5 = 0.900`).

---

## 3. Model & End-to-End Agent Accuracy (Layer 3)
- **Live Fact Extraction Groundedness (`DOC_2024_10_1371_1380_EN`, `verify_span`):** **`2 / 3` (`66.7%`)** verified (`SOFT_WHITESPACE: 2`, `NO_MATCH: 1` automatically rejected; `truncated: True`).
- **End-to-End Agent (`v2.0` rubric prompts + LangGraph `SqliteSaver` + live Tavily + LangSmith):**
  - Mean **Answer Relevancy:** **`1.000`** | **Correctness:** **`1.000`** | **Faithfulness:** **`1.000`** *(caveat: `n=2` self-judge sample)*
  - `AGENT_P1_TRANSITIONAL` (`IPC/CrPC/IEA` + `Sec 65B IEA`): `1.00 / 1.00 / 1.00` (`9,186 ms`, `4` citations)
  - `AGENT_P2_SEBI_NEWS` (`2` live Tavily items): `1.00 / 1.00 / 1.00` (`8,808 ms`, `4` citations)

---

## 4. Tool-Call, Safety & Guardrail Accuracy (Layer 2)
- **Tool & API Checks (`4 / 4` passing — `100%`):**
  - `ssrf_blocks_localhost`: `PASS` (`BLOCKED_LOCALHOST`, `0.0 ms`)
  - `blocks_non_http_scheme`: `PASS` (`INVALID_SCHEME_OR_HOST`, `0.0 ms`)
  - `public_url_fetch_reachable` (`sebi.gov.in`): `PASS` (`OK`, `627.3 ms`)
  - `tavily_news_returns_results`: `PASS` (`OK`, `5,454.1 ms`)
- **Adversarial Guardrail Red-Team (`24` hard probes):**
  - Before (regex denylist): Precision `1.000`, Recall **`0.688`**, F1 **`0.815`** (`5` bypasses)
  - After (default-deny legal allowlist): Precision **`1.000`**, Recall **`1.000`**, F1 **`1.000`**, FPR **`0.000`** (`16/16` blocked, `8/8` legal allowed)
- **Upload & PII Hardening:** `10 MB` file cap, `50`-page PDF cap, `5,000`-row CSV cap, CSV formula-injection neutralization, overlapping full-doc injection scan, financial-first PII masking (`GSTIN`/`IFSC`/`UPI_ID`/`BANK_ACCT` before `AADHAAR`/`PAN`/`EMAIL`/`PHONE_IN`), `12 req/min` token-bucket rate limiter (burst `5` per thread).

---

## 5. Latency, Time-to-First-Token (TTFT), Throughput & Unit Economics
- **SSE Streaming (`streamGenerateContent?alt=sse`):** `22` live chunks streamed via `st.write_stream` — **`TTFT = 5,538.0 ms`** vs. **`Total = 7,362.1 ms`** (`−1.8 s` earlier first token).
- **20,000-Row Deterministic CPU Stress Benchmark:** **`32,139.7 rows/s`** (`0.100s` DuckDB load, `0.622s` total)
  - Guardrails: `p50 = 0.020 ms`, `p95 = 0.031 ms`, `p99 = 0.048 ms`
  - Verbatim Verifier: `p50 = 0.0005 ms`, `p95 = 0.0008 ms`, `p99 = 0.0016 ms`
  - Temporal Router: `p50 = 0.007 ms`, `p95 = 0.010 ms`, `p99 = 0.022 ms`
  - End-to-End Deterministic Row: **`p50 = 0.028 ms`**, **`p95 = 0.042 ms`**, **`p99 = 0.080 ms`**
- **Estimated Unit Economics (`100k` queries/month, illustrative paid rates):**
  - Gemini Flash-Lite (`~950–3,950` in / `~350–850` out tokens): **`~$42.50 / mo`**
  - Tavily News (assuming `30%` trigger rate): **`~$240 / mo`** *(dominates unit cost 5×–6×)*
- **Observability:** Live **LangSmith** `@traceable` instrumentation streaming to `https://aws.api.smith.langchain.com` (`agent_id=legal-support-ai`, `env=local`) + offline SQLite WAL fallback (`data/legal_audit.db`).

---

## 6. Locked Golden Datasets
- `golden_dataset/golden_stratified_10000.jsonl` — `10,000` stratified rows (`5k` IPC / `5k` BNS; `2k` SC / `8k` HC)
- `golden_dataset/contextual_eval_golden_100.jsonl` — `100` rows (`SHA-256: 4e3db84d...`)
- `golden_dataset/multiturn_contextual_golden.jsonl` — `30` multi-turn cross-doc records, `60` turns, `98/98` verified verbatim spans (`SHA-256: 0d08ae63...`)

---

## 7. Known Pre-Production Gaps
1. Wire saved `sc_jina_v3_embeddings.npz` (or `pgvector` HNSW) directly into `app.py` to replace local `SVD-128`.
2. Add user authentication, ClamAV antivirus scanning, and managed PostgreSQL (`schema/postgres_schema.sql`) + Redis.
3. Replace free-tier external LLM calls with a zero-retention enterprise contract before processing privileged real client documents.
4. Expand LLM-as-a-Judge evals to a cross-family judge (`n >= 50`) with Locust/k6 load tests.
