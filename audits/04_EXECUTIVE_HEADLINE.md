# Executive Headline & CV Block

## Headline Verdict
**6.3 / 10 (Backend & Data 6.5 | Security & Safety 6.5 | Eval & Graph 6.0)** — A solid, honestly benchmarked single-node legal-research prototype with genuine data-engineering and hardening discipline, but clearly **pre-production** due to unauthenticated exposure, silent legal-regime mislabeling, a decorative LangGraph retry loop, and SVD-128 dragging down top-k precision.

## CV Block

**Indian Legal Evidence & Judgment Audit Assistant** | Python, DuckDB, Parquet, SQLite (WAL), LangGraph, Gemini API, Streamlit, Docker | 2026 (Pre-Production Prototype)

- Built a local-first legal research and document-audit assistant over Indian Supreme Court and High Court judgments that pairs temporal regime routing (IPC/CrPC/IEA vs. BNS/BNSS/BSA), hybrid retrieval, upload/PII guardrails, and span-grounded fact extraction with SHA-256 tamper verification.
- **Scale & Data Integrity:** Faced with storing multi-decade court corpora without duplicating gigabytes in memory, engineered zero-copy DuckDB Parquet views, SQLite WAL persistence with SHA-256 payload pinning, and a defensive ingestion pipeline (`26/26` unit tests passing); indexed **`10,136,891` judgments** in **`4.34 GB`** across SC (`1950–2026`) and HC (`2020–2026`), sustaining **`32,139.7 rows/s`** (`p99 = 0.080 ms`) on a `20k`-row deterministic stress benchmark.
- **Retrieval & Temporal OOD Evaluation:** To measure whether hybrid fusion actually outperformed lexical search and generalized past the 2024 statutory cutoff, evaluated BM25 vs. RRF-reranked TF-IDF/SVD-128 on `10k` judgments and ran a strict temporal split (`<=2022 → >=2024`); improved **`Recall@10` from `0.870` to `0.960`** (vs. BM25 **`0.862` MRR**, which still leads top-k precision) and exposed OOD SVD-128 limits (**`Recall@10 = 0.631`**, **`MRR = 0.381`**) instead of masking them.
- **Grounded Extraction & Verification:** To prevent fabricated legal citations when summarizing uploaded PDFs, implemented `verify_span` substring/whitespace grounding (`min_chars=12`, `min_tokens=3`) over live Gemini extractions; caught PDF line-break artifacts and surfaced an honest **`2/3` (`66.7%`)** verified span rate on a live truncated-PDF test.
- **Upload Safety & PII Hardening:** To harden untrusted document and chat inputs before LLM calls, built `file_safety.py` and `guardrails.py` enforcing **`10 MB`** file / **`50`-page** PDF / `5,000`-row CSV caps, CSV formula neutralization, overlapping prompt-injection window scans, and ordered financial-first redaction (`GSTIN`/`IFSC`/`UPI_ID`/`BANK_ACCT` before `AADHAAR`) inside a non-root Docker container.
