# Security, Guardrails & File-Safety Audit (Post-Hardening)

**Scope:** `guardrails.py`, `file_safety.py`, `llm_client.py`, `news_adapter.py`, `.dockerignore`, `Dockerfile`, `app.py`

## 1. What Is Genuinely Solid Now
- **Input hygiene (`guardrails.py`):** NFKC normalization, zero-width stripping, 4,000-char cap, default-deny legal keyword gate (stripped generic words like `case`/`act`/`order`), unconditional off-topic denylist, base64-decoded injection check, and PAN/Aadhaar/email/Indian phone redaction.
- **Upload controls (`file_safety.py`):** 10 MB file cap, 50-page PDF cap, 5,000-row CSV cap, CSV formula neutralization (`=+-@\t\r`), overlapping full-document injection scan (`window=4000, overlap=400`), and financial PII redaction (`GSTIN`/`IFSC`/`UPI_ID`/`BANK_ACCT`) ordered *before* generic `AADHAAR` regex so `A/c No:` isn't mislabeled.
- **API & URL safety (`llm_client.py`, `news_adapter.py`):** Gemini key sent via `x-goog-api-key` header (not query string), explicit timeouts (25s/20s), error bodies/secrets withheld from exception text, `http`/`https` + `netloc` validation on Tavily URLs, and schema + `verify_span` grounding on extracted facts.
- **Container baseline (`Dockerfile`, `.dockerignore`):** Non-root `appuser`, pinned `python:3.12.8-slim`, `HEALTHCHECK`, and `.dockerignore` blocks `.env*`, `*.key`, `data/`, `*.db`, `*.duckdb`, and `*.parquet`.

## 2. Remaining Concrete Bypasses & Risks

### High
- **Zero Auth / RBAC / Cost Protection (`app.py`, `Dockerfile`):** App binds `0.0.0.0:8501` with no login, no TLS, and no rate limit. Anyone reaching the port can burn Gemini/Tavily quota, upload documents, and read local `reports/` and `golden_dataset/`.
- **DoS Before Upload Cap (`app.py`):** `uploaded.read()` loads the entire file into RAM *before* `file_safety.py` checks `MAX_FILE_BYTES` (10 MB), and `Dockerfile` omits `--server.maxUploadSize=10` (Streamlit defaults to 200 MB).
- **Regex-Only Prompt-Injection Shield (`guardrails.py`, `file_safety.py`):** Trivially bypassed via Cyrillic/Greek homoglyphs (NFKC does not fold cross-script confusables), split-character/leetspeak obfuscation, hex/ROT13/URL encoding, indirect phrasing, or base64 blobs >400 chars spanning overlapping windows. `OFF_TOPIC_PATTERNS` is similarly brittle (e.g., *"use Python to write a function"* passes).

### Medium
- **Financial & Privilege Redaction Gaps (`guardrails.py`, `llm_client.py`, `news_adapter.py`):**
  - Chat queries never run `redact_financial_pii` (`GSTIN`/`IFSC`/`UPI`/`BANK_ACCT` pasted in chat leak to Gemini).
  - `llm_client.extract_verified_facts` calls only `redact_pii` (not `redact_financial_pii`) and verifies `source_span` against unredacted `doc.content` while passing `redacted_excerpt` to Gemini.
  - `TavilyNewsAdapter.search_legal_news` sends raw `query` externally with no PII redaction, no `max_results` clamp, and no domain allowlist.
  - Zero detection for privileged/sensitive legal content (attorney-client notes, POCSO/minor identities, names, addresses).
- **CSV & PDF Edge Cases (`file_safety.py`):**
  - Extension-only check (`.pdf`/`.csv`/`.txt`) — no magic-byte/MIME verification.
  - `neutralize_csv_cell` misses leading whitespace (`" =CMD()"` bypasses formula prefix check).
  - CSV `" | "` flattening breaks `BANK_ACCT` regex when label and digits sit in separate columns (`A/c No | 123456789012`).
  - No handling for encrypted PDFs, single-page decompression bombs, embedded JS/URIs/annotations, or UTF-16/Latin-1 CSV encodings (`decode("utf-8", errors="replace")` silently mangles them).
  - `PHONE_IN` fails on `+919876543210` (no `\b` between `1` and `9`); `AADHAAR` matches arbitrary 12-digit numbers in chat.
- **Image/Container Hygiene (`.dockerignore`, `Dockerfile`):** `COPY . .` still bakes in `audits/`, `reports/`, `*.pem`, `*.pfx`, `*.log`, `*.csv`, and `*.pdf` if present locally; no pip hash pinning.

### Low
- **Dead Unhardened Helper (`app.py` lines 42–52):** `extract_uploaded_text()` bypasses size, page, injection, and PII controls — remove it before someone wires it back in.
- **Markdown Injection (`app.py`, `news_adapter.py`):** External `title`/`url` from Tavily rendered via `st.markdown` without escaping markdown image/link syntax (exfiltration/phishing risk).
- **Sticky Upload State (`app.py`):** `Clear Chat` does not clear uploaded file state, risking unintended cross-matter leakage.

## 3. Score: **6.5 / 10**
Solid baseline engineering for a prototype (non-root container, real upload caps, financial-first redaction ordering, no leaked secrets), but still clearly **pre-production**: unauthenticated exposure, regex-only injection defense, incomplete financial/chat PII coverage, and pre-read RAM exhaustion leave exploitable gaps.

## 4. Single Biggest Upgrade Needed
**Add an authenticated server-side boundary before the Streamlit app (reverse proxy/OIDC + per-user rate limiting + `--server.maxUploadSize=10`) paired with a unified pre-LLM redaction pipeline** that runs both financial and general PII scrubbing + semantic/classifier-based injection & privilege screening on *every* outbound text path (chat, uploads, Gemini, and Tavily).
