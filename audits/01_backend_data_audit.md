# Backend, Scale & Data Integrity Audit

**Scope:** `repository.py`, `sqlite_schema.sql`, `bulk_catalog.py`, `bulk_hc_catalog.py`, `ingest.py`, `config.py`

## 1. What Is Genuinely Solid Now
- **SQLite hardening (`repository.py`, `sqlite_schema.sql`):** WAL mode, `busy_timeout=5000`, `foreign_keys=ON`, tight `CHECK` constraints across regimes/roles/doc types/verdicts, `ON DELETE CASCADE`, and targeted indexes on hot lookup keys.
- **Payload & audit hygiene (`repository.py`):** `_safe_payload_path` blocks path traversal; `_atomic_write_text` writes UUID `.tmp` + `os.replace` with cleanup; `audit_logs` is append-only (`AUDIT_{case_id}_{uuid12}`) with SHA-256 pinning; `load_all_documents(verify_hashes=True)` catches payload tampering.
- **Scale-aware HC catalog (`bulk_hc_catalog.py`):** Streams Parquet downloads (256 KB chunks) into `.part` temp files before atomic replace, handles S3 pagination, and mounts a zero-copy DuckDB `VIEW` (`union_by_name=true`) instead of duplicating GBs into a materialized table.
- **Defensive parsing (`bulk_catalog.py`, `ingest.py`):** Multi-format `decision_date` coercion in DuckDB (`TRY_CAST` + `TRY_STRPTIME`), `try/finally` closing PyMuPDF handles, and zero-dependency `.env` loading that respects existing env vars.

## 2. Remaining Concrete Bugs & Risks
1. **Broken legal-regime domain logic (High — Silent Data Corruption)**
   - `bulk_catalog.py:66-74` and `bulk_hc_catalog.py:125-133` classify cases by `decision_date >= '2024-07-01'`. In Indian law, a 2025 judgment for a 2019 offence is still IPC/CrPC/IEA; unparseable dates silently fall through to `IPC_1860_CrPC_1973_IEA_1872` instead of `UNKNOWN`/NULL.
   - `ingest.py:70` fabricates `date(fallback_year, 7, 1)` when metadata lacks a date—which equals `CUTOFF_DATE` in 2024, silently tagging undated 2024 judgments as `MODERN_BNS`.
2. **Cross-store non-atomicity & overwrite hazard (High — Integrity)**
   - `repository.py:96-126` overwrites `{doc_id}.json` *before* committing SQLite. If the DB write fails (e.g., FK violation, lock timeout), the old DB row still points to the new file and fails SHA-256 verification on read.
   - `repository.py:177-208` writes `AUDIT_*.json` before DB commit, leaving orphaned payload files on failure.
   - `repository.py:78-82` (`upsert_case`) omits `cnr_number`, `fir_number`, and `court_name` from `DO UPDATE SET`, silently dropping metadata updates.
3. **Non-atomic downloads & poisoned cache (Medium — Reliability)**
   - `bulk_catalog.py:27` and `ingest.py:99,106` use `write_bytes(resp.content)` (buffers full file in RAM, non-atomic). A crash/truncation leaves a corrupt non-empty file that the `exists()` / `st_size > 0` check skips forever.
   - `bulk_hc_catalog.py:137-140` crashes with a DuckDB error if 0 partitions download.
4. **Sampling bias in bulk & PDF ingestion (Medium — Research Validity)**
   - `bulk_hc_catalog.py:94-101` sorts ascending by size and skips partitions that exceed `max_total_mb`, systematically dropping the largest High Court benches (skewing national stats).
   - `ingest.py:21-32` has no S3 pagination, fetches only `max(limit*3, 20)` keys, and selects the *smallest* PDFs (biasing the corpus toward short orders).
5. **SQL string interpolation, concurrency & micro-bugs (Low–Medium)**
   - `bulk_catalog.py:60` and `bulk_hc_catalog.py:119` interpolate `glob_path` unescaped into DuckDB SQL (breaks on paths containing `'`).
   - `repository.py:45` re-runs `PRAGMA journal_mode = WAL;` on every single new connection, adding unnecessary write-lock churn under concurrency.
   - `bulk_hc_catalog.py:33-34` and `ingest.py:27-28` assume XML `<Key>`/`<Size>` are never `None`.
   - `config.py:12-45` re-reads `.env` from disk on every getter call.

## 3. Score: **6.5 / 10**
Strong prototype hygiene (WAL, SHA-256 verification, path-traversal guard, append-only audit logs, DuckDB Parquet views), but held back by silent regime mislabeling, non-atomic download caches, cross-store overwrite hazards, and size-biased ingestion.

## 4. Single Biggest Upgrade to Beat Top IIT Kharagpur Peers
**Content-addressed immutable payload storage + provenance-backed 3-state regime classification:** store JSON payloads as `payloads/{sha256[:2]}/{sha256}.json` (zero overwrite corruption, built-in deduplication, safe rollback) and replace the naive `decision_date >= 2024-07-01` rule with `IPC/CrPC/IEA` | `BNS/BNSS/BSA` | `INDETERMINATE` plus a `regime_basis` column (`OFFENCE_DATE`, `FIR_DATE`, `DECISION_DATE_PROXY`, `MISSING`). That eliminates silent legal error and turns a clean student project into an audit-grade legal data platform.
