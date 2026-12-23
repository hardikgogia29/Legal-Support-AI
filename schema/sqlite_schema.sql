-- Dual-Layer Data Schema: Relational Index (SQLite 3 with WAL & Foreign Keys)
-- Integrity Bridge: SHA-256 hash pinning + foreign keys across relational & JSON payload stores.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    cnr_number TEXT UNIQUE,
    fir_number TEXT,
    court_name TEXT,
    offence_date TEXT NOT NULL, -- ISO-8601 YYYY-MM-DD
    legal_regime TEXT NOT NULL CHECK (legal_regime IN ('IPC_1860_CrPC_1973_IEA_1872', 'BNS_2023_BNSS_2023_BSA_2023')),
    source_uri TEXT,
    metadata_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS parties (
    party_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('COMPLAINANT', 'ACCUSED', 'WITNESS', 'INVESTIGATING_OFFICER', 'PETITIONER', 'RESPONDENT', 'OTHER')),
    full_name TEXT NOT NULL,
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS exhibits (
    exhibit_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    doc_type TEXT NOT NULL CHECK (doc_type IN ('FIR', 'WITNESS_STATEMENT', 'SEIZURE_MEMO', 'CHARGESHEET', 'ELECTRONIC_RECORD', 'JUDGMENT')),
    is_electronic INTEGER NOT NULL DEFAULT 0,
    certificate_required TEXT, -- 'Section 65B IEA 1872' or 'Section 63 BSA 2023'
    certificate_present INTEGER NOT NULL DEFAULT 0,
    admissibility_status TEXT NOT NULL CHECK (admissibility_status IN ('ADMISSIBLE', 'INADMISSIBLE_DEFECT', 'REQUIRES_CORROBORATION')),
    payload_ref_id TEXT NOT NULL,
    content_hash TEXT NOT NULL, -- SHA-256 hex digest
    char_length INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    exhibit_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    strategy TEXT NOT NULL,
    chunk_size INTEGER NOT NULL,
    overlap INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    text TEXT NOT NULL,
    sha256_hash TEXT NOT NULL,
    FOREIGN KEY (exhibit_id) REFERENCES exhibits(exhibit_id) ON DELETE CASCADE,
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_cfg ON chunks(strategy, chunk_size, overlap);
CREATE INDEX IF NOT EXISTS idx_chunks_case ON chunks(case_id);
CREATE INDEX IF NOT EXISTS idx_chunks_exhibit ON chunks(exhibit_id);
CREATE INDEX IF NOT EXISTS idx_exhibits_case ON exhibits(case_id);
CREATE INDEX IF NOT EXISTS idx_parties_case ON parties(case_id);

CREATE TABLE IF NOT EXISTS custody_events (
    custody_id TEXT PRIMARY KEY,
    exhibit_id TEXT NOT NULL,
    custodian_name TEXT NOT NULL,
    event_timestamp TEXT NOT NULL,
    observed_sha256 TEXT NOT NULL,
    hash_verified INTEGER NOT NULL CHECK (hash_verified IN (0, 1)),
    notes TEXT,
    FOREIGN KEY (exhibit_id) REFERENCES exhibits(exhibit_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS audit_logs (
    audit_log_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    verifier_verdict TEXT NOT NULL CHECK (verifier_verdict IN ('PASS', 'RETRY', 'HUMAN_ESCALATION')),
    weighted_score REAL NOT NULL,
    hard_fail_triggered INTEGER NOT NULL DEFAULT 0,
    hard_fail_reasons_json TEXT,
    backend_mode TEXT NOT NULL,
    payload_ref_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS eval_runs (
    eval_run_id TEXT PRIMARY KEY,
    strategy TEXT NOT NULL,
    chunk_size INTEGER NOT NULL,
    overlap INTEGER NOT NULL,
    num_documents INTEGER NOT NULL,
    num_chunks INTEGER NOT NULL,
    num_queries INTEGER NOT NULL,
    recall_at_1 REAL NOT NULL,
    recall_at_3 REAL NOT NULL,
    recall_at_5 REAL NOT NULL,
    mrr REAL NOT NULL,
    span_integrity_rate REAL NOT NULL,
    avg_chunk_chars REAL NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_custody_exhibit ON custody_events(exhibit_id);
CREATE INDEX IF NOT EXISTS idx_audit_logs_case ON audit_logs(case_id);
