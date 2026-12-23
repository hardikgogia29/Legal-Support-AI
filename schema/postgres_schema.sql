-- Production Cloud PostgreSQL Schema (Supabase / Neon / Render Postgres compatible)
-- Pair with LangGraph PostgresSaver (langgraph-checkpoint-postgres) and pgvector.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS chat_threads (
    thread_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    persona TEXT NOT NULL DEFAULT 'Client (Plain Language)',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chat_messages (
    message_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES chat_threads(thread_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    meta_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pg_chat_messages_thread
    ON chat_messages (thread_id, seq);

CREATE TABLE IF NOT EXISTS audit_logs (
    audit_log_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    verifier_verdict TEXT NOT NULL CHECK (verifier_verdict IN ('PASS', 'RETRY', 'HUMAN_ESCALATION', 'BLOCKED')),
    weighted_score DOUBLE PRECISION NOT NULL,
    hard_fail_triggered BOOLEAN NOT NULL DEFAULT FALSE,
    hard_fail_reasons_json JSONB,
    backend_mode TEXT NOT NULL,
    content_hash CHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pg_audit_logs_case
    ON audit_logs (case_id, created_at DESC);
