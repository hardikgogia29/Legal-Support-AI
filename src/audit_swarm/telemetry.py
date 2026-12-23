"""
LLMOps Telemetry & Usage Tracker (SQLite WAL + optional LangSmith env hook).
Logs every turn's thread_id, persona, model, real token usage, latency,
guardrail status, citations/news count, and estimated USD cost.
"""

from contextlib import contextmanager
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .config import get_db_path

# Illustrative paid pricing ($ / 1M tokens) for Gemini Flash-Lite
DEFAULT_INPUT_COST_PER_M = 0.10
DEFAULT_OUTPUT_COST_PER_M = 0.40


class TelemetryTracker:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or get_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(str(self.db_path), timeout=5.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode = WAL;")
        con.execute("PRAGMA busy_timeout = 5000;")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_telemetry (
                    event_id TEXT PRIMARY KEY,
                    thread_id TEXT,
                    persona TEXT,
                    regime TEXT,
                    model_used TEXT,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    blocked INTEGER NOT NULL DEFAULT 0,
                    block_category TEXT,
                    citations_count INTEGER NOT NULL DEFAULT 0,
                    news_count INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )

    def log_turn(
        self,
        thread_id: str,
        persona: str,
        regime: Optional[str],
        model_used: str,
        prompt_tokens: int,
        output_tokens: int,
        latency_ms: float,
        blocked: bool,
        block_category: str,
        citations_count: int,
        news_count: int,
    ) -> str:
        eid = f"evt_{uuid.uuid4().hex[:12]}"
        total_tok = prompt_tokens + output_tokens
        est_cost = (
            (prompt_tokens / 1_000_000.0) * DEFAULT_INPUT_COST_PER_M
            + (output_tokens / 1_000_000.0) * DEFAULT_OUTPUT_COST_PER_M
        )
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO llm_telemetry (
                    event_id, thread_id, persona, regime, model_used,
                    prompt_tokens, output_tokens, total_tokens, latency_ms,
                    blocked, block_category, citations_count, news_count, estimated_cost_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    thread_id,
                    persona,
                    regime,
                    model_used,
                    prompt_tokens,
                    output_tokens,
                    total_tok,
                    latency_ms,
                    int(blocked),
                    block_category,
                    citations_count,
                    news_count,
                    round(est_cost, 6),
                ),
            )
        return eid

    def get_summary(self) -> Dict[str, Any]:
        with self._connect() as con:
            row = con.execute(
                """
                SELECT
                    COUNT(*) AS total_turns,
                    SUM(blocked) AS blocked_turns,
                    COUNT(DISTINCT thread_id) AS active_threads,
                    COALESCE(SUM(prompt_tokens), 0) AS sum_prompt_tokens,
                    COALESCE(SUM(output_tokens), 0) AS sum_output_tokens,
                    COALESCE(SUM(total_tokens), 0) AS sum_total_tokens,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(estimated_cost_usd), 0.0) AS total_est_cost_usd
                FROM llm_telemetry
                """
            ).fetchone()
            recent = [
                dict(r)
                for r in con.execute(
                    "SELECT created_at, thread_id, regime, model_used, total_tokens, latency_ms, blocked, estimated_cost_usd "
                    "FROM llm_telemetry ORDER BY created_at DESC LIMIT 15"
                ).fetchall()
            ]
        return {
            "total_turns": int(row["total_turns"] or 0),
            "blocked_turns": int(row["blocked_turns"] or 0),
            "active_threads": int(row["active_threads"] or 0),
            "sum_prompt_tokens": int(row["sum_prompt_tokens"] or 0),
            "sum_output_tokens": int(row["sum_output_tokens"] or 0),
            "sum_total_tokens": int(row["sum_total_tokens"] or 0),
            "avg_latency_ms": round(float(row["avg_latency_ms"] or 0.0), 1),
            "total_est_cost_usd": round(float(row["total_est_cost_usd"] or 0.0), 6),
            "recent_events": recent,
        }
