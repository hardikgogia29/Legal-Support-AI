"""
Persistent SQLite Multi-Thread Conversation Store (WAL mode, FK-cascading).
Survives Streamlit browser refreshes and server restarts.
"""

from contextlib import contextmanager
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .config import get_db_path


class SQLiteThreadStore:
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
        con.execute("PRAGMA foreign_keys = ON;")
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
                CREATE TABLE IF NOT EXISTS chat_threads (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    persona TEXT NOT NULL DEFAULT 'Client (Plain Language)',
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    message_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    meta_json TEXT,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    FOREIGN KEY (thread_id) REFERENCES chat_threads(thread_id) ON DELETE CASCADE
                )
                """
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_messages_thread ON chat_messages(thread_id, seq)"
            )

    def create_thread(
        self,
        title: str = "New Audit Thread",
        persona: str = "Client (Plain Language)",
        thread_id: Optional[str] = None,
    ) -> str:
        tid = thread_id or f"thr_{uuid.uuid4().hex[:10]}"
        clean_title = (title or "New Audit Thread").strip()[:80]
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO chat_threads (thread_id, title, persona)
                VALUES (?, ?, ?)
                """,
                (tid, clean_title, persona),
            )
        return tid

    def list_threads(self) -> List[Dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute(
                """
                SELECT t.thread_id, t.title, t.persona, t.created_at, t.updated_at,
                       COUNT(m.message_id) AS message_count
                FROM chat_threads t
                LEFT JOIN chat_messages m ON m.thread_id = t.thread_id
                GROUP BY t.thread_id
                ORDER BY t.updated_at DESC, t.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def rename_thread(self, thread_id: str, new_title: str) -> None:
        clean = (new_title or "").strip()[:80]
        if not clean:
            return
        with self._connect() as con:
            con.execute(
                "UPDATE chat_threads SET title = ?, updated_at = datetime('now') WHERE thread_id = ?",
                (clean, thread_id),
            )

    def delete_thread(self, thread_id: str) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM chat_threads WHERE thread_id = ?", (thread_id,))

    def append_message(
        self,
        thread_id: str,
        role: str,
        content: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        mid = f"msg_{uuid.uuid4().hex[:12]}"
        with self._connect() as con:
            cur_max = con.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM chat_messages WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()[0]
            con.execute(
                """
                INSERT INTO chat_messages (message_id, thread_id, seq, role, content, meta_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (mid, thread_id, int(cur_max) + 1, role, content, json.dumps(meta) if meta else None),
            )
            con.execute(
                "UPDATE chat_threads SET updated_at = datetime('now') WHERE thread_id = ?",
                (thread_id,),
            )
        return mid

    def get_messages(self, thread_id: str) -> List[Dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute(
                """
                SELECT message_id, role, content, meta_json, created_at
                FROM chat_messages
                WHERE thread_id = ?
                ORDER BY seq ASC
                """,
                (thread_id,),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "message_id": r["message_id"],
                    "role": r["role"],
                    "content": r["content"],
                    "meta": json.loads(r["meta_json"]) if r["meta_json"] else None,
                    "created_at": r["created_at"],
                }
            )
        return out

    def get_recent_context(self, thread_id: str, limit: int = 6) -> str:
        msgs = self.get_messages(thread_id)[-limit:]
        if not msgs:
            return ""
        lines = []
        for m in msgs:
            role_label = "USER" if m["role"] == "user" else "ASSISTANT"
            snippet = m["content"].replace("\n", " ")[:400]
            lines.append(f"{role_label}: {snippet}")
        return "\n".join(lines)
