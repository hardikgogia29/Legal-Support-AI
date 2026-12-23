"""Dual-layer SQLite + JSON payload repository."""

from contextlib import contextmanager
import hashlib
import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Iterable, Iterator, List, Optional
from .config import PROJECT_ROOT, get_data_dir, get_db_path
from .models import AuditState, ChunkEvalResult, LegalRegime, SourceDocument, TextChunk

SCHEMA_PATH = PROJECT_ROOT / "schema" / "sqlite_schema.sql"


class AuditRepository:
    def __init__(self, db_path: Optional[Path] = None, data_dir: Optional[Path] = None):
        self.db_path = db_path or get_db_path()
        self.data_dir = data_dir or get_data_dir()
        self.payload_dir = (self.data_dir / "payloads").resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.payload_dir.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _safe_payload_path(self, ref_id: str) -> Path:
        candidate = (self.payload_dir / f"{ref_id}.json").resolve()
        if candidate.parent != self.payload_dir:
            raise ValueError(f"Unsafe payload reference id: {ref_id!r}")
        return candidate

    def _atomic_write_text(self, target: Path, content: str) -> None:
        tmp = target.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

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

    def init_schema(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connect() as con:
            con.executescript(sql)

    def upsert_case(
        self,
        case_id: str,
        offence_date: str,
        regime: LegalRegime,
        court_name: str = "Supreme Court of India",
        cnr_number: Optional[str] = None,
        fir_number: Optional[str] = None,
        source_uri: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO cases (case_id, cnr_number, fir_number, court_name, offence_date, legal_regime, source_uri, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id) DO UPDATE SET
                    offence_date=excluded.offence_date,
                    legal_regime=excluded.legal_regime,
                    source_uri=excluded.source_uri,
                    metadata_json=excluded.metadata_json
                """,
                (
                    case_id,
                    cnr_number,
                    fir_number,
                    court_name,
                    offence_date,
                    regime.value,
                    source_uri,
                    json.dumps(metadata or {}),
                ),
            )

    def save_document(self, case_id: str, doc: SourceDocument, is_electronic: bool = False) -> Path:
        digest = doc.sha256_hash or doc.compute_hash()
        payload_path = self._safe_payload_path(doc.doc_id)
        self._atomic_write_text(payload_path, doc.model_dump_json(indent=2))
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO exhibits (
                    exhibit_id, case_id, doc_type, is_electronic,
                    certificate_required, certificate_present, admissibility_status,
                    payload_ref_id, content_hash, char_length
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(exhibit_id) DO UPDATE SET
                    content_hash=excluded.content_hash,
                    char_length=excluded.char_length,
                    payload_ref_id=excluded.payload_ref_id
                """,
                (
                    doc.doc_id,
                    case_id,
                    doc.doc_type,
                    int(is_electronic),
                    None,
                    0,
                    "REQUIRES_CORROBORATION",
                    doc.doc_id,
                    digest,
                    len(doc.content),
                ),
            )
        return payload_path

    def save_chunks(self, chunks: Iterable[TextChunk]) -> int:
        rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.case_id,
                c.strategy,
                c.chunk_size,
                c.overlap,
                c.chunk_index,
                c.start_char,
                c.end_char,
                c.text,
                c.sha256_hash,
            )
            for c in chunks
        ]
        if not rows:
            return 0
        with self._connect() as con:
            con.executemany(
                """
                INSERT OR REPLACE INTO chunks (
                    chunk_id, exhibit_id, case_id, strategy, chunk_size, overlap,
                    chunk_index, start_char, end_char, text, sha256_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def load_all_documents(self, verify_hashes: bool = True) -> List[SourceDocument]:
        docs: List[SourceDocument] = []
        with self._connect() as con:
            rows = con.execute(
                "SELECT exhibit_id, payload_ref_id, content_hash FROM exhibits ORDER BY exhibit_id"
            ).fetchall()
        for r in rows:
            p = self._safe_payload_path(r["payload_ref_id"])
            if not p.exists():
                raise FileNotFoundError(f"Missing payload file for exhibit '{r['exhibit_id']}'")
            doc = SourceDocument.model_validate_json(p.read_text(encoding="utf-8"))
            if verify_hashes:
                actual = hashlib.sha256(doc.content.encode("utf-8")).hexdigest()
                if actual != r["content_hash"]:
                    raise ValueError(f"SHA-256 mismatch for exhibit '{r['exhibit_id']}'")
            docs.append(doc)
        return docs

    def save_audit_log(self, state: AuditState, backend_mode: str) -> str:
        if state.verifier_report is None:
            raise ValueError("Cannot persist audit log without verifier_report.")

        # Append-only UUID audit log (never overwrites prior audit verdicts)
        payload_id = f"AUDIT_{state.case_id}_{uuid.uuid4().hex[:12]}"
        payload_path = self._safe_payload_path(payload_id)
        raw = state.model_dump_json(indent=2)
        self._atomic_write_text(payload_path, raw)
        content_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO audit_logs (
                    audit_log_id, case_id, verifier_verdict, weighted_score,
                    hard_fail_triggered, hard_fail_reasons_json, backend_mode,
                    payload_ref_id, content_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload_id,
                    state.case_id,
                    state.verifier_report.verdict,
                    state.verifier_report.weighted_total,
                    int(state.verifier_report.hard_fail_triggered),
                    json.dumps(state.verifier_report.hard_fail_reasons),
                    backend_mode,
                    payload_id,
                    content_hash,
                ),
            )
        return payload_id

    def save_eval_result(self, run_id: str, res: ChunkEvalResult) -> None:
        with self._connect() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO eval_runs (
                    eval_run_id, strategy, chunk_size, overlap,
                    num_documents, num_chunks, num_queries,
                    recall_at_1, recall_at_3, recall_at_5, mrr,
                    span_integrity_rate, avg_chunk_chars
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    res.strategy,
                    res.chunk_size,
                    res.overlap,
                    res.num_documents,
                    res.num_chunks,
                    res.num_queries,
                    res.recall_at_1,
                    res.recall_at_3,
                    res.recall_at_5,
                    res.mrr,
                    res.span_integrity_rate,
                    res.avg_chunk_chars,
                ),
            )
