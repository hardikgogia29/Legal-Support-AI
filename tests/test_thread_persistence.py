"""Tests for persistent SQLite multi-thread store and LangGraph SqliteSaver."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audit_swarm.graph import build_audit_graph, create_sqlite_checkpointer
from audit_swarm.thread_store import SQLiteThreadStore


class TestThreadPersistence(unittest.TestCase):
    def test_thread_crud_persists_across_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "threads.db"
            s1 = SQLiteThreadStore(db_path=db)
            tid = s1.create_thread("FIR CCTV Audit", persona="Lawyer (Audit & Citations)")
            s1.append_message(tid, "user", "FIR filed on 2024-08-15 for laptop theft")
            s1.append_message(tid, "assistant", "Applies BNS 303(2) and Sec 63 BSA 2023", meta={"regime": "MODERN_BNS"})

            # Reopen fresh store instance (simulates full server restart)
            s2 = SQLiteThreadStore(db_path=db)
            threads = s2.list_threads()
            self.assertEqual(len(threads), 1)
            self.assertEqual(threads[0]["thread_id"], tid)
            self.assertEqual(threads[0]["message_count"], 2)

            msgs = s2.get_messages(tid)
            self.assertEqual(len(msgs), 2)
            self.assertEqual(msgs[1]["meta"]["regime"], "MODERN_BNS")

            s2.rename_thread(tid, "Renamed Thread")
            self.assertEqual(s2.list_threads()[0]["title"], "Renamed Thread")

            s2.delete_thread(tid)
            self.assertEqual(len(s2.list_threads()), 0)
            self.assertEqual(len(s2.get_messages(tid)), 0)

    def test_langgraph_sqlite_checkpointer_persists_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp_db = Path(tmp) / "lg_cp.db"
            cp = create_sqlite_checkpointer(cp_db)
            app = build_audit_graph(checkpointer=cp)
            cfg = {"configurable": {"thread_id": "persistent-case-42"}}
            out = app.invoke(
                {
                    "query": "Check BNS 303 CCTV certificate admissibility",
                    "offence_date": "2024-08-15",
                },
                config=cfg,
            )
            self.assertEqual(out["verdict"], "PASS")
            saved = app.get_state(cfg)
            self.assertEqual(saved.values["elec_cert_required"], "Section 63 BSA 2023")
            cp.conn.close()


if __name__ == "__main__":
    unittest.main()
