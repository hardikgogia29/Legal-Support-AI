"""Tests for the compiled LangGraph StateGraph (all branches + cyclic retry + checkpointer)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audit_swarm.graph import build_audit_graph


class TestLangGraphWorkflow(unittest.TestCase):
    def test_blocked_branch(self):
        app = build_audit_graph()
        out = app.invoke(
            {"query": "Solve graphs and trees in DSA"},
            config={"configurable": {"thread_id": "t-block"}},
        )
        self.assertEqual(out["verdict"], "BLOCKED")
        self.assertEqual(out["trace"], ["guardrail", "reject"])

    def test_legacy_ipc_pass_branch(self):
        app = build_audit_graph()
        out = app.invoke(
            {
                "query": "Check IPC 379 FIR electronic CCTV admissibility",
                "offence_date": "2024-06-30",
                "doc_text": "FIR states laptop was stolen from locked office at 22:00 hrs.",
                "proposed_spans": ["laptop was stolen from locked office at 22:00 hrs"],
                "max_retries": 2,
            },
            config={"configurable": {"thread_id": "t-legacy"}},
        )
        self.assertEqual(out["verdict"], "PASS")
        self.assertEqual(out["elec_cert_required"], "Section 65B IEA 1872")
        self.assertEqual(
            out["trace"],
            ["guardrail", "temporal_router", "legacy_mapper", "retrieve", "extract_verify", "verifier_gate", "respond"],
        )

    def test_modern_bns_pass_branch(self):
        app = build_audit_graph()
        out = app.invoke(
            {
                "query": "Check BNS 303 electronic CCTV certificate",
                "offence_date": "2024-07-01",
                "doc_text": "Seizure memo: CCTV USB submitted without Section 63 BSA certificate.",
                "proposed_spans": ["CCTV USB submitted without Section 63 BSA certificate"],
                "max_retries": 2,
            },
            config={"configurable": {"thread_id": "t-modern"}},
        )
        self.assertEqual(out["verdict"], "PASS")
        self.assertEqual(out["elec_cert_required"], "Section 63 BSA 2023")
        self.assertIn("modern_mapper", out["trace"])

    def test_cyclic_retry_to_human_escalation(self):
        app = build_audit_graph()
        out = app.invoke(
            {
                "query": "Audit witness statement contradiction in FIR",
                "offence_date": "2024-08-15",
                "doc_text": "Actual source text contains no matching confession quote.",
                "proposed_spans": ["This fabricated hallucinated quote does not exist anywhere"],
                "max_retries": 2,
            },
            config={"configurable": {"thread_id": "t-retry"}},
        )
        self.assertEqual(out["verdict"], "HUMAN_ESCALATION")
        self.assertEqual(out["retry_count"], 2)
        # Verify genuine cyclic execution occurred twice before escalating!
        self.assertEqual(out["trace"].count("extract_verify"), 2)
        self.assertEqual(out["trace"][-1], "escalate")


if __name__ == "__main__":
    unittest.main()
