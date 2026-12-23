"""Tier 1 Deterministic CI Gates for Legal Evidence Audit Swarm."""

import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from audit_swarm_cli import (
    AuditState,
    LegalRegime,
    SourceDocument,
    route_temporal_regime,
    run_audit_pipeline,
    verify_verbatim_span,
)


class TestAuditSwarmGates(unittest.TestCase):
    def _sample_docs(self):
        return [
            SourceDocument(
                doc_id="DOC_FIR_01",
                doc_type="FIR",
                content="FIR No. 412: Complainant reported theft of laptop from locked office at 22:00 hrs.",
            ),
            SourceDocument(
                doc_id="DOC_WIT_01",
                doc_type="WITNESS_STATEMENT",
                content="Statement u/s 180 BNSS: Guard confirmed office was open and complainant left at 19:30 hrs.",
            ),
            SourceDocument(
                doc_id="DOC_CCTV_01",
                doc_type="ELECTRONIC_RECORD",
                content="Seizure Memo: CCTV USB drive submitted without hash or certificate.",
            ),
        ]

    def test_temporal_cutoff_boundary(self):
        self.assertEqual(route_temporal_regime(date(2024, 6, 30)), LegalRegime.LEGACY_IPC)
        self.assertEqual(route_temporal_regime(date(2024, 7, 1)), LegalRegime.MODERN_BNS)

    def test_modern_pipeline_pass(self):
        state = AuditState(case_id="T_MOD", offence_date=date(2024, 8, 15), documents=self._sample_docs())
        result = run_audit_pipeline(state, backend="mock")
        self.assertEqual(result.regime, LegalRegime.MODERN_BNS)
        self.assertEqual(result.statutory_mappings[0].section_code, "BNS Section 303(2)")
        self.assertEqual(result.admissibility_flags[0].certificate_required, "Section 63 BSA 2023")
        self.assertEqual(result.verifier_report.verdict, "PASS")
        self.assertFalse(result.verifier_report.hard_fail_triggered)
        self.assertTrue(all(d.sha256_hash for d in result.documents))

    def test_legacy_pipeline_pass(self):
        state = AuditState(case_id="T_LEG", offence_date=date(2024, 6, 15), documents=self._sample_docs())
        result = run_audit_pipeline(state, backend="mock")
        self.assertEqual(result.regime, LegalRegime.LEGACY_IPC)
        self.assertEqual(result.statutory_mappings[0].section_code, "IPC Section 379")
        self.assertEqual(result.admissibility_flags[0].certificate_required, "Section 65B IEA 1872")
        self.assertEqual(result.verifier_report.verdict, "PASS")

    def test_verbatim_span_checker(self):
        docs = self._sample_docs()
        self.assertTrue(verify_verbatim_span(docs, "DOC_FIR_01", "theft of laptop from locked office"))
        self.assertFalse(verify_verbatim_span(docs, "DOC_FIR_01", "hallucinated non-existent quote"))

    def test_api_backend_requires_key(self):
        import os

        old_key = os.environ.pop("GEMINI_API_KEY", None)
        try:
            state = AuditState(case_id="T_API", offence_date=date(2024, 8, 15), documents=self._sample_docs())
            with self.assertRaises(RuntimeError):
                run_audit_pipeline(state, backend="api")
        finally:
            if old_key is not None:
                os.environ["GEMINI_API_KEY"] = old_key


if __name__ == "__main__":
    unittest.main()
