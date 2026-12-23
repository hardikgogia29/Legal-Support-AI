"""Production pipeline unit & integration tests."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audit_swarm.chunking import chunk_document
from audit_swarm.eval_chunking import build_eval_queries, evaluate_matrix
from audit_swarm.models import LegalRegime, SourceDocument
from audit_swarm.repository import AuditRepository
from audit_swarm.retrieval import BM25Index
from audit_swarm.verification import verify_span


class TestProductionPipeline(unittest.TestCase):
    def _make_doc(self) -> SourceDocument:
        content = (
            "1. The appellant filed a criminal appeal challenging the conviction under Section 379 IPC. "
            "The alleged incident occurred on June 30, 2024 near the railway platform.\n\n"
            "2. Witness PW-1 stated during cross-examination that the shop shutter was locked at 22:00 hrs. "
            "However, PW-2 deposed that the shutter remained open until midnight.\n\n"
            "3. HELD: Electronic CCTV evidence seized in a USB drive cannot be admitted without a valid "
            "certificate under Section 65B of the Indian Evidence Act or Section 63 of the Bharatiya Sakshya Adhiniyam.\n\n"
            "4. ORDER: The appeal is allowed in part and the matter is remanded for fresh consideration "
            "of electronic admissibility and chain-of-custody SHA-256 verification."
        )
        doc = SourceDocument(doc_id="DOC_TEST_1", doc_type="JUDGMENT", content=content)
        doc.compute_hash()
        return doc

    def test_all_chunking_strategies_preserve_offsets(self):
        doc = self._make_doc()
        for strategy in ("fixed_char", "recursive_paragraph", "clause_aware"):
            chunks = chunk_document(doc, case_id="CASE_1", strategy=strategy, chunk_size=220, overlap=32)
            self.assertGreaterEqual(len(chunks), 2)
            for c in chunks:
                self.assertEqual(c.text, doc.content[c.start_char : c.end_char])
                self.assertEqual(len(c.sha256_hash), 64)

    def test_bm25_retrieval_finds_relevant_chunk(self):
        doc = self._make_doc()
        chunks = chunk_document(doc, case_id="CASE_1", strategy="clause_aware", chunk_size=240, overlap=36)
        idx = BM25Index(chunks)
        hits = idx.search("CCTV USB drive Section 63 BSA certificate", top_k=2)
        self.assertTrue(hits)
        self.assertIn("CCTV", hits[0][0].text)

    def test_sqlite_repository_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = AuditRepository(db_path=tmp_path / "test.db", data_dir=tmp_path)
            doc = self._make_doc()
            repo.upsert_case("CASE_1", "2024-06-30", LegalRegime.LEGACY_IPC)
            repo.save_document("CASE_1", doc)
            chunks = chunk_document(doc, "CASE_1", strategy="clause_aware", chunk_size=256, overlap=32)
            saved = repo.save_chunks(chunks)
            self.assertEqual(saved, len(chunks))
            loaded = repo.load_all_documents()
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].sha256_hash, doc.sha256_hash)

    def test_eval_matrix_runs(self):
        doc = self._make_doc()
        queries = build_eval_queries([doc], per_doc=2)
        self.assertGreaterEqual(len(queries), 1)
        results, _ = evaluate_matrix([doc], strategies=["fixed_char", "clause_aware"], chunk_sizes=[256, 512])
        self.assertEqual(len(results), 4)
        for r in results:
            self.assertGreaterEqual(r.mrr, 0.0)
            self.assertLessEqual(r.mrr, 1.0)
            self.assertGreaterEqual(r.span_integrity_rate, 0.0)
            self.assertLessEqual(r.span_integrity_rate, 1.0)

    def test_verify_span_strict_vs_soft_whitespace(self):
        doc_text = "Pursuant\nto the e-auction notice dated 17.03.2018, the auction took place."
        span = "Pursuant to the e-auction notice dated 17.03.2018, the auction took place."
        ok_strict, kind_strict = verify_span(doc_text, span, mode="strict")
        self.assertFalse(ok_strict)
        self.assertEqual(kind_strict, "NO_MATCH")

        ok_soft, kind_soft = verify_span(doc_text, span, mode="soft_whitespace")
        self.assertTrue(ok_soft)
        self.assertEqual(kind_soft, "SOFT_WHITESPACE")

        ok_exact, kind_exact = verify_span(doc_text, "e-auction notice dated 17.03.2018", mode="strict")
        self.assertTrue(ok_exact)
        self.assertEqual(kind_exact, "EXACT")


if __name__ == "__main__":
    unittest.main()
