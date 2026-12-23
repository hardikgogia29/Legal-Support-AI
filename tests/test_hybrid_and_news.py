"""Tests for Hybrid BM25 + Dense + RRF + Reranker and Tavily adapter."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audit_swarm.hybrid_retrieval import HybridRetriever, RetrievalDoc
from audit_swarm.news_adapter import TavilyNewsAdapter


class TestHybridAndNews(unittest.TestCase):
    def _sample_docs(self):
        return [
            RetrievalDoc(
                doc_id="D1",
                text="Arbitration award dispute regarding contract breach and liquidated damages under Section 74.",
                meta={"legal_regime": "IPC_1860_CrPC_1973_IEA_1872"},
            ),
            RetrievalDoc(
                doc_id="D2",
                text="Electronic evidence CCTV footage admissibility under Section 63 BSA 2023 certificate.",
                meta={"legal_regime": "BNS_2023_BNSS_2023_BSA_2023"},
            ),
            RetrievalDoc(
                doc_id="D3",
                text="SEBI insider trading penalty corporate governance disclosure obligations listed entity.",
                meta={"legal_regime": "BNS_2023_BNSS_2023_BSA_2023"},
            ),
            RetrievalDoc(
                doc_id="D4",
                text="Criminal appeal conviction theft IPC Section 379 witness cross examination contradiction.",
                meta={"legal_regime": "IPC_1860_CrPC_1973_IEA_1872"},
            ),
            RetrievalDoc(
                doc_id="D5",
                text="Insolvency bankruptcy code corporate debtor resolution plan committee of creditors NCLT.",
                meta={"legal_regime": "BNS_2023_BNSS_2023_BSA_2023"},
            ),
        ]

    def test_hybrid_rrf_and_reranker(self):
        ret = HybridRetriever(self._sample_docs(), dense_dims=4)
        for fn in (ret.search_bm25, ret.search_dense, ret.search_hybrid_rrf, ret.search_reranked):
            hits = fn("Section 63 BSA CCTV electronic evidence", top_k=3)
            self.assertTrue(hits)
            self.assertEqual(ret.docs[hits[0][0]].doc_id, "D2")

    def test_tavily_graceful_when_unconfigured(self):
        adapter = TavilyNewsAdapter(api_key="")
        self.assertFalse(adapter.configured)
        res = adapter.search_legal_news("SEBI")
        self.assertFalse(res["live"])
        self.assertEqual(res["status"], "TAVILY_API_KEY_NOT_SET")


if __name__ == "__main__":
    unittest.main()
