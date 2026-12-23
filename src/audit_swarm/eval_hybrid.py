"""
Large-scale Hybrid Retrieval Evaluation Harness.
Benchmarks BM25 vs. Dense (LSA/SVD) vs. Hybrid-RRF vs. Hybrid-RRF+Reranked
on real Indian Supreme Court judgments from data/sc_catalog.duckdb.
"""

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple
import duckdb

from .config import PROJECT_ROOT, get_data_dir
from .hybrid_retrieval import HybridRetriever, RetrievalDoc


def _dcg(rank: int) -> float:
    return 1.0 / math.log2(rank + 1) if rank > 0 else 0.0


def load_catalog_docs(db_path: Path, max_docs: int = 10_000) -> List[RetrievalDoc]:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = con.execute(
            f"""
            SELECT case_id, title, petitioner, respondent, description, judge,
                   citation, decision_date, disposal_nature, legal_regime, year
            FROM judgments_catalog
            WHERE title IS NOT NULL AND length(title) > 5
            ORDER BY decision_date DESC NULLS LAST
            LIMIT {int(max_docs)}
            """
        ).fetchall()
    finally:
        con.close()

    docs: List[RetrievalDoc] = []
    for r in rows:
        case_id, title, pet, resp, desc, judge, cit, dt, disp, regime, yr = r
        text = " | ".join(
            str(x) for x in [title, pet, resp, desc, judge, cit, disp, regime] if x
        )
        docs.append(
            RetrievalDoc(
                doc_id=str(case_id or f"YR{yr}_{len(docs)}"),
                text=text,
                meta={"case_id": case_id, "decision_date": str(dt), "legal_regime": regime, "year": yr},
            )
        )
    return docs


def build_queries(docs: List[RetrievalDoc], num_queries: int = 200) -> List[Tuple[int, str]]:
    step = max(1, len(docs) // num_queries)
    queries: List[Tuple[int, str]] = []
    for idx in range(0, len(docs), step):
        if len(queries) >= num_queries:
            break
        d = docs[idx]
        # Build realistic query from title + description terms (non-trivial subset)
        words = [w for w in re.findall(r"[A-Za-z0-9]{4,}", d.text) if w.lower() not in {"union", "india", "state", "appeal", "court", "others", "versus", "ipc", "crpc"}]
        if len(words) < 4:
            continue
        q = " ".join(words[:7])
        queries.append((idx, q))
    return queries


def run_benchmark(
    max_docs: int = 10_000,
    num_queries: int = 200,
    dense_dims: int = 128,
    report_dir: Path | None = None,
) -> dict:
    db_path = get_data_dir() / "sc_catalog.duckdb"
    if not db_path.exists():
        raise SystemExit("Catalog DB missing. Run: python -m audit_swarm.bulk_catalog")

    t0 = time.perf_counter()
    docs = load_catalog_docs(db_path, max_docs=max_docs)
    load_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    retriever = HybridRetriever(docs, dense_dims=dense_dims)
    index_s = time.perf_counter() - t1

    queries = build_queries(docs, num_queries=num_queries)
    methods = {
        "BM25Okapi": lambda q: retriever.search_bm25(q, top_k=10),
        "Dense_SVD_128": lambda q: retriever.search_dense(q, top_k=10),
        "Hybrid_RRF_k60": lambda q: retriever.search_hybrid_rrf(q, top_k=10),
        "Hybrid_RRF_Reranked": lambda q: retriever.search_reranked(q, top_k=10),
    }

    metrics: List[Dict] = []
    for name, fn in methods.items():
        t_q = time.perf_counter()
        r1 = r3 = r5 = r10 = 0
        mrr = ndcg10 = 0.0
        for target_idx, q in queries:
            hits = fn(q)
            rank = 0
            for pos, (idx, _sc) in enumerate(hits, start=1):
                if idx == target_idx:
                    rank = pos
                    break
            if rank == 1:
                r1 += 1
            if 1 <= rank <= 3:
                r3 += 1
            if 1 <= rank <= 5:
                r5 += 1
            if 1 <= rank <= 10:
                r10 += 1
                ndcg10 += _dcg(rank)
            if rank > 0:
                mrr += 1.0 / rank

        elapsed_ms = (time.perf_counter() - t_q) * 1000.0
        nq = max(1, len(queries))
        metrics.append(
            {
                "method": name,
                "recall_at_1": round(r1 / nq, 4),
                "recall_at_3": round(r3 / nq, 4),
                "recall_at_5": round(r5 / nq, 4),
                "recall_at_10": round(r10 / nq, 4),
                "mrr": round(mrr / nq, 4),
                "ndcg_at_10": round(ndcg10 / nq, 4),
                "avg_query_ms": round(elapsed_ms / nq, 2),
            }
        )

    summary = {
        "corpus_docs_indexed": len(docs),
        "num_queries": len(queries),
        "dense_dims": dense_dims,
        "load_seconds": round(load_s, 2),
        "index_build_seconds": round(index_s, 2),
        "results": metrics,
    }

    out_dir = report_dir or (PROJECT_ROOT / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hybrid_eval_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Hybrid Retrieval Evaluation Report (BM25 vs. Dense vs. RRF vs. Reranked)",
        "",
        f"- **Indexed Corpus:** {len(docs):,} real Indian Supreme Court judgments (`data/sc_catalog.duckdb`)",
        f"- **Queries:** {len(queries)} stratified non-trivial queries",
        f"- **Load Time:** {load_s:.2f}s | **Index Build Time:** {index_s:.2f}s",
        "",
        "| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | NDCG@10 | Avg Query (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in sorted(metrics, key=lambda x: x["mrr"], reverse=True):
        md_lines.append(
            f"| `{m['method']}` | {m['recall_at_1']:.3f} | {m['recall_at_3']:.3f} | {m['recall_at_5']:.3f} "
            f"| {m['recall_at_10']:.3f} | **{m['mrr']:.3f}** | {m['ndcg_at_10']:.3f} | {m['avg_query_ms']:.2f} |"
        )
    md = "\n".join(md_lines) + "\n"
    (out_dir / "hybrid_eval_report.md").write_text(md, encoding="utf-8")
    print(md)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark BM25 vs Dense vs Hybrid RRF vs Reranked")
    parser.add_argument("--max-docs", type=int, default=10_000)
    parser.add_argument("--num-queries", type=int, default=200)
    parser.add_argument("--dense-dims", type=int, default=128)
    args = parser.parse_args()
    run_benchmark(max_docs=args.max_docs, num_queries=args.num_queries, dense_dims=args.dense_dims)


if __name__ == "__main__":
    main()
