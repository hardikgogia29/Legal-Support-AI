"""
Strict Temporal OOD Benchmark: SVD-128 vs. BM25 vs. OpenAI text-embedding-3-small vs. Hybrid RRF.
Evaluates strictly on UNSEEN 2024+ Supreme Court judgments using disjoint queries
(identical protocol to eval_unseen.py for an honest apples-to-apples comparison!).
"""

import json
import time
from typing import Dict, List
import duckdb
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .config import PROJECT_ROOT, get_data_dir
from .models import TextChunk
from .openai_embeddings import OpenAIEmbedder
from .retrieval import BM25Index


def _score_ranks(rank_lists: List[List[int]], targets: List[int]) -> Dict[str, float]:
    r1 = r5 = r10 = 0
    mrr = 0.0
    n = max(1, len(targets))
    for ranked, tgt in zip(rank_lists, targets):
        rank = 0
        for pos, idx in enumerate(ranked[:10], start=1):
            if idx == tgt:
                rank = pos
                break
        if rank == 1:
            r1 += 1
        if 1 <= rank <= 5:
            r5 += 1
        if 1 <= rank <= 10:
            r10 += 1
        if rank > 0:
            mrr += 1.0 / rank
    return {
        "recall_at_1": round(r1 / n, 4),
        "recall_at_5": round(r5 / n, 4),
        "recall_at_10": round(r10 / n, 4),
        "mrr": round(mrr / n, 4),
    }


def _rrf_fuse(list_a: List[int], list_b: List[int], k: int = 60, w_a: float = 1.0, w_b: float = 1.0) -> List[int]:
    scores: Dict[int, float] = {}
    for rank, idx in enumerate(list_a[:40], start=1):
        scores[idx] = scores.get(idx, 0.0) + w_a / (k + rank)
    for rank, idx in enumerate(list_b[:40], start=1):
        scores[idx] = scores.get(idx, 0.0) + w_b / (k + rank)
    return [i for i, _s in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def main() -> None:
    db_path = get_data_dir() / "sc_catalog.duckdb"
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        train_rows = con.execute(
            "SELECT title, description, disposal_nature FROM judgments_catalog "
            "WHERE TRY_CAST(year AS INT) <= 2022 AND title IS NOT NULL AND length(title) > 10 LIMIT 5000"
        ).fetchall()
        test_rows = con.execute(
            "SELECT title, description, disposal_nature FROM judgments_catalog "
            "WHERE TRY_CAST(year AS INT) >= 2024 AND title IS NOT NULL AND length(title) > 10 LIMIT 500"
        ).fetchall()
    finally:
        con.close()

    train_texts = [" | ".join(str(x) for x in r if x) for r in train_rows]
    test_texts = [" | ".join(str(x) for x in r if x) for r in test_rows]

    queries: List[str] = []
    targets: List[int] = []
    for idx, (title, desc, _disp) in enumerate(test_rows):
        q = str(desc).strip() if desc and len(str(desc).strip()) >= 25 else str(title).strip()
        if not q or q == str(title).strip():
            toks = str(title).split()
            if len(toks) < 6:
                continue
            q = " ".join(toks[len(toks) // 2 :])
        queries.append(q)
        targets.append(idx)

    # 1. BM25Okapi
    chunks = [
        TextChunk(
            chunk_id=str(i), doc_id=str(i), case_id=str(i), strategy="meta",
            chunk_size=len(t), overlap=0, chunk_index=0, start_char=0, end_char=len(t),
            text=t, sha256_hash="",
        )
        for i, t in enumerate(test_texts)
    ]
    bm25 = BM25Index(chunks)
    bm25_ranks = [[int(c.chunk_id) for c, _s in bm25.search(q, top_k=40)] for q in queries]

    # 2. SVD-128 (fit strictly on <= 2022)
    vec = TfidfVectorizer(max_features=20_000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    svd = TruncatedSVD(n_components=128, random_state=42)
    svd.fit(vec.fit_transform(train_texts))
    Z_test_svd = normalize(svd.transform(vec.transform(test_texts)).astype(np.float32))
    Q_svd = normalize(svd.transform(vec.transform(queries)).astype(np.float32))
    sims_svd = Q_svd @ Z_test_svd.T
    svd_ranks = [np.argsort(-row)[:40].tolist() for row in sims_svd]

    # 3. OpenAI text-embedding-3-small (zero-shot dense neural embeddings!)
    t0 = time.perf_counter()
    embedder = OpenAIEmbedder(model="text-embedding-3-small")
    Z_test_oa = embedder.embed_texts(test_texts, batch_size=100)
    Q_oa = embedder.embed_texts(queries, batch_size=100)
    embed_s = time.perf_counter() - t0
    sims_oa = Q_oa @ Z_test_oa.T
    oa_ranks = [np.argsort(-row)[:40].tolist() for row in sims_oa]

    # 4. Hybrid RRF (BM25 + OpenAI text-embedding-3-small)
    hybrid_eq = [_rrf_fuse(b, o, k=60, w_a=1.0, w_b=1.0) for b, o in zip(bm25_ranks, oa_ranks)]
    hybrid_wt = [_rrf_fuse(b, o, k=60, w_a=1.0, w_b=1.3) for b, o in zip(bm25_ranks, oa_ranks)]

    results = {
        "BM25Okapi": _score_ranks(bm25_ranks, targets),
        "SVD_128_OOD": _score_ranks(svd_ranks, targets),
        "OpenAI_text_embedding_3_small": _score_ranks(oa_ranks, targets),
        "Hybrid_RRF_BM25_OpenAI_1_1": _score_ranks(hybrid_eq, targets),
        "Hybrid_RRF_BM25_OpenAI_1_1.3": _score_ranks(hybrid_wt, targets),
    }

    summary = {
        "unseen_test_docs_gte_2024": len(test_texts),
        "disjoint_queries": len(queries),
        "openai_embed_seconds": round(embed_s, 2),
        "openai_total_tokens": embedder.total_tokens_used,
        "openai_est_cost_usd": round((embedder.total_tokens_used / 1_000_000.0) * 0.02, 5),
        "results": results,
    }

    out = PROJECT_ROOT / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "openai_ood_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Unseen Temporal OOD Benchmark: SVD-128 vs. BM25 vs. OpenAI `text-embedding-3-small`",
        "",
        f"- **Unseen Test Set (`>= 2024`):** `{len(test_texts)}` SC judgments | **`{len(queries)}` disjoint queries**",
        f"- **OpenAI Embedding Time:** `{embed_s:.2f}s` | **Tokens:** `{embedder.total_tokens_used:,}` | **Est. Cost:** `${summary['openai_est_cost_usd']:.5f}`",
        "",
        "| Method | Recall@1 | Recall@5 | Recall@10 | MRR |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for name, m in sorted(results.items(), key=lambda x: x[1]["mrr"], reverse=True):
        lines.append(f"| `{name}` | {m['recall_at_1']:.3f} | {m['recall_at_5']:.3f} | **{m['recall_at_10']:.3f}** | **{m['mrr']:.3f}** |")
    md = "\n".join(lines) + "\n"
    (out / "openai_ood_eval.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
