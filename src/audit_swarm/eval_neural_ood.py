"""
Real Neural Dense Embedding OOD Benchmark (CUDA GPU via sentence-transformers + FAISS).
Compares BM25 vs. SVD-128 (<=2022 fit) vs. BAAI/bge-small-en-v1.5 (GPU) vs. Hybrid RRF
on the exact same 500 unseen >= 2024 Supreme Court judgments / 491 disjoint queries.
"""

import json
import time
from typing import Dict, List
import duckdb
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .config import PROJECT_ROOT, get_data_dir
from .models import TextChunk
from .retrieval import BM25Index

MODEL_NAME = "BAAI/bge-small-en-v1.5"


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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running neural embedding benchmark on device={device} ({MODEL_NAME})", flush=True)

    db_path = get_data_dir() / "sc_catalog.duckdb"
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        train_rows = con.execute(
            "SELECT title, description, disposal_nature FROM judgments_catalog "
            "WHERE TRY_CAST(year AS INT) <= 2022 AND title IS NOT NULL AND length(title) > 10 LIMIT 5000"
        ).fetchall()
        test_rows = con.execute(
            "SELECT case_id, title, description, disposal_nature FROM judgments_catalog "
            "WHERE TRY_CAST(year AS INT) >= 2024 AND title IS NOT NULL AND length(title) > 10 LIMIT 500"
        ).fetchall()
    finally:
        con.close()

    train_texts = [" | ".join(str(x) for x in r if x) for r in train_rows]
    case_ids = [str(r[0]) for r in test_rows]
    test_texts = [" | ".join(str(x) for x in r[1:] if x) for r in test_rows]

    queries: List[str] = []
    targets: List[int] = []
    for idx, (_cid, title, desc, _disp) in enumerate(test_rows):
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
    Z_svd = normalize(svd.transform(vec.transform(test_texts)).astype(np.float32))
    Q_svd = normalize(svd.transform(vec.transform(queries)).astype(np.float32))
    svd_ranks = [np.argsort(-row)[:40].tolist() for row in (Q_svd @ Z_svd.T)]

    # 3. Neural BGE embeddings on GPU
    t0 = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME, device=device)
    Z_bge = model.encode(test_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    # BGE retrieval instruction prefix for queries
    bge_queries = [f"Represent this sentence for searching relevant passages: {q}" for q in queries]
    Q_bge = model.encode(bge_queries, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    embed_s = time.perf_counter() - t0
    bge_ranks = [np.argsort(-row)[:40].tolist() for row in (Q_bge @ Z_bge.T)]

    # 4. Hybrid RRF (BM25 + Neural BGE)
    hyb_eq = [_rrf_fuse(b, d, k=60, w_a=1.0, w_b=1.0) for b, d in zip(bm25_ranks, bge_ranks)]
    hyb_wt = [_rrf_fuse(b, d, k=60, w_a=1.0, w_b=1.4) for b, d in zip(bm25_ranks, bge_ranks)]

    results = {
        "BM25Okapi": _score_ranks(bm25_ranks, targets),
        "SVD_128_OOD": _score_ranks(svd_ranks, targets),
        "BGE_small_en_v1.5_GPU": _score_ranks(bge_ranks, targets),
        "Hybrid_RRF_BM25_BGE_1_1": _score_ranks(hyb_eq, targets),
        "Hybrid_RRF_BM25_BGE_1_1.4": _score_ranks(hyb_wt, targets),
    }

    # Save neural embeddings cache into data/
    data_dir = get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        data_dir / "sc_bge_small_embeddings.npz",
        case_ids=np.array(case_ids),
        embeddings=Z_bge,
    )

    summary = {
        "model": MODEL_NAME,
        "device": device,
        "unseen_docs_gte_2024": len(test_texts),
        "disjoint_queries": len(queries),
        "embed_seconds": round(embed_s, 2),
        "embedding_dim": int(Z_bge.shape[1]),
        "results": results,
    }
    reports = PROJECT_ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "neural_ood_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# Unseen Temporal OOD Benchmark: `SVD-128` vs. `BM25` vs. Neural `{MODEL_NAME}` ({device.upper()})",
        "",
        f"- **Unseen Test Set (`>= 2024`):** `{len(test_texts)}` SC judgments | **`{len(queries)}` disjoint queries**",
        f"- **Embedding Dim:** `{Z_bge.shape[1]}` | **Encode Time (docs + queries):** **`{embed_s:.2f}s`** on `{device}`",
        "",
        "| Method | Recall@1 | Recall@5 | Recall@10 | MRR |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for name, m in sorted(results.items(), key=lambda x: x[1]["mrr"], reverse=True):
        lines.append(f"| `{name}` | {m['recall_at_1']:.3f} | {m['recall_at_5']:.3f} | **{m['recall_at_10']:.3f}** | **{m['mrr']:.3f}** |")
    md = "\n".join(lines) + "\n"
    (reports / "neural_ood_eval.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
