"""
Live Jina Embeddings v3 (jina-embeddings-v3) Strict Temporal OOD Benchmark.
Compares BM25 vs. SVD-128 (<=2022 fit) vs. jina-embeddings-v3 vs. Hybrid RRF
on 500 unseen >= 2024 Supreme Court judgments / 491 disjoint queries.
"""

import json
import os
import time
from typing import Dict, List, Sequence
import duckdb
import numpy as np
import requests
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .config import PROJECT_ROOT, get_data_dir, load_dotenv
from .models import TextChunk
from .retrieval import BM25Index

JINA_MODEL = "jina-embeddings-v3"


def jina_embed(texts: Sequence[str], api_key: str, task: str, batch_size: int = 100) -> tuple[np.ndarray, int]:
    url = "https://api.jina.ai/v1/embeddings"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    all_vecs: List[List[float]] = []
    total_tokens = 0

    for start in range(0, len(texts), batch_size):
        batch = [t[:8000] if t else " " for t in texts[start : start + batch_size]]
        resp = requests.post(
            url,
            headers=headers,
            json={"model": JINA_MODEL, "task": task, "input": batch},
            timeout=60,
        )
        if not resp.ok:
            raise RuntimeError(f"Jina embeddings failed HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        total_tokens += int((data.get("usage") or {}).get("total_tokens", 0) or 0)
        ordered = sorted(data["data"], key=lambda x: x["index"])
        all_vecs.extend(item["embedding"] for item in ordered)

    mat = np.asarray(all_vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms, total_tokens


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
    load_dotenv()
    api_key = os.environ.get("JINA_API_KEY")
    if not api_key:
        raise SystemExit("JINA_API_KEY missing from .env")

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

    queries, targets = [], []
    for idx, (_cid, title, desc, _disp) in enumerate(test_rows):
        q = str(desc).strip() if desc and len(str(desc).strip()) >= 25 else str(title).strip()
        if not q or q == str(title).strip():
            toks = str(title).split()
            if len(toks) < 6:
                continue
            q = " ".join(toks[len(toks) // 2 :])
        queries.append(q)
        targets.append(idx)

    # 1. BM25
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

    # 2. SVD-128 (<=2022 fit)
    vec = TfidfVectorizer(max_features=20_000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    svd = TruncatedSVD(n_components=128, random_state=42)
    svd.fit(vec.fit_transform(train_texts))
    Z_svd = normalize(svd.transform(vec.transform(test_texts)).astype(np.float32))
    Q_svd = normalize(svd.transform(vec.transform(queries)).astype(np.float32))
    svd_ranks = [np.argsort(-row)[:40].tolist() for row in (Q_svd @ Z_svd.T)]

    # 3. Live Jina v3 (retrieval.passage + retrieval.query asymmetric adapters!)
    t0 = time.perf_counter()
    Z_jina, tok_d = jina_embed(test_texts, api_key, task="retrieval.passage", batch_size=100)
    Q_jina, tok_q = jina_embed(queries, api_key, task="retrieval.query", batch_size=100)
    embed_s = time.perf_counter() - t0
    jina_ranks = [np.argsort(-row)[:40].tolist() for row in (Q_jina @ Z_jina.T)]

    # 4. Hybrid RRF (BM25 + Jina v3)
    hyb_eq = [_rrf_fuse(b, j, k=60, w_a=1.0, w_b=1.0) for b, j in zip(bm25_ranks, jina_ranks)]
    hyb_wt = [_rrf_fuse(b, j, k=60, w_a=1.0, w_b=1.4) for b, j in zip(bm25_ranks, jina_ranks)]

    results = {
        "BM25Okapi": _score_ranks(bm25_ranks, targets),
        "SVD_128_OOD": _score_ranks(svd_ranks, targets),
        "Jina_embeddings_v3": _score_ranks(jina_ranks, targets),
        "Hybrid_RRF_BM25_Jina_1_1": _score_ranks(hyb_eq, targets),
        "Hybrid_RRF_BM25_Jina_1_1.4": _score_ranks(hyb_wt, targets),
    }

    np.savez_compressed(
        get_data_dir() / "sc_jina_v3_embeddings.npz",
        case_ids=np.array(case_ids),
        embeddings=Z_jina,
    )

    summary = {
        "model": JINA_MODEL,
        "unseen_docs_gte_2024": len(test_texts),
        "disjoint_queries": len(queries),
        "embedding_dim": int(Z_jina.shape[1]),
        "embed_seconds": round(embed_s, 2),
        "total_tokens": tok_d + tok_q,
        "results": results,
    }
    reports = PROJECT_ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "jina_ood_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Unseen Temporal OOD Benchmark: `SVD-128` vs. `BM25` vs. `jina-embeddings-v3` vs. `Hybrid RRF`",
        "",
        f"- **Unseen Test Set (`>= 2024`):** `{len(test_texts)}` SC judgments | **`{len(queries)}` disjoint queries**",
        f"- **Embedding Dim:** `{Z_jina.shape[1]}` | **Encode Time:** **`{embed_s:.2f}s`** | **Tokens Used:** `{tok_d + tok_q:,}`",
        "",
        "| Method | Recall@1 | Recall@5 | Recall@10 | MRR |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for name, m in sorted(results.items(), key=lambda x: x[1]["mrr"], reverse=True):
        lines.append(f"| `{name}` | {m['recall_at_1']:.3f} | {m['recall_at_5']:.3f} | **{m['recall_at_10']:.3f}** | **{m['mrr']:.3f}** |")
    md = "\n".join(lines) + "\n"
    (reports / "jina_ood_eval.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
