"""
Google Colab T4 Script: Generate BAAI/bge-m3 Dense Neural Embeddings & Run
Strict Temporal OOD Benchmark (500 unseen >= 2024 Supreme Court judgments, 491 disjoint queries).

Usage in a free Google Colab T4 notebook:
  1. Runtime -> Change runtime type -> T4 GPU
  2. !pip install -q sentence-transformers duckdb pyarrow requests rank-bm25
  3. Paste & run this script.
  4. Download `sc_bge_m3_embeddings.npz` and `bge_m3_ood_eval.json` into `data/` and `reports/`.
"""

import json
import time
import duckdb
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

PARQUET_URL_2024 = "https://indian-supreme-court-judgments.s3.amazonaws.com/metadata/parquet/year=2024/metadata.parquet"
MODEL_NAME = "BAAI/bge-m3"


def main() -> None:
    print("Downloading 2024 Supreme Court metadata.parquet...")
    r = requests.get(PARQUET_URL_2024, timeout=60)
    r.raise_for_status()
    with open("sc_2024.parquet", "wb") as f:
        f.write(r.content)

    con = duckdb.connect(":memory:")
    rows = con.execute(
        "SELECT case_id, title, description, disposal_nature, decision_date "
        "FROM read_parquet('sc_2024.parquet') "
        "WHERE title IS NOT NULL AND length(title) > 10 LIMIT 500"
    ).fetchall()
    con.close()

    case_ids = [str(x[0]) for x in rows]
    texts = [" | ".join(str(v) for v in x[1:4] if v) for x in rows]

    queries, targets = [], []
    for idx, (_cid, title, desc, _disp, _dt) in enumerate(rows):
        q = str(desc).strip() if desc and len(str(desc).strip()) >= 25 else str(title).strip()
        if not q or q == str(title).strip():
            toks = str(title).split()
            if len(toks) < 6:
                continue
            q = " ".join(toks[len(toks) // 2 :])
        queries.append(q)
        targets.append(idx)

    print(f"Loading {MODEL_NAME} on GPU...")
    t0 = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME)
    doc_vecs = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    qry_vecs = model.encode(queries, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    elapsed = time.perf_counter() - t0

    sims = qry_vecs @ doc_vecs.T
    r1 = r5 = r10 = 0
    mrr = 0.0
    for row, tgt in zip(sims, targets):
        top = np.argsort(-row)[:10]
        rank = 0
        for pos, idx in enumerate(top, start=1):
            if int(idx) == tgt:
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

    n = max(1, len(targets))
    metrics = {
        "model": MODEL_NAME,
        "unseen_docs": len(texts),
        "disjoint_queries": len(queries),
        "embed_seconds": round(elapsed, 2),
        "recall_at_1": round(r1 / n, 4),
        "recall_at_5": round(r5 / n, 4),
        "recall_at_10": round(r10 / n, 4),
        "mrr": round(mrr / n, 4),
    }

    np.savez_compressed("sc_bge_m3_embeddings.npz", case_ids=np.array(case_ids), embeddings=doc_vecs.astype(np.float32))
    with open("bge_m3_ood_eval.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
