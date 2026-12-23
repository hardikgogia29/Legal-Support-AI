# Hybrid Retrieval Evaluation Report (BM25 vs. Dense vs. RRF vs. Reranked)

- **Indexed Corpus:** 10,000 real Indian Supreme Court judgments (`data/sc_catalog.duckdb`)
- **Queries:** 200 stratified non-trivial queries
- **Load Time:** 0.11s | **Index Build Time:** 1.37s

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | NDCG@10 | Avg Query (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BM25Okapi` | 0.855 | 0.870 | 0.870 | 0.870 | **0.862** | 0.864 | 7.50 |
| `Hybrid_RRF_Reranked` | 0.650 | 0.830 | 0.870 | 0.960 | **0.755** | 0.804 | 14.96 |
| `Hybrid_RRF_k60` | 0.310 | 0.545 | 0.665 | 0.790 | **0.454** | 0.534 | 14.23 |
| `Dense_SVD_128` | 0.270 | 0.425 | 0.520 | 0.665 | **0.381** | 0.448 | 6.31 |
