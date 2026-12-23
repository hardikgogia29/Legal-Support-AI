# Unseen Temporal OOD Benchmark: `SVD-128` vs. `BM25` vs. `jina-embeddings-v3` vs. `Hybrid RRF`

- **Unseen Test Set (`>= 2024`):** `500` SC judgments | **`491` disjoint queries**
- **Embedding Dim:** `1024` | **Encode Time:** **`27.21s`** | **Tokens Used:** `57,778`

| Method | Recall@1 | Recall@5 | Recall@10 | MRR |
| :--- | ---: | ---: | ---: | ---: |
| `BM25Okapi` | 0.768 | 0.935 | **0.967** | **0.838** |
| `Hybrid_RRF_BM25_Jina_1_1` | 0.690 | 0.864 | **0.921** | **0.761** |
| `Hybrid_RRF_BM25_Jina_1_1.4` | 0.668 | 0.851 | **0.892** | **0.741** |
| `Jina_embeddings_v3` | 0.511 | 0.723 | **0.798** | **0.598** |
| `SVD_128_OOD` | 0.279 | 0.507 | **0.631** | **0.381** |
