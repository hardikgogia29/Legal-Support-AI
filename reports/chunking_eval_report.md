# Chunk-Size & Strategy Evaluation Report (Real Indian Supreme Court Judgments)

- **Corpus:** 10 real 2024 judgments from `s3://indian-supreme-court-judgments`
- **Ground-truth probes:** 50 verbatim legal spans across documents
- **Retriever:** Deterministic BM25Okapi
- **Overlap:** 15%

| Strategy | Chunk Size | Overlap | Chunks | Avg Chars | Recall@1 | Recall@3 | Recall@5 | MRR | Span Integrity | Build (ms) | Query (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_char` | 1024 | 154 | 194 | 1001.5 | 0.640 | 0.780 | 0.860 | **0.721** | 1.000 | 15.2 | 8.7 |
| `recursive_paragraph` | 2048 | 307 | 132 | 1388.8 | 0.600 | 0.840 | 0.900 | **0.720** | 1.000 | 13.8 | 7.0 |
| `fixed_char` | 2048 | 307 | 97 | 1986.2 | 0.600 | 0.800 | 0.900 | **0.714** | 1.000 | 13.7 | 5.1 |
| `recursive_paragraph` | 1024 | 154 | 213 | 875.4 | 0.600 | 0.800 | 0.860 | **0.701** | 1.000 | 15.7 | 10.1 |
| `clause_aware` | 2048 | 307 | 122 | 1586.7 | 0.580 | 0.760 | 0.880 | **0.691** | 0.980 | 15.9 | 6.8 |
| `fixed_char` | 512 | 77 | 385 | 506.0 | 0.620 | 0.740 | 0.780 | **0.680** | 0.980 | 18.2 | 14.9 |
| `clause_aware` | 1024 | 154 | 240 | 796.1 | 0.580 | 0.720 | 0.800 | **0.666** | 0.960 | 17.1 | 10.2 |
| `clause_aware` | 512 | 77 | 453 | 414.8 | 0.580 | 0.720 | 0.780 | **0.663** | 0.940 | 19.0 | 16.4 |
| `fixed_char` | 256 | 38 | 764 | 254.7 | 0.640 | 0.640 | 0.700 | **0.654** | 0.800 | 22.2 | 26.7 |
| `recursive_paragraph` | 512 | 77 | 409 | 467.5 | 0.540 | 0.720 | 0.760 | **0.636** | 1.000 | 17.9 | 15.0 |
| `recursive_paragraph` | 256 | 38 | 783 | 245.9 | 0.580 | 0.680 | 0.700 | **0.627** | 0.780 | 21.9 | 25.2 |
| `clause_aware` | 256 | 38 | 845 | 223.7 | 0.580 | 0.660 | 0.700 | **0.627** | 0.780 | 21.7 | 27.2 |

## Winning Configuration
- **Strategy:** `fixed_char` | **Chunk Size:** `1024` | **Overlap:** `154`
- **MRR:** `0.721` | **Recall@3:** `0.780` | **Span Integrity:** `1.000`
