# 20,000-Row Live System Latency & Throughput Benchmark

- **Rows Evaluated:** 20,000 real High Court judgments (from `10.09M` DuckDB/Parquet view)
- **DuckDB Load:** `0.100s` | **Total Pipeline Time:** `0.622s`
- **Sustained Throughput:** **`32,139.7 rows/sec`**

| Stage | p50 (ms) | p95 (ms) | p99 (ms) |
| :--- | ---: | ---: | ---: |
| Guardrails (domain + injection + PII) | 0.0201 | 0.0311 | 0.0475 |
| Verbatim Span Verifier | 0.0005 | 0.0008 | 0.0016 |
| Temporal Statutory Router | 0.0066 | 0.0100 | 0.0221 |
| **End-to-End per Row** | **0.0281** | **0.0424** | **0.0796** |

- **Verbatim Pass Rate:** `100.00%` | **Temporal Router Accuracy:** `100.00%` | **Guardrail Allow Rate:** `100.00%`
