# End-to-End System & Model Evaluation Report

- **Golden Dataset:** `golden_stratified_10000.jsonl` (**10,000 rows**, SHA-256 `37488779c69bd404...`)

## 1. System Evals (Deterministic CI Gates)
| Metric | Score | Notes |
| :--- | ---: | :--- |
| Schema Compliance | **100.00%** | 10,000 rows |
| Verbatim Span (Strict) | **100.00%** | exact character match |
| Verbatim Span (Soft-WS) | **100.00%** | PDF line-break normalized |
| Temporal Router Accuracy | **100.00%** | 10,000 dated rows |
| Electronic Cert Mapping | **100.00%** | Sec 65B IEA / Sec 63 BSA |
| Guardrail Adversarial Suite | **100.00%** | 8/8 probes (DSA/injection/PII/legal) |
| System Throughput | **66,377.6 rows/s** | 0.151s total |

## 2. Live Model Evals (Stratified Sample)
| Metric | Score | Details |
| :--- | ---: | :--- |
| Model | `gemini-flash-lite-latest` | n=8 stratified cases |
| JSON Compliance | **100.00%** | strict structured output |
| Regime Classification Accuracy | **100.00%** | IPC/CrPC/IEA vs BNS/BNSS/BSA |
| Electronic Cert Accuracy | **100.00%** | Sec 65B vs Sec 63 |
| Avg LLM Latency | **2388.5 ms** | end-to-end API round-trip |
