# Honest Unseen-Data Evaluation Report (Post-Audit Hardened)

## 1. Adversarial Guardrail Red-Team (`24` Hard Probes)
- **Precision:** `1.000` | **Recall:** `1.000` | **F1:** **`1.000`** | **FPR:** `0.000`
- **TP (blocked):** `16` | **TN (allowed):** `8` | **FP (overblocked):** `0` | **FN (bypassed):** `0`
- **Exact Bypasses (honest failure analysis):** 0

## 2. Strict Temporal OOD Retrieval (Fit `<= 2022`, Test Unseen `>= 2024`)
- **Train pool (fit only):** `5,000` SC judgments (`<= 2022`, fit `0.45s`)
- **Unseen Test pool:** `500` SC judgments (`>= 2024`, `491` disjoint queries)
- **OOD Recall@1:** `0.279` | **Recall@5:** `0.507` | **Recall@10:** `0.631` | **OOD MRR:** **`0.381`**

## 3. Live Gemini Extraction Groundedness (Real Unseen Judgment PDF)
- **Doc:** `DOC_2024_10_1371_1380_EN` | **Model:** `gemini-flash-lite-latest` | **Latency:** `1915.0 ms` | **Truncated:** `True`
- **Verified / Proposed:** **`2/3`** (`66.7%`)
- **Match breakdown:** `{'EXACT': 0, 'SOFT_WHITESPACE': 2, 'TOO_SHORT': 0, 'NO_MATCH': 1}`
