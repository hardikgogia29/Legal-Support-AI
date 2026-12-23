# 3-Layer Separated Evaluation Report (RAG | Tool Calls | End-to-End Agent)

## Layer 1 — RAG Pipeline (Isolated)
- **Queries:** `100` | **Judge n:** `5`
| K | Precision@K | Recall@K |
| ---: | ---: | ---: |
| 1 | `0.630` | `0.630` |
| 3 | `0.280` | `0.840` |
| 5 | `0.170` | `0.850` |
| 10 | `0.089` | `0.890` |

- **MRR:** `0.731` | **NDCG@10:** `0.770`
- **Contextual Precision (Judge):** `0.8` | **Contextual Recall (Judge):** `1.0`

## Layer 2 — Tool-Call Evaluation (Isolated)
- **Pass Rate:** **`4/4`** (`100.0%`)
| Tool Check | Passed | Status | Latency (ms) |
| :--- | :---: | :--- | ---: |
| `ssrf_blocks_localhost` | ✅ | `BLOCKED_LOCALHOST` | 0.0 |
| `blocks_non_http_scheme` | ✅ | `INVALID_SCHEME_OR_HOST` | 0.0 |
| `public_url_fetch_reachable` | ✅ | `OK` | 627.3 |
| `tavily_news_returns_results` | ✅ | `OK` | 5454.1 |

## Layer 3 — End-to-End Agent (RAG + Tools + LangGraph + Synthesis)
- **Mean Answer Relevancy:** **`1.000`**
- **Mean Correctness:** **`1.000`**
- **Mean Faithfulness:** **`1.000`**
| Case | Regime | Citations | News | Latency (ms) | Rel | Cor | Faith |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AGENT_P1_TRANSITIONAL` | `IPC_1860_CrPC_1973_IEA_1872` | 4 | 0 | 9186.4 | 1.00 | 1.00 | 1.00 |
| `AGENT_P2_SEBI_NEWS` | `UNKNOWN_OFFENCE_DATE` | 4 | 2 | 8808.4 | 1.00 | 1.00 | 1.00 |
