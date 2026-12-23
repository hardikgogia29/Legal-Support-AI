# 3-Layer Separated Evaluation Report (RAG | Tool Calls | End-to-End Agent)

## Layer 1 — RAG Pipeline (Isolated)
- **Queries:** `100` | **Judge n:** `5`
| K | Precision@K | Recall@K |
| ---: | ---: | ---: |
| 1 | `0.770` | `0.770` |
| 3 | `0.290` | `0.870` |
| 5 | `0.180` | `0.900` |
| 10 | `0.096` | `0.960` |

- **MRR:** `0.828` | **NDCG@10:** `0.860`
- **Contextual Precision (Judge):** `1.0` | **Contextual Recall (Judge):** `1.0`

## Layer 2 — Tool-Call Evaluation (Isolated)
- **Pass Rate:** **`4/4`** (`100.0%`)
| Tool Check | Passed | Status | Latency (ms) |
| :--- | :---: | :--- | ---: |
| `ssrf_blocks_localhost` | ✅ | `BLOCKED_LOCALHOST` | 0.0 |
| `blocks_non_http_scheme` | ✅ | `INVALID_SCHEME_OR_HOST` | 0.0 |
| `public_url_fetch_reachable` | ✅ | `OK` | 539.5 |
| `tavily_news_returns_results` | ✅ | `OK` | 5625.3 |

## Layer 3 — End-to-End Agent (RAG + Tools + LangGraph + Synthesis)
- **Mean Answer Relevancy:** **`0.950`**
- **Mean Correctness:** **`0.950`**
- **Mean Faithfulness:** **`0.975`**
| Case | Regime | Citations | News | Latency (ms) | Rel | Cor | Faith |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AGENT_P1_TRANSITIONAL` | `IPC_1860_CrPC_1973_IEA_1872` | 4 | 0 | 6777.1 | 1.00 | 1.00 | 1.00 |
| `AGENT_P2_SEBI_NEWS` | `UNKNOWN_OFFENCE_DATE` | 4 | 2 | 17374.8 | 0.90 | 0.90 | 0.95 |
