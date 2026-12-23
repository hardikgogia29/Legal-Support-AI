# 03 — Eval, Retrieval & LangGraph Audit (Hardened State)

**Scope:** `graph.py`, `chat_engine.py`, `hybrid_retrieval.py`, `verification.py`, `eval_unseen.py`, `eval_deepeval.py`, `reports/unseen_eval_report.md`, `reports/hybrid_eval_report.md`

## 1. What Is Genuinely Solid Now
- **Real LangGraph topology (`graph.py`):** Typed `GraphAuditState`, `MemorySaver` checkpointer, conditional branches (`guardrail`, `temporal_router`, `verifier_gate`), and a cyclic edge (`verifier_gate -> extract_verify`).
- **Defensive chat plumbing (`chat_engine.py`):** PII redaction & prompt-injection screening on both query and uploaded doc, SHA-256 doc hashing, persona/domain-aware prompts (avoids forcing IPC/BNS on corporate queries), deterministic LLM fallback, and `OFFENCE_CONTEXT_RE` preferring offence date over FIR date.
- **Hardened span guard (`verification.py`):** Enforces `min_chars=12` and `min_tokens=3`, blocking trivial substring false positives (`"the"`, `"."`).
- **Strict temporal OOD setup (`eval_unseen.py`):** Fits TF-IDF/SVD strictly on `<= 2022` SC judgments (`5,000` docs) and tests on unseen `>= 2024` docs (`500` docs, `491` disjoint queries). Fixed `SECTION_REF_RE` in `hybrid_retrieval.py` avoids bare `ipc`/`bns` boosts.
- **Clean zero-dep LLM judge (`eval_deepeval.py`):** Clamps scores to `[0, 1]`, checks `np.std > 0` before Pearson `r`.

## 2. Remaining Concrete Flaws & Honest Limits
1. **Fake cyclic retry (`graph.py:228-256`):** On `RETRY`, `_extract_verify_node` copies `state["proposed_spans"]` verbatim and skips re-extraction because `not proposed` is false. It re-verifies the exact same rejected spans until `max_retries` and escalates.
2. **Split-brain orchestration (`chat_engine.py:109, 130-270`):** `build_audit_graph()` is called with no `retriever`, `news_adapter`, or `llm_client` (also `news_adapter` is completely unused inside `graph.py:209`). The graph only runs guardrail + temporal routing + empty verify; `chat_engine.py` re-runs date parsing (3×), retrieval, news, LLM synthesis, and verification imperatively outside the graph.
3. **Checkpoint collision & pre-redaction leak (`chat_engine.py:138-141`):** `thread_id = sha256(user_query)[:12]` reuses cached state across different uploaded docs/dates for identical queries. Raw unredacted `uploaded_doc_text[:8000]` is passed to `graph.invoke()` before `redact_pii()` runs at line 169. `temporal_router_node` (`graph.py:84`) lacks `try/except ValueError` on `date.fromisoformat`.
4. **Hybrid retrieval *hurts* top-k precision (`reports/hybrid_eval_report.md`):**
   - `BM25Okapi`: **R@1 `0.855` | MRR `0.862` | NDCG@10 `0.864` | `7.50 ms`**
   - `Hybrid_RRF_Reranked`: R@1 **`0.650` (−20.5 pts)** | MRR **`0.755` (−10.7 pts)** | `14.96 ms` (only beats BM25 at R@10: `0.960` vs `0.870`).
   - Equal RRF weights let weak `Dense_SVD_128` (R@1 `0.270`, MRR `0.381`) drown out BM25. `chat_engine.py:177` uses `search_reranked(top_k=4)`, paying 2× latency for worse top-4 quality. `sec_boost = 0.15` ignores statute identity (`Sec 63` BSA matches `Sec 63` IPC), and there is no regime/date metadata filter.
5. **Brittle verification (`verification.py` & `chat_engine.py:268`):** Substring matching is case/punctuation/hyphenation-sensitive (OCR breaks fail) and cannot detect wrong-context quotes. `chat_engine.py` only checks up to 5 quoted strings (`12-180` chars) against `uploaded_doc_text`, ignoring unquoted claims, precedents, and live news; failed checks never alter or block the response.
6. **Overfitted / underpowered evals (`eval_unseen.py`, `reports/unseen_eval_report.md`):**
   - Red-team `F1 = 1.000` (`0` misses) is on **24** hardcoded probes — clearly non-held-out/tuned-to-test.
   - `eval_strict_temporal_ood_retrieval()` only evaluates standalone `Dense_SVD_128` (`OOD R@1 = 0.279, MRR = 0.381`), **not** `BM25` or `HybridRetriever`.
   - Live extraction groundedness is **`n = 1`** truncated PDF: **`2/3` (`66.7%`) verified** (`0 EXACT`, `2 SOFT_WHITESPACE`, `1 NO_MATCH`).
7. **Self-judging & no retrieval in `eval_deepeval.py`:** Same `GeminiClient` generates and grades answers (no independent judge/gold labels). Feeds `doc.content[:3500]` directly instead of retrieved chunks, and line 7 falsely claims retrieval-vs-judge correlation (actually computes `relevancy↔correctness` and `correctness↔faithfulness`). Default sample is `n = 5`.

## 3. Score: **6.0 / 10**
Solid engineering skeleton and honest failure reporting (`2/3` extraction, `0.279` OOD R@1), but dragged down by a non-functional retry loop, split-brain LangGraph usage, hybrid retrieval losing badly to BM25 at `top_k=4`, and statistically thin/self-judging evals.

## 4. Single Biggest Upgrade Needed
**Wire the real pipeline *into* `build_audit_graph()` with a genuine feedback-driven retry (re-prompting the LLM with the rejected spans) while defaulting `top_k <= 5` retrieval to BM25-weighted fusion (or pure BM25 until a real legal embedding model replaces SVD-128).** That simultaneously fixes the decorative retry loop, eliminates split-brain duplication, restores `~+20 pts` R@1 at `top_k=4`, and makes `eval_unseen` / `eval_deepeval` measure the actual production path.
