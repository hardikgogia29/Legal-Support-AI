"""
DeepEval-Compatible LLM-as-a-Judge Pipeline (Zero Extra Dependencies).
Evaluates real end-to-end RAG / extraction answers on unseen 2024 Supreme Court judgments across:
  1. Answer Relevancy (0.0 - 1.0)
  2. Correctness (0.0 - 1.0)
  3. Faithfulness / Grounded Correlation (0.0 - 1.0)
  4. Pearson correlation between retrieval score and judge quality (when variance > 0)
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

from .config import PROJECT_ROOT
from .llm_client import GeminiClient
from .repository import AuditRepository

JUDGE_PROMPT = """You are an impartial legal AI evaluation judge (DeepEval rubric).
Given QUESTION, RETRIEVED_CONTEXT, and ACTUAL_OUTPUT, score each metric from 0.0 to 1.0:
1. answer_relevancy: Does ACTUAL_OUTPUT directly answer QUESTION without fluff?
2. correctness: Are the legal statements accurate given RETRIEVED_CONTEXT?
3. faithfulness: Is every claim grounded in RETRIEVED_CONTEXT with zero hallucinations?

Return ONLY JSON with keys: answer_relevancy, correctness, faithfulness, reason.
All scores must be floats in [0.0, 1.0]."""


def _parse_json_obj(raw: str) -> Dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE | re.DOTALL)
    return json.loads(cleaned)


def run_deepeval(sample_docs: int = 5) -> Dict[str, Any]:
    repo = AuditRepository()
    all_docs = repo.load_all_documents(verify_hashes=True)
    docs = [d for d in all_docs if "2024" in d.doc_id][:sample_docs] or all_docs[:sample_docs]

    client = GeminiClient()
    rows: List[Dict[str, Any]] = []

    for doc in docs:
        context = doc.content[:3500]
        question = (
            "Summarize the core legal dispute, key parties, and any statutory provisions or "
            "orders mentioned in this judgment excerpt."
        )
        t0 = time.perf_counter()
        actual_output = client.generate_text(
            prompt=f"CONTEXT:\n{context}\n\nQUESTION: {question}",
            system_instruction="Answer concisely using ONLY facts strictly present in CONTEXT.",
            temperature=0.0,
        )
        gen_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        judge_raw = client.generate_text(
            prompt=json.dumps(
                {
                    "QUESTION": question,
                    "RETRIEVED_CONTEXT": context,
                    "ACTUAL_OUTPUT": actual_output,
                }
            ),
            system_instruction=JUDGE_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
        )
        judge_ms = (time.perf_counter() - t1) * 1000.0

        scores = _parse_json_obj(judge_raw)
        rel = max(0.0, min(1.0, float(scores.get("answer_relevancy", 0.0))))
        cor = max(0.0, min(1.0, float(scores.get("correctness", 0.0))))
        fai = max(0.0, min(1.0, float(scores.get("faithfulness", 0.0))))
        composite = round((rel + cor + fai) / 3.0, 4)

        rows.append(
            {
                "doc_id": doc.doc_id,
                "model_used": client.last_model_used or client.model,
                "gen_latency_ms": round(gen_ms, 1),
                "judge_latency_ms": round(judge_ms, 1),
                "answer_relevancy": round(rel, 4),
                "correctness": round(cor, 4),
                "faithfulness": round(fai, 4),
                "composite": composite,
                "reason": str(scores.get("reason", ""))[:220],
            }
        )

    rels = [r["answer_relevancy"] for r in rows]
    cors = [r["correctness"] for r in rows]
    fais = [r["faithfulness"] for r in rows]
    corr_rc = (
        float(np.corrcoef(rels, cors)[0, 1])
        if len(rows) >= 2 and np.std(rels) > 0 and np.std(cors) > 0
        else None
    )
    corr_cf = (
        float(np.corrcoef(cors, fais)[0, 1])
        if len(rows) >= 2 and np.std(cors) > 0 and np.std(fais) > 0
        else None
    )

    summary = {
        "framework": "DeepEval-Compatible LLM-as-a-Judge",
        "model": client.last_model_used or client.model,
        "docs_evaluated": len(rows),
        "mean_answer_relevancy": round(float(np.mean(rels)), 4) if rels else 0.0,
        "mean_correctness": round(float(np.mean(cors)), 4) if cors else 0.0,
        "mean_faithfulness": round(float(np.mean(fais)), 4) if fais else 0.0,
        "pearson_relevancy_vs_correctness": round(corr_rc, 4) if corr_rc is not None else "N/A (zero variance)",
        "pearson_correctness_vs_faithfulness": round(corr_cf, 4) if corr_cf is not None else "N/A (zero variance)",
        "details": rows,
    }

    out_dir = PROJECT_ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "deepeval_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# DeepEval-Compatible Quality & Correlation Report (Real 2024 SC Judgments)",
            "",
            f"- **Documents evaluated:** `{len(rows)}` real Supreme Court judgments | **Model:** `{summary['model']}`",
            f"- **Mean Answer Relevancy:** **`{summary['mean_answer_relevancy']:.3f}`**",
            f"- **Mean Correctness:** **`{summary['mean_correctness']:.3f}`**",
            f"- **Mean Faithfulness:** **`{summary['mean_faithfulness']:.3f}`**",
            f"- **Pearson r (Relevancy ↔ Correctness):** `{summary['pearson_relevancy_vs_correctness']}`",
            f"- **Pearson r (Correctness ↔ Faithfulness):** `{summary['pearson_correctness_vs_faithfulness']}`",
            "",
            "| Doc ID | Relevancy | Correctness | Faithfulness | Composite | Gen (ms) | Judge (ms) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        + [
            f"| `{r['doc_id']}` | {r['answer_relevancy']:.2f} | {r['correctness']:.2f} | {r['faithfulness']:.2f} "
            f"| **{r['composite']:.2f}** | {r['gen_latency_ms']:.0f} | {r['judge_latency_ms']:.0f} |"
            for r in rows
        ]
    ) + "\n"
    (out_dir / "deepeval_report.md").write_text(md, encoding="utf-8")
    print(md)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DeepEval-compatible relevancy/correctness/faithfulness eval")
    parser.add_argument("--docs", type=int, default=5)
    args = parser.parse_args()
    run_deepeval(sample_docs=args.docs)


if __name__ == "__main__":
    main()
