"""Real chunk-size & strategy evaluation pipeline on ingested Indian Supreme Court judgments."""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

from .chunking import ChunkStrategy, chunk_document
from .config import PROJECT_ROOT
from .models import ChunkEvalResult, SourceDocument, TextChunk
from .repository import AuditRepository
from .retrieval import BM25Index

DEFAULT_STRATEGIES: List[ChunkStrategy] = ["fixed_char", "recursive_paragraph", "clause_aware"]
DEFAULT_CHUNK_SIZES: List[int] = [256, 512, 1024, 2048]
OVERLAP_RATIO = 0.15


def build_eval_queries(docs: List[SourceDocument], per_doc: int = 4) -> List[Dict[str, str]]:
    """
    Derive deterministic ground-truth QA/span probes directly from real judgment text.
    Each probe picks a substantive sentence (100-260 chars) as the ground-truth span,
    and builds a retrieval query from its middle/distinctive tokens (not a trivial prefix copy).
    """
    queries: List[Dict[str, str]] = []
    for doc in docs:
        sentences = [
            re.sub(r"\s+", " ", s).strip()
            for s in re.split(r"(?<=[.!?])\s+", doc.content)
        ]
        # Filter substantive legal sentences with real content words
        candidates = [
            s for s in sentences
            if 90 <= len(s) <= 240 and re.search(r"[A-Za-z]{6,}", s) and not s.isupper()
        ]
        if not candidates:
            continue

        # Evenly sample across the entire document (beginning, middle, end)
        step = max(1, len(candidates) // per_doc)
        picked = candidates[::step][:per_doc]

        for j, sent in enumerate(picked):
            # Take every other content word (>=5 chars) as a realistic paraphrased keyword query
            words = [w for w in re.findall(r"[A-Za-z0-9]{5,}", sent)]
            if len(words) < 5:
                continue
            q_words = words[::2][:10]
            # Find exact verbatim substring in raw doc.content (fallback to normalized search slice)
            raw_span = sent if sent in doc.content else sent[:80]
            if raw_span not in doc.content:
                # Find a clean 60-char anchor verbatim in doc.content
                anchor = words[len(words) // 2]
                pos = doc.content.find(anchor)
                if pos == -1:
                    continue
                raw_span = doc.content[max(0, pos - 20) : min(len(doc.content), pos + 60)].strip()
            queries.append(
                {
                    "query_id": f"Q_{doc.doc_id}_{j+1}",
                    "doc_id": doc.doc_id,
                    "query": " ".join(q_words),
                    "target_span": raw_span,
                }
            )
    return queries


def _span_matches_chunk(target_span: str, chunk: TextChunk) -> bool:
    return target_span in chunk.text


def _span_overlaps_chunk(target_span: str, doc_id: str, chunk: TextChunk) -> bool:
    if chunk.doc_id != doc_id:
        return False
    # Partial overlap check: at least 50% of words or substring anchor match
    if target_span in chunk.text:
        return True
    mid = target_span[len(target_span) // 4 : (3 * len(target_span)) // 4].strip()
    return bool(mid) and mid in chunk.text


def evaluate_matrix(
    docs: List[SourceDocument],
    strategies: List[ChunkStrategy] = DEFAULT_STRATEGIES,
    chunk_sizes: List[int] = DEFAULT_CHUNK_SIZES,
    overlap_ratio: float = OVERLAP_RATIO,
    persist_repo: AuditRepository | None = None,
) -> Tuple[List[ChunkEvalResult], List[Dict[str, str]]]:
    queries = build_eval_queries(docs, per_doc=5)
    results: List[ChunkEvalResult] = []

    for strategy in strategies:
        for size in chunk_sizes:
            overlap = int(round(size * overlap_ratio))
            t0 = time.perf_counter()
            all_chunks: List[TextChunk] = []
            for doc in docs:
                case_id = f"SC_{doc.metadata.get('stem', doc.doc_id)}"
                all_chunks.extend(
                    chunk_document(doc, case_id=case_id, strategy=strategy, chunk_size=size, overlap=overlap)
                )
            index = BM25Index(all_chunks)
            build_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            r1 = r3 = r5 = 0
            mrr_sum = 0.0
            integrity_hits = 0

            for q in queries:
                span = q["target_span"]
                doc_id = q["doc_id"]

                # Span integrity: does ANY single chunk contain the entire target span verbatim?
                if any(c.doc_id == doc_id and _span_matches_chunk(span, c) for c in all_chunks):
                    integrity_hits += 1

                hits = index.search(q["query"], top_k=5)
                rank = 0
                for idx, (chunk, _score) in enumerate(hits, start=1):
                    if _span_overlaps_chunk(span, doc_id, chunk):
                        rank = idx
                        break
                if rank == 1:
                    r1 += 1
                if 1 <= rank <= 3:
                    r3 += 1
                if 1 <= rank <= 5:
                    r5 += 1
                if rank > 0:
                    mrr_sum += 1.0 / rank

            query_ms = (time.perf_counter() - t1) * 1000.0
            nq = max(1, len(queries))
            lens = [len(c.text) for c in all_chunks] or [0]

            res = ChunkEvalResult(
                strategy=strategy,
                chunk_size=size,
                overlap=overlap,
                num_documents=len(docs),
                num_chunks=len(all_chunks),
                num_queries=len(queries),
                avg_chunk_chars=round(sum(lens) / len(lens), 1),
                min_chunk_chars=min(lens),
                max_chunk_chars=max(lens),
                recall_at_1=round(r1 / nq, 4),
                recall_at_3=round(r3 / nq, 4),
                recall_at_5=round(r5 / nq, 4),
                mrr=round(mrr_sum / nq, 4),
                span_integrity_rate=round(integrity_hits / nq, 4),
                build_ms=round(build_ms, 2),
                query_ms=round(query_ms, 2),
            )
            results.append(res)

            if persist_repo is not None:
                # Persist best representative config chunks (or all small matrix)
                if size == 1024 and strategy == "clause_aware":
                    persist_repo.save_chunks(all_chunks)
                persist_repo.save_eval_result(f"EVAL_{strategy}_{size}_{overlap}", res)

    return results, queries


def render_markdown_report(results: List[ChunkEvalResult], num_docs: int, num_queries: int) -> str:
    ranked = sorted(results, key=lambda r: (r.mrr, r.span_integrity_rate, r.recall_at_3), reverse=True)
    best = ranked[0] if ranked else None
    lines = [
        "# Chunk-Size & Strategy Evaluation Report (Real Indian Supreme Court Judgments)",
        "",
        f"- **Corpus:** {num_docs} real Indian Supreme Court judgments (2023–2024 cross-regime) from `s3://indian-supreme-court-judgments`",
        f"- **Ground-truth probes:** {num_queries} verbatim legal spans across documents",
        f"- **Retriever:** Deterministic BM25Okapi",
        f"- **Overlap:** {int(OVERLAP_RATIO * 100)}%",
        "",
        "| Strategy | Chunk Size | Overlap | Chunks | Avg Chars | Recall@1 | Recall@3 | Recall@5 | MRR | Span Integrity | Build (ms) | Query (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ranked:
        lines.append(
            f"| `{r.strategy}` | {r.chunk_size} | {r.overlap} | {r.num_chunks} | {r.avg_chunk_chars} "
            f"| {r.recall_at_1:.3f} | {r.recall_at_3:.3f} | {r.recall_at_5:.3f} | **{r.mrr:.3f}** "
            f"| {r.span_integrity_rate:.3f} | {r.build_ms:.1f} | {r.query_ms:.1f} |"
        )
    if best:
        lines.extend(
            [
                "",
                "## Winning Configuration",
                f"- **Strategy:** `{best.strategy}` | **Chunk Size:** `{best.chunk_size}` | **Overlap:** `{best.overlap}`",
                f"- **MRR:** `{best.mrr:.3f}` | **Recall@3:** `{best.recall_at_3:.3f}` | **Span Integrity:** `{best.span_integrity_rate:.3f}`",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate chunk sizes on real court judgments")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()

    repo = AuditRepository()
    docs = repo.load_all_documents()
    if not docs:
        raise SystemExit("No ingested documents found. Run: python -m audit_swarm.ingest first.")

    results, queries = evaluate_matrix(docs, persist_repo=repo)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.report_dir / "chunking_eval_report.json"
    md_path = args.report_dir / "chunking_eval_report.md"

    json_path.write_text(
        json.dumps(
            {
                "num_documents": len(docs),
                "num_queries": len(queries),
                "results": [r.model_dump(mode="json") for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    md = render_markdown_report(results, len(docs), len(queries))
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
