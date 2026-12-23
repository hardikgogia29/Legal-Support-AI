"""Multi-strategy chunking engine preserving exact character offsets & SHA-256 hashes."""

import hashlib
import re
from typing import List, Literal
from .models import SourceDocument, TextChunk

ChunkStrategy = Literal["fixed_char", "recursive_paragraph", "clause_aware"]

# Indian court judgment structural boundaries (numbered paras, headings, orders)
CLAUSE_SPLIT_RE = re.compile(
    r"(?=\n\s*(?:\d{1,3}\.\s+|Para\s+\d+|JUDGMENT|ORDER|HELD\s*:|FACT[S]?\s*:|ISSUE[S]?\s*:|SECTION\s+\d+))",
    re.IGNORECASE,
)


def _make_chunk(
    doc: SourceDocument,
    case_id: str,
    strategy: str,
    chunk_size: int,
    overlap: int,
    idx: int,
    start: int,
    end: int,
) -> TextChunk:
    text = doc.content[start:end]
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cid = f"{doc.doc_id}:{strategy}:{chunk_size}:{overlap}:{idx}"
    return TextChunk(
        chunk_id=cid,
        doc_id=doc.doc_id,
        case_id=case_id,
        strategy=strategy,
        chunk_size=chunk_size,
        overlap=overlap,
        chunk_index=idx,
        start_char=start,
        end_char=end,
        text=text,
        sha256_hash=digest,
    )


def _chunk_fixed_char(
    doc: SourceDocument, case_id: str, chunk_size: int, overlap: int
) -> List[TextChunk]:
    text = doc.content
    n = len(text)
    if n == 0:
        return []
    step = max(1, chunk_size - overlap)
    chunks: List[TextChunk] = []
    start = 0
    idx = 0
    while start < n:
        end = min(n, start + chunk_size)
        chunks.append(_make_chunk(doc, case_id, "fixed_char", chunk_size, overlap, idx, start, end))
        if end >= n:
            break
        start += step
        idx += 1
    return chunks


def _chunk_by_spans(
    doc: SourceDocument,
    case_id: str,
    strategy: str,
    segments: List[tuple[int, int]],
    chunk_size: int,
    overlap: int,
) -> List[TextChunk]:
    """Pack atomic (start, end) segments into chunks up to chunk_size with tail overlap."""
    chunks: List[TextChunk] = []
    n = len(doc.content)
    if n == 0 or not segments:
        return []

    cur_start: int | None = None
    cur_end: int = 0
    idx = 0

    for seg_s, seg_e in segments:
        seg_len = seg_e - seg_s
        if seg_len <= 0:
            continue

        # If a single segment is bigger than chunk_size, flush and slice it with overlap
        if seg_len > chunk_size:
            if cur_start is not None:
                chunks.append(
                    _make_chunk(doc, case_id, strategy, chunk_size, overlap, idx, cur_start, cur_end)
                )
                idx += 1
                cur_start = None
            step = max(1, chunk_size - overlap)
            pos = seg_s
            while pos < seg_e:
                end = min(seg_e, pos + chunk_size)
                chunks.append(_make_chunk(doc, case_id, strategy, chunk_size, overlap, idx, pos, end))
                idx += 1
                if end >= seg_e:
                    break
                pos += step
            continue

        if cur_start is None:
            cur_start = seg_s
            cur_end = seg_e
        elif seg_e - cur_start <= chunk_size:
            cur_end = seg_e
        else:
            chunks.append(
                _make_chunk(doc, case_id, strategy, chunk_size, overlap, idx, cur_start, cur_end)
            )
            idx += 1
            # Carry overlap window from previous chunk's tail
            if overlap > 0:
                new_start = max(cur_start + 1, cur_end - overlap)
                cur_start = min(new_start, seg_s)
            else:
                cur_start = seg_s
            cur_end = seg_e

    if cur_start is not None:
        chunks.append(_make_chunk(doc, case_id, strategy, chunk_size, overlap, idx, cur_start, cur_end))

    return chunks


def _paragraph_spans(text: str) -> List[tuple[int, int]]:
    spans: List[tuple[int, int]] = []
    pos = 0
    for m in re.finditer(r"\n\s*\n+", text):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    # Fall back to sentence splitting if document is one giant paragraph
    if len(spans) <= 1 and len(text) > 1000:
        sent_spans: List[tuple[int, int]] = []
        s_pos = 0
        for m in re.finditer(r"(?<=[.!?])\s+", text):
            if m.start() > s_pos:
                sent_spans.append((s_pos, m.start()))
            s_pos = m.end()
        if s_pos < len(text):
            sent_spans.append((s_pos, len(text)))
        return sent_spans
    return spans


def _clause_spans(text: str) -> List[tuple[int, int]]:
    positions = [0] + [m.start() for m in CLAUSE_SPLIT_RE.finditer(text) if m.start() > 0] + [len(text)]
    spans: List[tuple[int, int]] = []
    for i in range(len(positions) - 1):
        s, e = positions[i], positions[i + 1]
        if e > s:
            spans.append((s, e))
    # If few clause boundaries found, refine with paragraph spans
    if len(spans) < 3:
        return _paragraph_spans(text)
    return spans


def chunk_document(
    doc: SourceDocument,
    case_id: str,
    strategy: ChunkStrategy = "clause_aware",
    chunk_size: int = 1024,
    overlap: int = 128,
) -> List[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    if strategy == "fixed_char":
        return _chunk_fixed_char(doc, case_id, chunk_size, overlap)
    if strategy == "recursive_paragraph":
        return _chunk_by_spans(doc, case_id, strategy, _paragraph_spans(doc.content), chunk_size, overlap)
    if strategy == "clause_aware":
        return _chunk_by_spans(doc, case_id, strategy, _clause_spans(doc.content), chunk_size, overlap)
    raise ValueError(f"Unknown chunking strategy: {strategy}")
