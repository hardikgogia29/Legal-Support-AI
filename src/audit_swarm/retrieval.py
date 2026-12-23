"""Pure-Python deterministic BM25Okapi retriever over TextChunks."""

import math
import re
from collections import Counter
from typing import List, Tuple
from .models import TextChunk

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


class BM25Index:
    def __init__(self, chunks: List[TextChunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n = len(chunks)
        self.doc_freqs: Counter[str] = Counter()
        self.term_freqs: List[Counter[str]] = []
        self.doc_lens: List[int] = []

        for c in chunks:
            toks = tokenize(c.text)
            tf = Counter(toks)
            self.term_freqs.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf:
                self.doc_freqs[term] += 1

        self.avgdl = sum(self.doc_lens) / self.n if self.n else 0.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            for term, df in self.doc_freqs.items()
        }

    def search(self, query: str, top_k: int = 5) -> List[Tuple[TextChunk, float]]:
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        scores: List[Tuple[int, float]] = []

        for i in range(self.n):
            tf = self.term_freqs[i]
            dl = self.doc_lens[i]
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                f = tf[qt]
                idf = self.idf.get(qt, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl if self.avgdl else 1.0))
                score += idf * (f * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((i, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return [(self.chunks[idx], sc) for idx, sc in scores[:top_k]]
