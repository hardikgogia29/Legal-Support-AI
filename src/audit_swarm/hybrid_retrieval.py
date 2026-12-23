"""
Hybrid Retrieval Engine:
  - Sparse: BM25Okapi
  - Dense:  TF-IDF + TruncatedSVD normalized embeddings (low-RAM CPU default)
            (pluggable Gemini Embeddings API adapter included)
  - Fusion: Reciprocal Rank Fusion (RRF, k=60)
  - Rerank: Legal-aware feature reranker (RRF + exact section/citation boost + term coverage)
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .models import TextChunk
from .retrieval import BM25Index, tokenize

# Match specific section numbers (e.g. "Section 63", "Sec. 302", "Article 21"), never bare "ipc"/"bns"
SECTION_REF_RE = re.compile(r"\b(?:sec(?:tion)?\.?\s*(\d+[a-z]?)|article\s+(\d+[a-z]?))\b", re.I)


@dataclass
class RetrievalDoc:
    doc_id: str
    text: str
    meta: dict


class HybridRetriever:
    def __init__(self, docs: Sequence[RetrievalDoc], dense_dims: int = 128, rrf_k: int = 60):
        self.docs = list(docs)
        self.rrf_k = rrf_k
        self.n = len(self.docs)

        # Wrap into TextChunk objects to reuse our deterministic BM25Index
        bm25_chunks = [
            TextChunk(
                chunk_id=d.doc_id,
                doc_id=d.doc_id,
                case_id=str(d.meta.get("case_id", d.doc_id)),
                strategy="index",
                chunk_size=len(d.text),
                overlap=0,
                chunk_index=i,
                start_char=0,
                end_char=len(d.text),
                text=d.text,
                sha256_hash="",
            )
            for i, d in enumerate(self.docs)
        ]
        self.bm25 = BM25Index(bm25_chunks)
        self.id_to_idx: Dict[str, int] = {d.doc_id: i for i, d in enumerate(self.docs)}

        # Dense semantic vector space (low-RAM CPU LSA embeddings)
        texts = [d.text for d in self.docs]
        self.vectorizer = TfidfVectorizer(
            max_features=20_000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
        )
        tfidf = self.vectorizer.fit_transform(texts) if texts else None
        if tfidf is not None and tfidf.shape[1] >= 4 and self.n >= 4:
            k_dims = min(dense_dims, tfidf.shape[1] - 1, self.n - 1)
            self.svd: TruncatedSVD | None = TruncatedSVD(n_components=k_dims, random_state=42)
            raw_vecs = self.svd.fit_transform(tfidf).astype(np.float32)
            self.dense_matrix = normalize(raw_vecs)
        else:
            self.svd = None
            self.dense_matrix = None

    def search_bm25(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        hits = self.bm25.search(query, top_k=top_k)
        return [(self.id_to_idx[c.chunk_id], sc) for c, sc in hits]

    def search_dense(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        if self.dense_matrix is None or self.svd is None:
            return self.search_bm25(query, top_k=top_k)
        q_tfidf = self.vectorizer.transform([query])
        q_vec = normalize(self.svd.transform(q_tfidf).astype(np.float32))
        sims = (self.dense_matrix @ q_vec.T).ravel()
        k = min(top_k, self.n)
        if k == 0:
            return []
        top_idx = np.argpartition(-sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        return [(int(i), float(sims[i])) for i in top_idx if sims[i] > 0.0]

    def search_hybrid_rrf(
        self,
        query: str,
        top_k: int = 20,
        pool_k: int = 40,
        w_bm25: float = 2.5,
        w_dense: float = 0.5,
    ) -> List[Tuple[int, float]]:
        """Sparse-first weighted Reciprocal Rank Fusion (preserves exact legal citations/dates)."""
        bm25_hits = self.search_bm25(query, top_k=pool_k)
        dense_hits = self.search_dense(query, top_k=pool_k)

        rrf_scores: Dict[int, float] = {}
        for rank, (idx, _sc) in enumerate(bm25_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + w_bm25 / (self.rrf_k + rank)
        for rank, (idx, _sc) in enumerate(dense_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + w_dense / (self.rrf_k + rank)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def search_reranked(self, query: str, top_k: int = 10, pool_k: int = 40) -> List[Tuple[int, float]]:
        candidates = self.search_hybrid_rrf(query, top_k=pool_k, pool_k=pool_k)
        if not candidates:
            return []

        q_tokens = set(tokenize(query))
        q_sections = {next(g for g in m if g).lower() for m in SECTION_REF_RE.findall(query)}
        max_rrf = max(sc for _, sc in candidates) or 1.0

        rescored: List[Tuple[int, float]] = []
        for idx, rrf_sc in candidates:
            text = self.docs[idx].text
            d_tokens = set(tokenize(text))
            coverage = len(q_tokens & d_tokens) / max(1, len(q_tokens))

            d_sections = {next(g for g in m if g).lower() for m in SECTION_REF_RE.findall(text)}
            sec_boost = 0.15 if (q_sections and (q_sections & d_sections)) else 0.0

            final = 0.65 * (rrf_sc / max_rrf) + 0.35 * coverage + sec_boost
            rescored.append((idx, float(final)))

        rescored.sort(key=lambda x: x[1], reverse=True)
        return rescored[:top_k]
