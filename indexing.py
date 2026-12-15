"""
indexing.py
===========
A hybrid (TF-IDF "dense-like" + BM25) index over chunks, supporting localized
upsert of a single document's chunks (needed by the repair layer) without
rebuilding the whole corpus's chunk list from scratch every time.

Note: TF-IDF cosine similarity is used here as an offline, dependency-light
stand-in for a real sentence-embedding model (e.g. BGE, E5). Swap
`_dense_vectors()` for a real sentence-transformers encoder when running with
internet access — the rest of the pipeline (chunking, diagnosis, repair,
validation) is agnostic to the embedding backend.
"""

import re
from typing import Dict, List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from chunking import Chunk


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridIndex:
    def __init__(self):
        self.chunks: Dict[str, Chunk] = {}     # chunk_id -> Chunk
        self.doc_chunk_ids: Dict[str, List[str]] = {}  # doc_id -> [chunk_id, ...] in order
        self._vectorizer: TfidfVectorizer = None
        self._tfidf_matrix = None
        self._bm25: BM25Okapi = None
        self._chunk_id_order: List[str] = []   # matches rows of _tfidf_matrix / bm25 corpus

    # ------------------------------------------------------------------
    def build(self, all_chunks: List[Chunk]):
        self.chunks = {c.chunk_id: c for c in all_chunks}
        self.doc_chunk_ids = {}
        for c in all_chunks:
            self.doc_chunk_ids.setdefault(c.doc_id, []).append(c.chunk_id)
        for doc_id in self.doc_chunk_ids:
            self.doc_chunk_ids[doc_id].sort(key=lambda cid: self.chunks[cid].order)
        self._rebuild_search_structures()

    def upsert_region(self, doc_id: str, new_chunks: List[Chunk]):
        """Replace all chunks belonging to `doc_id` with `new_chunks` and
        rebuild the search index. This is the localized repair operation:
        only the affected document's chunks change, everything else is
        untouched at the data level (the TF-IDF/BM25 structures are rebuilt
        for simplicity here; a production ANN index would upsert in place)."""
        old_ids = self.doc_chunk_ids.get(doc_id, [])
        for cid in old_ids:
            self.chunks.pop(cid, None)
        for c in new_chunks:
            self.chunks[c.chunk_id] = c
        self.doc_chunk_ids[doc_id] = [c.chunk_id for c in
                                       sorted(new_chunks, key=lambda c: c.order)]
        self._rebuild_search_structures()

    def snapshot_region(self, doc_id: str) -> List[Chunk]:
        """Used by the validator to roll back a repair if it doesn't help."""
        return [self.chunks[cid] for cid in self.doc_chunk_ids.get(doc_id, [])]

    # ------------------------------------------------------------------
    def _rebuild_search_structures(self):
        self._chunk_id_order = list(self.chunks.keys())
        texts = [self.chunks[cid].text for cid in self._chunk_id_order]
        if not texts:
            self._vectorizer, self._tfidf_matrix, self._bm25 = None, None, None
            return
        self._vectorizer = TfidfVectorizer().fit(texts)
        self._tfidf_matrix = self._vectorizer.transform(texts)
        tokenized = [_tokenize(t) for t in texts]
        self._bm25 = BM25Okapi(tokenized)

    # ------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[Chunk, float]]:
        """Hybrid retrieval: min-max normalized TF-IDF cosine + BM25 scores,
        averaged. Returns [(Chunk, score), ...] sorted descending."""
        if not self._chunk_id_order:
            return []
        q_vec = self._vectorizer.transform([query])
        dense_scores = cosine_similarity(q_vec, self._tfidf_matrix)[0]
        bm25_scores = np.array(self._bm25.get_scores(_tokenize(query)))

        dense_norm = _minmax(dense_scores)
        bm25_norm = _minmax(bm25_scores)
        fused = 0.5 * dense_norm + 0.5 * bm25_norm

        order = np.argsort(-fused)[:top_k]
        return [(self.chunks[self._chunk_id_order[i]], float(fused[i])) for i in order]

    def max_raw_similarity(self, query: str) -> float:
        """Unnormalized (absolute) TF-IDF cosine similarity of the best-matching
        chunk. Unlike the min-max-normalized fused score used for ranking
        (which always stretches the best-of-batch result toward 1.0, even if
        every candidate is a poor match), this gives an honest, un-rescaled
        signal for 'does ANYTHING in the corpus actually relate to this query'
        -- used to decide when the system should abstain instead of guessing."""
        if not self._chunk_id_order:
            return 0.0
        q_vec = self._vectorizer.transform([query])
        dense_scores = cosine_similarity(q_vec, self._tfidf_matrix)[0]
        return float(dense_scores.max())

    def max_raw_bm25(self, query: str) -> float:
        """Unnormalized BM25 score of the best-matching chunk. Used (instead
        of TF-IDF cosine) as the abstention signal, because BM25's IDF term
        naturally discounts words that appear in most/all documents -- e.g.
        shared boilerplate sentences in this project's synthetic corpus --
        so it separates genuinely relevant queries from off-topic ones far
        better than a cosine score does on a corpus with repeated filler
        text. Min-max normalization (used for ranking) always stretches the
        best-of-batch score toward 1.0 regardless of true relevance, which
        is why ranking scores alone cannot be used to decide abstention."""
        if not self._chunk_id_order:
            return 0.0
        scores = self._bm25.get_scores(_tokenize(query))
        return float(max(scores)) if len(scores) else 0.0

    def rank_of_chunk(self, query: str, chunk_id: str) -> int:
        """Full-corpus rank (0-indexed) of a specific chunk for a query --
        used by the diagnosis module to distinguish 'retrieval miss'
        (correct chunk exists but ranked low) from 'missing knowledge'."""
        if chunk_id not in self.chunks:
            return -1
        q_vec = self._vectorizer.transform([query])
        dense_scores = cosine_similarity(q_vec, self._tfidf_matrix)[0]
        bm25_scores = np.array(self._bm25.get_scores(_tokenize(query)))
        fused = 0.5 * _minmax(dense_scores) + 0.5 * _minmax(bm25_scores)
        order = list(np.argsort(-fused))
        target_idx = self._chunk_id_order.index(chunk_id)
        return order.index(target_idx)


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.max() - x.min() < 1e-9:
        return np.zeros_like(x)
    return (x - x.min()) / (x.max() - x.min())


if __name__ == "__main__":
    from chunking import fixed_size_chunk
    chunks = fixed_size_chunk("doc_0", "Offer an ACE inhibitor for hypertension. "
                                        "Do not use in pregnancy without specialist advice.")
    idx = HybridIndex()
    idx.build(chunks)
    for c, score in idx.retrieve("Is ACE inhibitor safe in pregnancy?"):
        print(f"{score:.3f}  {c.text}")
