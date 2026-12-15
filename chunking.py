"""
chunking.py
===========
Baseline static chunking strategies (fixed-size, sentence/semantic, hierarchical)
plus the localized re-chunker used by the repair layer. Every chunk records the
character span it covers in the source document, which is what lets the
diagnosis module later check whether a ground-truth sentence was fragmented
across a chunk boundary.
"""

import re
from dataclasses import dataclass
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start: int   # char offset in the source document
    end: int     # char offset in the source document
    order: int   # position of this chunk within its document (0, 1, 2, ...)


def _split_sentences(text: str) -> List[str]:
    # Lightweight sentence splitter (avoids an nltk download dependency).
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sentences if s]


def fixed_size_chunk(doc_id: str, text: str, chunk_words: int = 14) -> List[Chunk]:
    """Splits on a fixed number of words, ignoring sentence/section boundaries.
    This is the naive baseline most likely to fragment context."""
    words = text.split(" ")
    chunks = []
    pos = 0
    order = 0
    cursor = 0
    for i in range(0, len(words), chunk_words):
        piece_words = words[i:i + chunk_words]
        piece = " ".join(piece_words)
        start = text.find(piece, cursor)
        if start == -1:
            start = cursor
        end = start + len(piece)
        chunks.append(Chunk(f"{doc_id}_f{order}", doc_id, piece, start, end, order))
        cursor = end
        order += 1
    return chunks


def semantic_chunk(doc_id: str, text: str, sim_threshold: float = 0.15,
                    max_sentences: int = 4) -> List[Chunk]:
    """Groups consecutive sentences into a chunk until either (a) the topical
    similarity to the running chunk drops below `sim_threshold`, using TF-IDF
    cosine similarity as a lightweight stand-in for a sentence embedding model,
    or (b) `max_sentences` is reached."""
    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        return [Chunk(f"{doc_id}_s0", doc_id, text, 0, len(text), 0)]

    vec = TfidfVectorizer().fit(sentences)
    sent_vecs = vec.transform(sentences)

    groups, current = [], [0]
    for i in range(1, len(sentences)):
        sim = cosine_similarity(sent_vecs[i], sent_vecs[current[-1]])[0][0]
        if sim >= sim_threshold and len(current) < max_sentences:
            current.append(i)
        else:
            groups.append(current)
            current = [i]
    groups.append(current)

    chunks = []
    cursor = 0
    for order, group in enumerate(groups):
        piece = " ".join(sentences[j] for j in group)
        start = text.find(piece, cursor)
        if start == -1:
            start = text.find(sentences[group[0]], cursor)
        end = start + len(piece) if start != -1 else cursor + len(piece)
        chunks.append(Chunk(f"{doc_id}_sem{order}", doc_id, piece,
                             max(start, 0), max(end, 0), order))
        cursor = max(end, cursor)
    return chunks


def hierarchical_chunk(doc_id: str, text: str, section_words: int = 45) -> List[Chunk]:
    """A two-level chunker: first splits into coarse sections (paragraph-sized,
    fixed word count), then keeps each section whole rather than further
    splitting mid-sentence, reducing (but not eliminating) fragmentation."""
    sentences = _split_sentences(text)
    sections, current, current_len = [], [], 0
    for s in sentences:
        current.append(s)
        current_len += len(s.split())
        if current_len >= section_words:
            sections.append(current)
            current, current_len = [], 0
    if current:
        sections.append(current)

    chunks = []
    cursor = 0
    for order, sec in enumerate(sections):
        piece = " ".join(sec)
        start = text.find(piece, cursor)
        if start == -1:
            start = text.find(sec[0], cursor)
        end = start + len(piece) if start != -1 else cursor + len(piece)
        chunks.append(Chunk(f"{doc_id}_h{order}", doc_id, piece,
                             max(start, 0), max(end, 0), order))
        cursor = max(end, cursor)
    return chunks


CHUNKERS = {
    "fixed": fixed_size_chunk,
    "semantic": semantic_chunk,
    "hierarchical": hierarchical_chunk,
}


def chunk_document(doc_id: str, text: str, strategy: str = "fixed") -> List[Chunk]:
    if strategy not in CHUNKERS:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    return CHUNKERS[strategy](doc_id, text)


if __name__ == "__main__":
    sample = ("Offer an ACE inhibitor as first-line treatment for adults with "
               "hypertension and type 2 diabetes. This does not apply if the "
               "person has a known allergy, in which case seek specialist advice. "
               "See Table 2 for a full list of contraindications and cautions.")
    for strat in CHUNKERS:
        print(f"\n--- {strat} ---")
        for c in chunk_document("demo", sample, strat):
            print(f"[{c.order}] ({c.start}-{c.end}) {c.text}")
