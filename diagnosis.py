"""
diagnosis.py
============
The core novelty of this project: given a detected failure, decide WHY it
happened before deciding whether to repair the index. Four causes, in the
order they are checked:

  1. missing_knowledge   - the ground-truth sentence does not exist anywhere
                            in the corpus at all (not repairable by re-chunking).
  2. fragmentation        - the ground-truth sentence exists in the document but
                            is split across two or more chunks under the
                            current chunking, so no single retrieved chunk (nor
                            the top-k set) contains it whole. THIS is the only
                            cause that triggers a repair.
  3. retrieval_miss       - a chunk containing the full ground-truth sentence
                            exists in the index, but it was not retrieved in
                            the top-k for this query (ranked too low).
  4. generation_error     - the correct, whole, top-ranked context was
                            retrieved, but the generator still produced a
                            wrong/unfaithful answer.

In a full production system without ground truth, (1)-(3) would be
approximated using an LLM sufficiency judge (see paper: "Diagnosing and
Repairing Root Causes of Hallucination..."); here, because we control the
synthetic corpus and have RealMedQA ground truth, we compute these causes
exactly, which also lets us validate the diagnosis module's own accuracy.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

from chunking import Chunk
from indexing import HybridIndex
from data_utils import GuidelineDoc
from safety_checks import fragmentation_severity


@dataclass
class Diagnosis:
    cause: str            # "missing_knowledge" | "fragmentation" | "retrieval_miss" | "generation_error"
    detail: str
    severity: str = "n/a"  # "safety_critical" | "standard" | "n/a" (only set when cause == "fragmentation")


def _gt_in_chunk(gt_sentence: str, chunk_text: str) -> bool:
    # Loose containment check: normalize whitespace/casing.
    norm = lambda s: " ".join(s.lower().split())
    return norm(gt_sentence) in norm(chunk_text)


def diagnose(doc: GuidelineDoc,
             query: str,
             retrieved: List[Tuple[Chunk, float]],
             index: HybridIndex,
             top_k: int,
             gt_sentence: str = None) -> Diagnosis:
    """
    `gt_sentence` defaults to `doc.gt_sentence` (the document's own
    recommendation) but MUST be passed explicitly whenever the query being
    diagnosed has a different expected answer than the document's default --
    e.g. the missing_knowledge/retrieval_miss stress-test queries in
    evaluate.py, which deliberately pair a doc_id with an unrelated or
    differently-worded ground truth. Without this, diagnose() would always
    check whether the DOCUMENT's own recommendation is fragmented/whole,
    which silently masks the stress test (a doc with its OWN recommendation
    fragmented will report "fragmentation" regardless of what the current
    query actually needed).
    """
    gt = gt_sentence if gt_sentence is not None else doc.gt_sentence
    doc_chunks = [index.chunks[cid] for cid in index.doc_chunk_ids.get(doc.doc_id, [])]

    # (1) missing_knowledge: does the ground-truth sentence exist anywhere
    #     in the current chunk set for this document at all (whole or split)?
    full_doc_text = " ".join(c.text for c in sorted(doc_chunks, key=lambda c: c.order))
    if gt.lower().strip(".") not in full_doc_text.lower():
        return Diagnosis("missing_knowledge",
                          "Ground-truth recommendation not present in the indexed document text.")

    # (2) fragmentation: is the whole gt sentence contained in ANY single chunk?
    whole_in_single_chunk = any(_gt_in_chunk(gt, c.text) for c in doc_chunks)
    if not whole_in_single_chunk:
        severity = fragmentation_severity(gt)
        detail = ("Ground-truth recommendation is split across two or more chunk "
                   "boundaries under the current chunking strategy.")
        if severity == "safety_critical":
            detail += (" This sentence contains negation/exception language, so the "
                        "split risks separating a safety-critical qualifier from its "
                        "clause -- flagged as higher-priority for repair.")
        return Diagnosis("fragmentation", detail, severity)

    # (3) retrieval_miss: the whole gt sentence IS in one chunk -- was that
    #     chunk actually retrieved in the top-k for this query?
    gt_chunk = next(c for c in doc_chunks if _gt_in_chunk(gt, c.text))
    retrieved_ids = {c.chunk_id for c, _ in retrieved}
    if gt_chunk.chunk_id not in retrieved_ids:
        rank = index.rank_of_chunk(query, gt_chunk.chunk_id)
        return Diagnosis("retrieval_miss",
                          f"Correct chunk exists whole but ranked #{rank} (outside top-{top_k}).")

    # (4) generation_error: correct whole chunk WAS retrieved -- the fault is
    #     downstream of retrieval.
    return Diagnosis("generation_error",
                      "Correct, unfragmented context was retrieved; the generator "
                      "still produced an unfaithful or incorrect answer.")
