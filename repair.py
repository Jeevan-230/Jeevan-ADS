"""
repair.py
=========
Localized re-chunking of exactly one document, plus a validate-before-commit
gate. This is what turns "detect + diagnose" into an actual self-correcting
index: a repair is only kept if it (a) fixes the triggering query and
(b) does not regress a held-out set of other queries against the same index.
"""

from dataclasses import dataclass
from typing import List, Tuple

from chunking import chunk_document, Chunk
from indexing import HybridIndex
from data_utils import GuidelineDoc
from generation import extractive_answer, correctness_f1, exact_containment
from failure_detection import detect_failure


@dataclass
class RepairResult:
    committed: bool
    doc_id: str
    strategy_used: str
    reason: str


def repair_region(doc: GuidelineDoc, index: HybridIndex,
                   strategy: str = "semantic") -> List[Chunk]:
    """Re-chunk a single document with a more context-preserving strategy
    and return the new chunks (does not mutate the index -- the caller
    commits via index.upsert_region only after validation passes)."""
    return chunk_document(doc.doc_id, doc.text, strategy=strategy)


def validate_and_commit(doc: GuidelineDoc,
                         index: HybridIndex,
                         new_chunks: List[Chunk],
                         trigger_query: str,
                         trigger_gt: str,
                         holdout: List[Tuple[str, str]],  # [(query, gt), ...] from OTHER docs
                         strategy_used: str,
                         top_k: int = 3) -> RepairResult:
    """
    Applies the candidate repair, re-checks the triggering query, and
    re-checks a small held-out set of unrelated queries to make sure the
    repair didn't regress the rest of the index. Rolls back if either check
    fails.
    """
    previous_chunks = index.snapshot_region(doc.doc_id)

    # Baseline: was the trigger query correct BEFORE the repair, on the holdout set?
    pre_holdout_scores = _score_queries(index, holdout, top_k)

    # Apply candidate repair.
    index.upsert_region(doc.doc_id, new_chunks)

    # Check 1: did the repair fix the triggering query?
    retrieved = index.retrieve(trigger_query, top_k=top_k)
    answer = extractive_answer(trigger_query, retrieved)
    fixed = exact_containment(answer, trigger_gt) >= 1.0

    # Check 2: did the repair regress the held-out queries (from OTHER docs,
    # whose chunks were untouched, but whose retrieval ranking could shift)?
    post_holdout_scores = _score_queries(index, holdout, top_k)
    regressed = post_holdout_scores < pre_holdout_scores - 1e-6

    if fixed and not regressed:
        return RepairResult(True, doc.doc_id, strategy_used,
                             f"Repair validated: trigger query fixed, holdout "
                             f"accuracy unchanged ({pre_holdout_scores:.2f} -> {post_holdout_scores:.2f}).")
    else:
        index.upsert_region(doc.doc_id, previous_chunks)  # rollback
        why = []
        if not fixed:
            why.append("did not fix the triggering query")
        if regressed:
            why.append(f"regressed holdout accuracy ({pre_holdout_scores:.2f} -> {post_holdout_scores:.2f})")
        return RepairResult(False, doc.doc_id, strategy_used,
                             "Repair rolled back: " + " and ".join(why) + ".")


def _score_queries(index: HybridIndex, queries: List[Tuple[str, str]], top_k: int) -> float:
    if not queries:
        return 1.0
    total = 0.0
    for q, gt in queries:
        retrieved = index.retrieve(q, top_k=top_k)
        answer = extractive_answer(q, retrieved)
        total += exact_containment(answer, gt)
    return total / len(queries)
