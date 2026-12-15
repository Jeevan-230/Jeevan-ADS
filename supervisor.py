"""
supervisor.py
=============
Runs a stream of queries against a live index. For each query:
  1. retrieve + generate (rag_pipeline)
  2. detect_failure
  3. if failure and mode requires diagnosis: diagnose the cause
  4. repair only if (mode == "diagnosis_blind" and failure) OR
                    (mode == "diagnosis_guided" and cause == "fragmentation")
  5. validate_and_commit (or roll back)
  6. log per-query correctness so we can plot the accuracy-over-time curve

Three modes are compared, matching the ablation described in the paper:
  - "static"           : no repair at all (pure baseline for a given chunking strategy)
  - "diagnosis_blind"   : repairs on every detected failure, regardless of cause
                          (ablation showing whether root-cause diagnosis is
                          actually necessary, or if aggressive re-chunking works
                          just as well)
  - "diagnosis_guided"  : this project's proposed method -- repairs only when
                          the diagnosis module says the cause is fragmentation
"""

import random
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

from chunking import chunk_document
from indexing import HybridIndex
from data_utils import GuidelineDoc
from generation import extractive_answer, correctness_f1, exact_containment
from failure_detection import detect_failure
from diagnosis import diagnose
from repair import repair_region, validate_and_commit

random.seed(7)


@dataclass
class StepLog:
    step: int
    doc_id: str
    query: str
    correctness: float
    was_failure: bool
    diagnosis_cause: str
    repair_attempted: bool
    repair_committed: bool


def build_initial_index(docs: List[GuidelineDoc], strategy: str) -> HybridIndex:
    all_chunks = []
    for d in docs:
        all_chunks.extend(chunk_document(d.doc_id, d.text, strategy=strategy))
    idx = HybridIndex()
    idx.build(all_chunks)
    return idx


def run_supervised_stream(docs: List[GuidelineDoc],
                           qa_pairs: List[Tuple[str, str, str]],  # (doc_id, question, gt)
                           initial_strategy: str = "fixed",
                           mode: str = "diagnosis_guided",
                           repair_strategy: str = "semantic",
                           top_k: int = 3,
                           holdout_size: int = 3,
                           n_repeats: int = 3) -> List[StepLog]:
    """
    Streams the query set `n_repeats` times (simulating an index that keeps
    being queried over time) so we can observe accuracy improve as repairs
    accumulate. Order is shuffled each repeat.
    """
    doc_by_id = {d.doc_id: d for d in docs}
    index = build_initial_index(docs, initial_strategy)

    logs: List[StepLog] = []
    step = 0
    for _ in range(n_repeats):
        order = qa_pairs[:]
        random.shuffle(order)
        for doc_id, query, gt in order:
            step += 1
            doc = doc_by_id[doc_id]

            retrieved = index.retrieve(query, top_k=top_k)
            answer = extractive_answer(query, retrieved)
            correctness = exact_containment(answer, gt)

            signal = detect_failure(query, retrieved, answer, gt)

            cause = "n/a"
            repair_attempted = False
            repair_committed = False

            if signal.is_failure and mode in ("diagnosis_blind", "diagnosis_guided"):
                should_repair = True
                if mode == "diagnosis_guided":
                    d = diagnose(doc, query, retrieved, index, top_k, gt_sentence=gt)
                    cause = d.cause
                    should_repair = (cause == "fragmentation")
                else:
                    cause = "not_checked (diagnosis_blind)"

                if should_repair:
                    repair_attempted = True
                    holdout = _sample_holdout(qa_pairs, exclude_doc=doc_id, k=holdout_size)
                    new_chunks = repair_region(doc, index, strategy=repair_strategy)
                    result = validate_and_commit(doc, index, new_chunks,
                                                  query, gt, holdout,
                                                  repair_strategy, top_k=top_k)
                    repair_committed = result.committed
                    # Re-answer after (possible) repair so the logged
                    # correctness reflects the corrected index.
                    retrieved = index.retrieve(query, top_k=top_k)
                    answer = extractive_answer(query, retrieved)
                    correctness = exact_containment(answer, gt)

            logs.append(StepLog(step, doc_id, query, correctness,
                                 signal.is_failure, cause,
                                 repair_attempted, repair_committed))
    return logs


def _sample_holdout(qa_pairs: List[Tuple[str, str, str]], exclude_doc: str, k: int):
    pool = [(q, gt) for (d, q, gt) in qa_pairs if d != exclude_doc]
    random.shuffle(pool)
    return pool[:k]
