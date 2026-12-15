"""
failure_detection.py
=====================
Decides whether a RAG answer counts as a "failure" that should be handed to
the supervisor agent for diagnosis. Combines a retrieval-confidence signal
(available in true production settings, no ground truth needed) with a
correctness/faithfulness signal (available here because this is an offline
research evaluation harness with RealMedQA ground truth).
"""

from dataclasses import dataclass
from typing import List, Tuple

from chunking import Chunk
from generation import correctness_f1, exact_containment
from safety_checks import safety_aware_faithfulness


@dataclass
class FailureSignal:
    is_failure: bool
    top_score: float
    faithfulness: float
    correctness: float
    reason: str


def detect_failure(query: str,
                    retrieved: List[Tuple[Chunk, float]],
                    answer: str,
                    ground_truth: str,
                    score_threshold: float = 0.35,
                    faithfulness_threshold: float = 0.5,
                    correctness_threshold: float = 1.0) -> FailureSignal:
    top_score = retrieved[0][1] if retrieved else 0.0
    # Safety-aware: zeroes out the faithfulness score on a detected negation/
    # polarity flip between the answer and retrieved context, instead of
    # rewarding high token overlap for the opposite clinical meaning. This
    # matters most once an LLM generator (generation.llm_answer) is used,
    # since it can paraphrase freely and exact_containment no longer applies.
    faith = safety_aware_faithfulness(answer, retrieved)
    # Strict exact-containment is the primary correctness signal: for a
    # clinical recommendation, "mostly right" (high F1) is not clinically
    # acceptable if a dosage, threshold, or negation was dropped.
    correctness = exact_containment(answer, ground_truth)

    if not retrieved:
        return FailureSignal(True, 0.0, 0.0, 0.0, "no_chunks_retrieved")
    if correctness < correctness_threshold:
        return FailureSignal(True, top_score, faith, correctness, "low_correctness")
    if top_score < score_threshold:
        return FailureSignal(True, top_score, faith, correctness, "low_retrieval_confidence")
    if faith < faithfulness_threshold:
        return FailureSignal(True, top_score, faith, correctness, "low_faithfulness")
    return FailureSignal(False, top_score, faith, correctness, "ok")
