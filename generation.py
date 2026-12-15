"""
generation.py
=============
Turns retrieved chunks into an answer, and scores that answer against both
the retrieved context (faithfulness) and, in this offline evaluation harness,
the ground-truth recommendation (correctness).

Two generation backends:
  - extractive_answer(): dependency-free baseline used by default. Picks the
    retrieved chunk(s) most lexically relevant to the query and returns them
    verbatim as the "answer". This mimics a generator that is well-behaved
    (only outputs supported content) so that any observed failure is
    attributable to RETRIEVAL/INDEX problems, not generator misbehavior --
    which is exactly the failure mode this project's diagnosis module needs
    to isolate.
  - llm_answer(): optional, only used if ANTHROPIC_API_KEY is set in the
    environment. Calls Claude to actually generate a free-text answer from
    the retrieved context, so you can additionally study generation-side
    hallucination (the model ignoring or misreading correct context) if you
    have API access. Left inert here since no key is configured in this
    offline environment.
"""

import os
import re
from typing import List, Tuple

from chunking import Chunk


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def extractive_answer(query: str, retrieved: List[Tuple[Chunk, float]]) -> str:
    if not retrieved:
        return ""
    # Simply return the single top-ranked chunk's text as the "answer" --
    # a well-behaved extractive generator that never adds unsupported content.
    return retrieved[0][0].text


def llm_answer(query: str, retrieved: List[Tuple[Chunk, float]]) -> str:
    """Optional real-LLM generation path. Requires `pip install anthropic`
    and an ANTHROPIC_API_KEY environment variable. Not used by default in
    this offline project harness."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return extractive_answer(query, retrieved)
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        context = "\n\n".join(f"[{i}] {c.text}" for i, (c, _) in enumerate(retrieved))
        prompt = (f"Answer the clinical question using ONLY the context below. "
                  f"If the context is insufficient, say so explicitly.\n\n"
                  f"Context:\n{context}\n\nQuestion: {query}\nAnswer:")
        msg = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")
    except Exception as e:
        print(f"[generation] LLM call failed ({e}); falling back to extractive.")
        return extractive_answer(query, retrieved)


def faithfulness_score(answer: str, retrieved: List[Tuple[Chunk, float]]) -> float:
    """Lightweight, dependency-free stand-in for an NLI/faithfulness judge:
    token-overlap (Jaccard) between the answer and the union of retrieved
    chunk text. In a full research implementation, replace this with an NLI
    model or an LLM-as-judge faithfulness prompt (e.g. RAGAS faithfulness)."""
    ans_tok = _tokens(answer)
    ctx_tok = set()
    for c, _ in retrieved:
        ctx_tok |= _tokens(c.text)
    if not ans_tok:
        return 0.0
    return len(ans_tok & ctx_tok) / len(ans_tok)


def exact_containment(answer: str, ground_truth: str) -> float:
    """Strict, clinical-safety-oriented correctness metric: 1.0 only if the
    ENTIRE ground-truth recommendation appears verbatim (whitespace/case
    normalized) inside the answer, 0.0 otherwise. Unlike token-F1, this
    metric does not forgive a missing dosage number, a dropped negation
    ("not"), or a truncated qualifying clause -- exactly the failure mode
    fragmentation causes, and exactly why a fuzzy metric is the wrong choice
    for this project's evaluation."""
    norm = lambda s: " ".join(s.lower().strip(". ").split())
    return 1.0 if norm(ground_truth) in norm(answer) else 0.0


def correctness_f1(answer: str, ground_truth: str) -> float:
    """Token-level F1 between generated answer and the ground-truth
    recommendation (SQuAD-style), used only for offline evaluation since we
    have RealMedQA ground truth available here."""
    a_tok = _tokens(answer)
    g_tok = _tokens(ground_truth)
    if not a_tok or not g_tok:
        return 0.0
    common = a_tok & g_tok
    if not common:
        return 0.0
    precision = len(common) / len(a_tok)
    recall = len(common) / len(g_tok)
    return 2 * precision * recall / (precision + recall)
