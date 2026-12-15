"""
interactive.py
===============
Lets you ask free-text clinical questions against the live, self-correcting
index -- not just the fixed RealMedQA evaluation set.

Why this needs a different failure/repair trigger than supervisor.py:
-----------------------------------------------------------------------
evaluate.py and supervisor.py have RealMedQA's ground-truth recommendation
for every question, so diagnosis.py can check EXACTLY whether the answer
text contains the correct recommendation. A question you type yourself has
no such ground truth, so this module uses the heuristic a real deployed
system would actually have to rely on:

  - failure signal : the top retrieved chunk LOOKS truncated -- it starts
    mid-sentence (lowercase first letter) or ends without terminal
    punctuation (".", "!", "?"). Both are strong, cheap indicators that a
    fixed-size chunker cut through a sentence boundary.
  - repair trigger  : if the top chunk looks truncated, re-chunk that one
    document with a more context-preserving strategy and keep the repair
    only if the new top chunk is no longer truncated (and the new answer
    isn't suspiciously shorter) -- otherwise roll back.

This is the production analogue of supervisor.py's `diagnosis_guided` mode,
with ground-truth-based diagnosis (diagnosis.py) replaced by this heuristic
proxy.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

from chunking import chunk_document
from indexing import HybridIndex
from generation import extractive_answer, llm_answer, faithfulness_score
from data_utils import GuidelineDoc


@dataclass
class AskResult:
    question: str
    answer: str
    sources: List[Tuple[str, str]]   # (doc_id, chunk_text)
    confidence: float
    faithfulness: float
    repaired: bool
    repair_note: str


def _looks_truncated(text: str) -> bool:
    text = text.strip()
    if not text:
        return True
    starts_mid_sentence = text[0].islower()
    ends_without_terminal_punct = text[-1] not in ".!?"
    return starts_mid_sentence or ends_without_terminal_punct


def ask(question: str,
        index: HybridIndex,
        docs_by_id: Dict[str, GuidelineDoc],
        top_k: int = 3,
        use_llm: bool = False,
        auto_repair: bool = True,
        repair_strategy: str = "semantic",
        abstain_threshold: float = 6.0) -> AskResult:
    """Answer one free-text question against the live index. If the top
    retrieved chunk looks fragmented, attempts a localized repair and keeps
    it only if it measurably helps -- otherwise rolls back automatically.
    Abstains (returns "insufficient information") if nothing in the corpus
    is genuinely relevant, rather than confidently returning an unrelated
    chunk. Uses raw (unnormalized) BM25 rather than TF-IDF cosine for this
    check: BM25's IDF term discounts words shared across most/all documents
    (e.g. this corpus's boilerplate background sentences), so it separates
    on-topic from off-topic questions far more reliably on this corpus.
    NOTE: the default threshold (6.0) was calibrated empirically against
    this project's corpus size/style -- recalibrate it if you swap in a
    larger or differently-structured corpus."""
    raw_relevance = index.max_raw_bm25(question)
    if raw_relevance < abstain_threshold:
        return AskResult(
            question,
            "I don't have enough information in this corpus to answer that question.",
            [], raw_relevance, 0.0, False,
            f"Abstained: best raw match similarity ({raw_relevance:.3f}) was below "
            f"the abstention threshold ({abstain_threshold}).")

    generate = llm_answer if use_llm else extractive_answer

    retrieved = index.retrieve(question, top_k=top_k)
    answer = generate(question, retrieved)
    confidence = retrieved[0][1] if retrieved else 0.0
    faith = faithfulness_score(answer, retrieved)

    repaired = False
    repair_note = "No repair needed -- top result did not look fragmented."

    if auto_repair and retrieved and _looks_truncated(retrieved[0][0].text):
        doc_id = retrieved[0][0].doc_id
        doc = docs_by_id.get(doc_id)
        if doc is not None:
            old_chunks = index.snapshot_region(doc_id)
            new_chunks = chunk_document(doc_id, doc.text, strategy=repair_strategy)
            index.upsert_region(doc_id, new_chunks)

            new_retrieved = index.retrieve(question, top_k=top_k)
            new_answer = generate(question, new_retrieved)
            improved = (bool(new_retrieved)
                        and not _looks_truncated(new_retrieved[0][0].text)
                        and len(new_answer) >= 0.8 * len(answer))

            if improved:
                retrieved, answer = new_retrieved, new_answer
                confidence = retrieved[0][1] if retrieved else 0.0
                faith = faithfulness_score(answer, retrieved)
                repaired = True
                repair_note = (f"Top chunk from '{doc_id}' looked truncated; "
                                f"re-chunked it with the '{repair_strategy}' strategy "
                                f"and committed the repair.")
            else:
                index.upsert_region(doc_id, old_chunks)  # rollback
                repair_note = (f"Top chunk from '{doc_id}' looked truncated, but the "
                                f"repair didn't clearly improve the result, so it was "
                                f"rolled back.")

    sources = [(c.doc_id, c.text) for c, _ in retrieved]
    return AskResult(question, answer, sources, confidence, faith, repaired, repair_note)


def interactive_session(index: HybridIndex, docs: List[GuidelineDoc], use_llm: bool = False):
    """Simple REPL: type a question, get an answer + sources + a note on
    whether the index self-corrected. Type 'exit' to stop."""
    docs_by_id = {d.doc_id: d for d in docs}
    print("Ask a clinical guideline question (type 'exit' to stop).\n")
    while True:
        try:
            q = input("Q: ").strip()
        except EOFError:
            break
        if q.lower() in {"exit", "quit", ""}:
            break
        result = ask(q, index, docs_by_id, use_llm=use_llm)
        print(f"\nA: {result.answer}")
        print(f"   confidence={result.confidence:.2f}  faithfulness={result.faithfulness:.2f}")
        if result.repaired:
            print(f"   [self-correcting index] {result.repair_note}")
        print("   Sources:")
        for doc_id, text in result.sources:
            print(f"     - [{doc_id}] {text[:100]}...")
        print()


if __name__ == "__main__":
    from data_utils import load_realmedqa, build_guideline_corpus
    from supervisor import build_initial_index

    qa_df = load_realmedqa()
    docs = build_guideline_corpus(qa_df)
    index = build_initial_index(docs, strategy="fixed")

    # Non-interactive smoke test (the __main__ block below the session call
    # also supports `python interactive.py` for a real REPL).
    docs_by_id = {d.doc_id: d for d in docs}
    for q in [
        "What should be done if INR is above 8 with no bleeding?",
        "What is the target HbA1c for adults with type 2 diabetes on metformin?",
    ]:
        r = ask(q, index, docs_by_id)
        print(f"Q: {q}\nA: {r.answer}\nrepaired={r.repaired}  note={r.repair_note}\n")
