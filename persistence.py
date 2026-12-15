"""
persistence.py
================
Saves/loads the LIVE, self-correcting index -- including every repair it has
accumulated -- so it survives a Colab runtime restart. Colab's local disk
(everything under /content that isn't in Google Drive) is wiped whenever the
runtime disconnects or is reset, so without this, every repair committed
during a session is lost the moment the session ends.

What gets saved (and why NOT the search structures):
  - `index.chunks` (every chunk, including repaired ones) -- the actual state
    that matters.
  - `docs` (the synthetic guideline documents) -- saved alongside the chunks
    rather than re-derived from RealMedQA on load, so a save always matches
    the exact corpus it was built from, even if a later `load_realmedqa()`
    call happens to pull a different row count (e.g. real Hub data vs. the
    offline synthetic fallback).
  - The TF-IDF matrix and BM25 object are deliberately NOT pickled: they are
    cheap to rebuild (`HybridIndex.build` does this in under a second even
    at RealMedQA's full scale) and rebuilding guarantees they are always
    perfectly consistent with the saved chunks, rather than risking a stale
    or corrupted search structure being restored from disk.
"""

import os
import pickle
from typing import Dict, List, Tuple

from indexing import HybridIndex
from data_utils import GuidelineDoc


def save_session(path: str, index: HybridIndex, docs: List[GuidelineDoc]):
    """Writes the current index's chunks (including any committed repairs)
    and the document list to a single pickle file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    bundle = {
        "chunks": list(index.chunks.values()),
        "docs": docs,
        "format_version": 1,
    }
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"[persistence] Saved {len(bundle['chunks'])} chunks across "
          f"{len(docs)} documents to {path}")


def load_session(path: str) -> Tuple[HybridIndex, List[GuidelineDoc], Dict[str, GuidelineDoc]]:
    """Loads a previously saved session. Rebuilds the TF-IDF/BM25 search
    structures fresh from the saved chunks (see module docstring) rather
    than unpickling them directly."""
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    docs = bundle["docs"]
    index = HybridIndex()
    index.build(bundle["chunks"])
    docs_by_id = {d.doc_id: d for d in docs}
    print(f"[persistence] Loaded {len(bundle['chunks'])} chunks across "
          f"{len(docs)} documents from {path}")
    return index, docs, docs_by_id


def load_or_build_session(path: str, strategy: str = "fixed"):
    """Convenience wrapper for notebook use: loads the saved session if one
    exists at `path`, otherwise builds a fresh index from RealMedQA and
    immediately saves it, so the very first run also has a checkpoint."""
    from data_utils import load_realmedqa, build_guideline_corpus
    from supervisor import build_initial_index

    if os.path.exists(path):
        return load_session(path)

    print(f"[persistence] No saved session found at {path}; building fresh.")
    qa_df = load_realmedqa()
    docs = build_guideline_corpus(qa_df)
    docs_by_id = {d.doc_id: d for d in docs}
    index = build_initial_index(docs, strategy=strategy)
    save_session(path, index, docs)
    return index, docs, docs_by_id


if __name__ == "__main__":
    # Round-trip test: build a small index, commit a repair, save, reload
    # from a FRESH HybridIndex object, and confirm the repair survived.
    import tempfile
    from data_utils import load_realmedqa, build_guideline_corpus
    from supervisor import build_initial_index
    from interactive import ask

    qa_df = load_realmedqa()
    docs = build_guideline_corpus(qa_df)
    docs_by_id = {d.doc_id: d for d in docs}
    index = build_initial_index(docs, strategy="fixed")

    # Trigger a real repair before saving.
    q = "What eGFR threshold requires a dose reduction of metformin?"
    r_before = ask(q, index, docs_by_id)
    print(f"Before save -- repaired this session: {r_before.repaired}")

    with tempfile.TemporaryDirectory() as tmp:
        save_path = os.path.join(tmp, "session.pkl")
        save_session(save_path, index, docs)

        # Simulate a Colab runtime restart: load into a brand-new index object.
        index2, docs2, docs_by_id2 = load_session(save_path)
        r_after = ask(q, index2, docs_by_id2, auto_repair=False)  # should already be fixed
        print(f"After reload -- answer: {r_after.answer}")
        assert r_after.answer == r_before.answer, "Reloaded index did not match pre-save state!"
        print("\nRound-trip test passed: repair survived save -> reload.")
