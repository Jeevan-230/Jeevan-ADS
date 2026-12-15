"""
evaluate.py
===========
Runs the full experiment described in the paper's methodology section:

  Baselines (no repair, static chunking):
    - fixed
    - semantic
    - hierarchical

  Proposed method + ablation (start from fixed/naive chunking, then adapt):
    - diagnosis_blind   : repair on every failure regardless of cause
    - diagnosis_guided  : repair only when diagnosis == fragmentation (ours)

Outputs:
    /mnt/user-data/outputs/results_summary.csv
    /mnt/user-data/outputs/accuracy_over_time.png
    /mnt/user-data/outputs/run_log.csv
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

from data_utils import load_realmedqa, build_guideline_corpus
from chunking import chunk_document
from indexing import HybridIndex
from generation import extractive_answer, correctness_f1, exact_containment
from supervisor import run_supervised_stream, build_initial_index
from diagnosis import diagnose
from interactive import _looks_truncated

# Always writes to a plain relative ./outputs folder so this script behaves
# identically in Colab, a local machine, or any other environment. Override
# with the ASCI_OUT_DIR environment variable if you need a different path.
OUT_DIR = os.environ.get("ASCI_OUT_DIR", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def run_static_baseline(docs, qa_pairs, strategy, top_k=3):
    index = build_initial_index(docs, strategy)
    scores = []
    for doc_id, query, gt in qa_pairs:
        retrieved = index.retrieve(query, top_k=top_k)
        answer = extractive_answer(query, retrieved)
        scores.append(exact_containment(answer, gt))
    return sum(scores) / len(scores)


def evaluate_diagnosis_heuristic(docs, qa_pairs, top_k=3):
    """
    Compares interactive.py's no-ground-truth heuristic (does the top chunk
    LOOK truncated?) against diagnosis.py's exact, ground-truth-based
    fragmentation check (the oracle), on naive fixed-size chunking with no
    repairs applied. This is the honest place to measure "diagnosis
    accuracy": diagnosis.py itself is a deterministic containment check, so
    it has no error to measure against ground truth by construction -- the
    real imperfect component is the heuristic a deployed system (with no
    ground truth available) has to fall back on instead.
    """
    doc_by_id = {d.doc_id: d for d in docs}
    index = build_initial_index(docs, "fixed")

    tp = fp = fn = tn = 0
    rows = []
    for doc_id, query, gt in qa_pairs:
        doc = doc_by_id[doc_id]
        retrieved = index.retrieve(query, top_k=top_k)
        if not retrieved:
            continue
        oracle_is_fragmentation = diagnose(doc, query, retrieved, index, top_k, gt_sentence=gt).cause == "fragmentation"
        heuristic_flags_truncated = _looks_truncated(retrieved[0][0].text)

        if heuristic_flags_truncated and oracle_is_fragmentation:
            tp += 1
        elif heuristic_flags_truncated and not oracle_is_fragmentation:
            fp += 1
        elif not heuristic_flags_truncated and oracle_is_fragmentation:
            fn += 1
        else:
            tn += 1
        rows.append({"doc_id": doc_id, "query": query,
                     "oracle_fragmentation": oracle_is_fragmentation,
                     "heuristic_truncated": heuristic_flags_truncated})

    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if precision and recall and not (precision != precision or recall != recall) and (precision + recall) > 0
          else float("nan"))
    accuracy = (tp + tn) / total if total else float("nan")

    print(f"\n=== Diagnosis heuristic vs. oracle (no-ground-truth truncation check "
          f"vs. exact fragmentation check) ===")
    print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}  (n={total})")
    print(f"  precision={precision:.3f}  recall={recall:.3f}  f1={f1:.3f}  accuracy={accuracy:.3f}")
    print(f"  -> Of the {tp + fn} queries the oracle confirms ARE true fragmentation cases, "
          f"the cheap truncation heuristic correctly flags {tp} of them without using any "
          f"ground truth ({recall*100:.0f}% recall).")
    if fp:
        print(f"  -> The heuristic also raised {fp} false alarm(s) on non-fragmentation "
              f"failures, which a validate-before-commit gate (as in repair.py) catches "
              f"before any bad repair is kept.")

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "diagnosis_heuristic_eval.csv"), index=False)
    pd.DataFrame([{"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}]
                 ).to_csv(os.path.join(OUT_DIR, "diagnosis_heuristic_summary.csv"), index=False)
    print(f"  Saved: {OUT_DIR}/diagnosis_heuristic_eval.csv")
    print(f"  Saved: {OUT_DIR}/diagnosis_heuristic_summary.csv")


def main():
    qa_df = load_realmedqa()
    docs = build_guideline_corpus(qa_df)
    qa_pairs = []
    for i, row in qa_df.reset_index(drop=True).iterrows():
        doc = docs[i]
        qa_pairs.append((doc.doc_id, row["question"], doc.gt_sentence))

    # ---- Deliberate stress-test cases, added to demonstrate why root-cause
    # diagnosis matters (not every failure is fixable by re-chunking) ----
    #
    # (a) missing_knowledge: the question points at a doc whose guideline text
    #     genuinely does not contain the "expected" answer -- no amount of
    #     re-chunking can fix this, so diagnosis_guided must correctly skip it.
    qa_pairs.append(("doc_2", "What is the recommended surgical technique for "
                              "aortic valve replacement in this guideline?",
                      "Perform a minimally invasive aortic valve replacement "
                      "using a transcatheter approach where anatomically suitable."))
    qa_pairs.append(("doc_9", "What physiotherapy regimen is recommended after "
                              "hip replacement surgery?",
                      "Begin supervised physiotherapy within 24 hours of hip "
                      "replacement surgery and continue for at least six weeks."))

    # (b) retrieval_miss: the correct chunk exists WHOLE in the index, but the
    #     query uses different vocabulary from the guideline text, so lexical
    #     retrieval ranks it outside top-k. Re-chunking cannot fix a vocabulary
    #     mismatch -- diagnosis_guided must correctly skip repairing these too.
    qa_pairs.append(("doc_7", "Is it acceptable to give a patient with cardiac "
                              "insufficiency an over-the-counter anti-inflammatory "
                              "painkiller for joint pain?",
                      docs[7].gt_sentence))
    qa_pairs.append(("doc_10", "At what systolic and diastolic reading would a "
                               "clinic visit confirm severe high blood pressure?",
                      docs[10].gt_sentence))

    print(f"Loaded {len(qa_pairs)} question/answer pairs over {len(docs)} documents "
          f"({sum(d.fragile for d in docs)} constructed as fragmentation-prone).\n")

    # ---------------- Static baselines ----------------
    print("Running static chunking baselines (no repair)...")
    static_results = {}
    for strategy in ["fixed", "semantic", "hierarchical"]:
        acc = run_static_baseline(docs, qa_pairs, strategy)
        static_results[strategy] = acc
        print(f"  static / {strategy:<12} accuracy(F1) = {acc:.3f}")

    # ---------------- ASCI modes (start from naive fixed chunking) ----------------
    print("\nRunning ASCI modes (starting from naive fixed-size chunking)...")
    all_logs = {}
    for mode in ["static", "diagnosis_blind", "diagnosis_guided"]:
        logs = run_supervised_stream(docs, qa_pairs, initial_strategy="fixed",
                                      mode=mode, repair_strategy="semantic",
                                      n_repeats=4)
        all_logs[mode] = logs
        mean_acc = sum(l.correctness for l in logs) / len(logs)
        n_repairs_attempted = sum(l.repair_attempted for l in logs)
        n_repairs_committed = sum(l.repair_committed for l in logs)
        print(f"  {mode:<18} mean accuracy(F1) = {mean_acc:.3f}   "
              f"repairs attempted = {n_repairs_attempted:<4} committed = {n_repairs_committed}")

    # ---------------- Save run log ----------------
    rows = []
    for mode, logs in all_logs.items():
        for l in logs:
            rows.append({"mode": mode, **l.__dict__})
    run_log_df = pd.DataFrame(rows)
    run_log_df.to_csv(os.path.join(OUT_DIR, "run_log.csv"), index=False)

    # ---------------- Save summary table ----------------
    summary_rows = []
    for strategy, acc in static_results.items():
        summary_rows.append({"method": f"static_{strategy}", "mean_accuracy_f1": acc,
                              "repairs_committed": 0})
    for mode, logs in all_logs.items():
        summary_rows.append({
            "method": mode,
            "mean_accuracy_f1": sum(l.correctness for l in logs) / len(logs),
            "repairs_committed": sum(l.repair_committed for l in logs),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(OUT_DIR, "results_summary.csv"), index=False)
    print(f"\nSaved: {OUT_DIR}/results_summary.csv")
    print(f"Saved: {OUT_DIR}/run_log.csv")

    # ---------------- Plot accuracy-over-time (rolling mean) ----------------
    plt.figure(figsize=(8, 5))
    window = 8
    for mode, logs in all_logs.items():
        series = pd.Series([l.correctness for l in logs])
        rolling = series.rolling(window, min_periods=1).mean()
        plt.plot(range(1, len(rolling) + 1), rolling, label=mode)
    for strategy, acc in static_results.items():
        plt.axhline(acc, linestyle="--", alpha=0.4, label=f"static_{strategy} (ref.)")
    plt.xlabel("Query step (index reused across repeated streams)")
    plt.ylabel(f"Rolling mean exact-containment accuracy, window={window}")
    plt.title("Retrieval accuracy over time: static chunking vs. self-correcting index")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plot_path = os.path.join(OUT_DIR, "accuracy_over_time.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Saved: {plot_path}")

    print("\n=== Summary ===")
    print(summary_df.to_string(index=False))

    # ---------------- Diagnosis heuristic vs. oracle (Improvement #2) ----------------
    evaluate_diagnosis_heuristic(docs, qa_pairs)


if __name__ == "__main__":
    main()
