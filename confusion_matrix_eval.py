"""
confusion_matrix_eval.py
==========================
Produces a proper confusion matrix (with a saved image), accuracy, and
precision/recall/F1 scores for the project's one genuine classifier: the
no-ground-truth truncation heuristic (interactive._looks_truncated) acting
as a predictor of "is this a fragmentation failure?", evaluated against
diagnosis.py's exact, ground-truth-based oracle.

This is the right place for a confusion matrix in this project specifically
because it is the only component with a real predicted-vs-actual label
pair: diagnosis.py itself is a deterministic containment check (not a
classifier with error to measure), so there is nothing to build a
confusion matrix FROM for diagnosis.py alone -- see diagnosis_heuristic_eval
in evaluate.py for that reasoning.

Also produces a second confusion matrix: per-method answer correctness
(correct / incorrect) for every (method, query) pair from the main
evaluate.py run, which gives a quick visual of each method's error rate.

Outputs (written to OUT_DIR, default "outputs/"):
    confusion_matrix_diagnosis_heuristic.png
    confusion_matrix_diagnosis_heuristic.csv
    confusion_matrix_per_method.png
    accuracy_scores_summary.csv
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report,
)

from data_utils import load_realmedqa, build_guideline_corpus
from supervisor import build_initial_index, run_supervised_stream
from diagnosis import diagnose
from interactive import _looks_truncated

OUT_DIR = os.environ.get("ASCI_OUT_DIR", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# Runtime note: every repair attempt calls HybridIndex.upsert_region(), which refits
# TF-IDF/BM25 over the WHOLE corpus (~6 ms at 143 chunks, growing with corpus size).
# On the full dataset, thousands of attempts make that the dominant cost, so the
# evaluation is capped to DEFAULT_MAX_DOCS documents (pass max_docs=None for all)
# and the per-method run replays the query stream once (n_repeats=1).
DEFAULT_MAX_DOCS = 60


# ---------------------------------------------------------------------------
# 1. Confusion matrix for the diagnosis heuristic vs. the exact oracle
# ---------------------------------------------------------------------------

def evaluate_diagnosis_heuristic_confusion_matrix(docs, qa_pairs, top_k=3):
    """
    y_true : was this failure ACTUALLY fragmentation? (diagnosis.py oracle,
             uses ground truth -- only available in offline evaluation)
    y_pred : did the cheap, no-ground-truth heuristic (does the top chunk
             LOOK truncated?) predict fragmentation?
    """
    doc_by_id = {d.doc_id: d for d in docs}
    index = build_initial_index(docs, "fixed")

    y_true, y_pred = [], []
    for doc_id, query, gt in qa_pairs:
        doc = doc_by_id[doc_id]
        retrieved = index.retrieve(query, top_k=top_k)
        if not retrieved:
            continue
        oracle = diagnose(doc, query, retrieved, index, top_k, gt_sentence=gt).cause == "fragmentation"
        heuristic = _looks_truncated(retrieved[0][0].text)
        y_true.append(int(oracle))
        y_pred.append(int(heuristic))

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    labels = [0, 1]
    label_names = ["not fragmentation", "fragmentation"]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print("=== Diagnosis heuristic vs. oracle: confusion matrix ===")
    print(pd.DataFrame(cm, index=[f"true: {n}" for n in label_names],
                        columns=[f"pred: {n}" for n in label_names]))
    print(f"\nAccuracy : {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall   : {rec:.3f}")
    print(f"F1 score : {f1:.3f}")
    # labels=labels is required here: classification_report infers classes
    # from the data by default, and crashes if y_true/y_pred happen to only
    # contain one class (e.g. a qa_pairs set with no negative examples).
    print("\n" + classification_report(y_true, y_pred, labels=labels,
                                        target_names=label_names, zero_division=0))

    # --- save the raw matrix as CSV ---
    cm_df = pd.DataFrame(cm, index=[f"true_{n}" for n in label_names],
                          columns=[f"pred_{n}" for n in label_names])
    cm_df.to_csv(os.path.join(OUT_DIR, "confusion_matrix_diagnosis_heuristic.csv"))

    # --- plot and save the image ---
    fig, ax = plt.subplots(figsize=(5.5, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title(f"Diagnosis heuristic vs. oracle\nAccuracy={acc:.2f}  F1={f1:.2f}")
    plt.tight_layout()
    img_path = os.path.join(OUT_DIR, "confusion_matrix_diagnosis_heuristic.png")
    plt.savefig(img_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved: {img_path}")
    print(f"Saved: {os.path.join(OUT_DIR, 'confusion_matrix_diagnosis_heuristic.csv')}")

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ---------------------------------------------------------------------------
# 2. Accuracy scores per method (bar chart, NOT a confusion matrix)
# ---------------------------------------------------------------------------
#
# NOTE ON WHY THIS ISN'T A CONFUSION MATRIX: an earlier version of this
# function plotted correct/incorrect as a 2x2 grid per method, styled like a
# confusion matrix. That was misleading: a confusion matrix needs two real,
# independent classes (true positive/negative AND predicted positive/
# negative). Here there is only one real axis -- was the answer correct or
# not -- with no corresponding "ground-truth-incorrect" class to compare
# against. Dressing a single accuracy number up as a 2x2 matrix makes it
# LOOK like a richer evaluation than it is (the "incorrect" true-label row
# is trivially always zero). A bar chart is the honest representation of
# what this data actually shows.

def evaluate_per_method_accuracy(docs, qa_pairs, modes=("static", "diagnosis_blind", "diagnosis_guided"),
                                  n_repeats=1):
    """Runs each self-correcting mode and reports/plots plain accuracy
    (fraction of queries answered correctly) per method."""
    rows = []
    for mode in modes:
        t0 = time.time()
        logs = run_supervised_stream(docs, qa_pairs, initial_strategy="fixed",
                                      mode=mode, repair_strategy="semantic", n_repeats=n_repeats)
        elapsed = time.time() - t0
        correct = sum(1 for l in logs if l.correctness >= 1.0)
        rows.append({"method": mode, "accuracy": correct / len(logs), "n_queries": len(logs)})
        print(f"  {mode:<18} {len(logs):>4} queries in {elapsed:6.2f}s")

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(os.path.join(OUT_DIR, "accuracy_scores_summary.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(summary_df["method"], summary_df["accuracy"], color="#2e7d32")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy (exact-containment)")
    ax.set_title("Accuracy per method")
    for bar, acc in zip(bars, summary_df["accuracy"]):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.02, f"{acc:.2f}",
                ha="center", va="bottom")
    plt.xticks(rotation=15)
    plt.tight_layout()
    img_path = os.path.join(OUT_DIR, "accuracy_per_method.png")
    plt.savefig(img_path, dpi=150)
    plt.close(fig)

    print("\n=== Per-method accuracy summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved: {img_path}")
    print(f"Saved: {os.path.join(OUT_DIR, 'accuracy_scores_summary.csv')}")

    return summary_df


def build_default_qa_pairs(docs, qa_df, max_docs=DEFAULT_MAX_DOCS):
    """Per-document pairs PLUS the adversarial stress-test pairs (missing
    knowledge, retrieval miss) from evaluate.py -- needed so the confusion
    matrix actually contains both classes (fragmentation and
    not-fragmentation) rather than only positive examples."""
    n = len(docs) if max_docs is None else min(max_docs, len(docs))
    qa_pairs = []
    for i, row in qa_df.reset_index(drop=True).iloc[:n].iterrows():
        doc = docs[i]
        qa_pairs.append((doc.doc_id, row["question"], doc.gt_sentence))

    if len(docs) > 10:  # only add these if the stress-test doc indices exist
        qa_pairs.append(("doc_2", "What is the recommended surgical technique for "
                                  "aortic valve replacement in this guideline?",
                          "Perform a minimally invasive aortic valve replacement "
                          "using a transcatheter approach where anatomically suitable."))
        qa_pairs.append(("doc_9", "What physiotherapy regimen is recommended after "
                                  "hip replacement surgery?",
                          "Begin supervised physiotherapy within 24 hours of hip "
                          "replacement surgery and continue for at least six weeks."))
        qa_pairs.append(("doc_7", "Is it acceptable to give a patient with cardiac "
                                  "insufficiency an over-the-counter anti-inflammatory "
                                  "painkiller for joint pain?", docs[7].gt_sentence))
        qa_pairs.append(("doc_10", "At what systolic and diastolic reading would a "
                                   "clinic visit confirm severe high blood pressure?",
                          docs[10].gt_sentence))
    return qa_pairs


if __name__ == "__main__":
    qa_df = load_realmedqa()
    docs = build_guideline_corpus(qa_df)
    qa_pairs = build_default_qa_pairs(docs, qa_df)
    t_start = time.time()

    evaluate_diagnosis_heuristic_confusion_matrix(docs, qa_pairs)
    print("\n" + "=" * 70 + "\n")
    evaluate_per_method_accuracy(docs, qa_pairs)
    print(f"\nTotal runtime: {time.time() - t_start:.2f}s")
