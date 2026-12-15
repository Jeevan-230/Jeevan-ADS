# Adaptive Self-Correcting Indexes for Clinical Guideline RAG

Diagnosing and repairing the root causes of hallucination in agentic RAG via self-correcting indexes,
evaluated on clinical guideline question answering (RealMedQA, NICE recommendations).

A supervisor loop detects a failed RAG answer, diagnoses why it failed (fragmentation, retrieval miss,
missing knowledge, or generation error), re-chunks only the affected document when the cause is
fragmentation, and keeps the repair only if it passes validation.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python evaluate.py              # baselines vs. diagnosis-blind vs. diagnosis-guided
python confusion_matrix_eval.py # confusion matrix, accuracy scores, images
python interactive.py           # ask your own questions
```

Results go to `outputs/` (override with `ASCI_OUT_DIR`).

`load_realmedqa()` tries, in order: a local file, `pd.read_json("hf://datasets/k2141255/RealMedQA/RealMedQA.json")`,
the `datasets` library, then a small built-in sample with the same schema so everything runs offline.

## Google Colab

Open `notebooks/ASCI_clinical_rag_colab.ipynb` and run the cells top to bottom. The index is saved to Google
Drive (`persistence.py`), so repairs survive a runtime restart.

## Layout

| File | Role |
|---|---|
| `data_utils.py` | RealMedQA loading and synthetic guideline-document construction |
| `chunking.py` | Fixed-size, semantic and hierarchical chunkers |
| `indexing.py` | Hybrid TF-IDF + BM25 index with per-document upsert |
| `generation.py` | Extractive (default) and optional Claude-backed answers; scoring |
| `safety_checks.py` | Negation and polarity checks for faithfulness metrics |
| `failure_detection.py` | Decides whether an answer is a failure |
| `diagnosis.py` | Root-cause classifier |
| `repair.py` | Localized re-chunking plus validate-before-commit |
| `supervisor.py` | The detect, diagnose, repair, validate loop |
| `evaluate.py` | Full experiment |
| `interactive.py` | Free-text Q&A with heuristic self-correction and abstention |
| `persistence.py` | Save and load a session |
| `confusion_matrix_eval.py` | Confusion matrix and accuracy plots for the diagnosis heuristic |

## Known limitations

- Retrieval is TF-IDF/BM25, a stand-in for a dense embedding model.
- Every repair refits the TF-IDF/BM25 index over the whole corpus, so runtime grows with corpus size.
  `confusion_matrix_eval.py` caps documents (`max_docs`, default 60) for speed; pass `max_docs=None` for all.
- The default generator is extractive, so generation-side hallucination is not exercised unless you set
  `ANTHROPIC_API_KEY` and use `generation.llm_answer`.
- Diagnosis uses ground-truth text matching, which is only available in offline evaluation.
- On the full dataset the self-correcting modes currently trail static semantic/hierarchical chunking;
  the validation gate is the suspected cause.
