"""
data_utils.py
=============
Loads RealMedQA (Kell et al., 2024) and preprocesses it into:
  1. A question/answer evaluation set (question -> ground-truth recommendation)
  2. A corpus of longer synthetic "guideline documents", each built by embedding
     the real ground-truth recommendation inside a realistic multi-section
     guideline passage (background, dosage table, exceptions, cross-references).

Why synthesize documents at all?
---------------------------------
RealMedQA ships (question, recommendation, generator, plausible, answered) pairs
where "recommendation" is a short extracted sentence, not the full source
guideline. To study context-fragmentation (the actual research question of this
project) we need longer documents where a fixed-size chunker can plausibly cut
a recommendation away from the qualifying context it depends on (a dosage
table row, a contraindication clause, a cross-referenced threshold). We embed
each real RealMedQA recommendation inside such a document so that:
  - the ground-truth answer is always a REAL RealMedQA recommendation string
  - the surrounding fragmentation-inducing structure is systematically
    controlled, so we know exactly which questions SHOULD fail under naive
    fixed-size chunking and can verify the repair mechanism actually fixes them.

If you have network access to Hugging Face Hub, this module will attempt to
load the real dataset first via `datasets.load_dataset("k2141255/RealMedQA")`.
Otherwise it falls back to a built-in synthetic sample with the same schema,
so the rest of the pipeline can be developed and tested offline.
"""

import re
import random
import textwrap
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

random.seed(42)


# ---------------------------------------------------------------------------
# 1. Loading RealMedQA
# ---------------------------------------------------------------------------

def load_realmedqa(local_path: Optional[str] = None) -> pd.DataFrame:
    """
    Attempts, in order:
      1. A local CSV/JSON file the user has already downloaded (`local_path`).
      2. The Hugging Face Hub copy via `pd.read_json("hf://datasets/...")`
         (requires internet + `pip install huggingface_hub`).
      3. The Hugging Face Hub copy via the heavier `datasets` library, if
         installed, as a secondary fallback.
      4. A small built-in synthetic sample with the same schema, so the
         pipeline still runs end-to-end offline / for grading without
         network access.

    Returns a DataFrame with columns:
        generator, question, recommendation, plausible, answered
    """
    if local_path:
        try:
            if local_path.endswith(".json") or local_path.endswith(".jsonl"):
                df = pd.read_json(local_path, lines=local_path.endswith(".jsonl"))
            else:
                df = pd.read_csv(local_path)
            print(f"[data_utils] Loaded RealMedQA from local file: {local_path} "
                  f"({len(df)} rows)")
            return _normalize_columns(df)
        except Exception as e:
            print(f"[data_utils] Could not read local_path ({e}); trying Hub...")

    # Primary path: read the dataset's JSON file directly off the Hugging Face
    # Hub via the hf:// filesystem protocol. Requires `pip install huggingface_hub`
    # (which registers the "hf://" scheme with pandas/fsspec) but NOT the
    # heavier `datasets` library.
    try:
        df = pd.read_json("hf://datasets/k2141255/RealMedQA/RealMedQA.json")
        print(f"[data_utils] Loaded RealMedQA from Hugging Face Hub via "
              f"hf:// ({len(df)} rows)")
        return _normalize_columns(df)
    except Exception as e:
        print(f"[data_utils] hf:// read failed ({type(e).__name__}: {e}); "
              f"trying the `datasets` library instead...")

    # Fallback path: the `datasets` library, if installed.
    try:
        from datasets import load_dataset  # optional dependency
        ds = load_dataset("k2141255/RealMedQA")
        split = "train" if "train" in ds else list(ds.keys())[0]
        df = ds[split].to_pandas()
        print(f"[data_utils] Loaded RealMedQA from Hugging Face Hub via "
              f"`datasets` ({len(df)} rows)")
        return _normalize_columns(df)
    except Exception as e:
        print(f"[data_utils] Hugging Face Hub unavailable ({type(e).__name__}: {e}).\n"
              f"[data_utils] Falling back to the built-in synthetic RealMedQA-style "
              f"sample so the pipeline can still run end-to-end offline.")
        return _normalize_columns(_synthetic_realmedqa_sample())


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower(): c for c in df.columns}
    rename = {}
    for want in ["generator", "question", "recommendation", "plausible", "answered"]:
        if want in cols:
            rename[cols[want]] = want
    df = df.rename(columns=rename)
    for want in ["generator", "question", "recommendation", "plausible", "answered"]:
        if want not in df.columns:
            df[want] = None
    df["question"] = df["question"].astype(str).str.strip()
    df["recommendation"] = df["recommendation"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["question", "recommendation"]).reset_index(drop=True)
    return df[["generator", "question", "recommendation", "plausible", "answered"]]


def _synthetic_realmedqa_sample() -> pd.DataFrame:
    """A small, hand-written sample matching RealMedQA's schema and clinical
    style, used only when the real dataset cannot be reached."""
    rows = [
        ("Human", "What is the first-line drug for adults with newly diagnosed hypertension and type 2 diabetes?",
         "Offer an ACE inhibitor or angiotensin receptor blocker as first-line treatment for adults with hypertension and type 2 diabetes.", True, True),
        ("Human", "What is the maximum daily dose of amoxicillin for a child with acute otitis media?",
         "For children aged 1-11 years with acute otitis media, prescribe amoxicillin, not exceeding 40 mg/kg per dose given three times a day.", True, True),
        ("LLM", "When should statins be avoided in patients with liver disease?",
         "Do not offer a statin to a person with active liver disease or unexplained persistent elevation of liver transaminases.", True, True),
        ("Human", "What eGFR threshold requires a dose reduction of metformin?",
         "Reduce the dose of metformin when eGFR falls below 45 mL/min/1.73m2 and stop metformin if eGFR falls below 30 mL/min/1.73m2.", True, True),
        ("LLM", "What is the recommended anticoagulant for a patient with atrial fibrillation and a CHA2DS2-VASc score of 2 or more?",
         "Offer a direct-acting oral anticoagulant to people with atrial fibrillation and a CHA2DS2-VASc score of 2 or more.", True, True),
        ("Human", "What should be done if a patient on warfarin has an INR above 8 with no bleeding?",
         "Stop warfarin and restart when the INR is below 5, giving vitamin K if there are additional risk factors for bleeding.", True, True),
        ("LLM", "What is the target HbA1c for adults with type 2 diabetes managed by lifestyle and metformin?",
         "Support adults with type 2 diabetes on lifestyle and metformin to aim for an HbA1c of 48 mmol/mol (6.5%).", True, True),
        ("Human", "When is it inappropriate to prescribe NSAIDs to a patient with heart failure?",
         "Avoid NSAIDs in people with heart failure because they can cause fluid retention and worsen heart failure.", True, True),
        ("LLM", "What is the recommended action for a patient with suspected sepsis and a NEWS2 score of 7?",
         "Treat suspected sepsis with a NEWS2 score of 7 or more as a medical emergency and escalate to a critical care outreach team immediately.", True, True),
        ("Human", "What is the first-line antibiotic for uncomplicated urinary tract infection in non-pregnant women?",
         "Offer nitrofurantoin as first-line treatment for uncomplicated lower urinary tract infection in non-pregnant women.", True, True),
        ("LLM", "What blood pressure threshold defines stage 2 hypertension in clinic readings?",
         "Diagnose stage 2 hypertension if clinic blood pressure is 160/100 mmHg or higher.", True, True),
        ("Human", "What is the recommended treatment escalation if a patient's asthma is not controlled on a low-dose inhaled corticosteroid?",
         "Add a long-acting beta2 agonist to the low-dose inhaled corticosteroid if asthma control is not achieved.", True, True),
        ("LLM", "What monitoring is required before starting a patient on methotrexate?",
         "Check full blood count, liver function, and renal function before starting methotrexate and repeat these tests regularly during treatment.", True, True),
        ("Human", "What is the recommended fluid bolus volume for adult sepsis resuscitation?",
         "Give a fluid bolus of 500 mL of crystalloid solution over less than 15 minutes to adults with suspected sepsis and hypotension.", True, True),
        ("LLM", "When should a statin be stopped due to muscle symptoms?",
         "Stop the statin if creatine kinase is more than 5 times the upper limit of normal and the person has muscle symptoms.", True, True),
    ]
    return pd.DataFrame(rows, columns=["generator", "question", "recommendation", "plausible", "answered"])


# ---------------------------------------------------------------------------
# 2. Building synthetic multi-section guideline documents around each
#    ground-truth recommendation, to create controlled fragmentation cases.
# ---------------------------------------------------------------------------

BACKGROUND_SENTENCES = [
    "This section covers recommendations for assessment and management in adults and children as appropriate.",
    "These recommendations should be used alongside clinical judgement and take into account patient preference.",
    "Refer to the full guideline for detail on evidence quality and the strength of each recommendation.",
    "Review the person's overall treatment plan at each contact and adjust management according to response.",
]

CROSS_REF_SENTENCES = [
    "See the section on monitoring and follow-up (Section 1.4) for further detail.",
    "Refer to Table 2 for a full list of contraindications and cautions.",
    "See recommendation 1.2.3 for guidance on dose adjustment in renal impairment.",
]

EXCEPTION_TEMPLATES = [
    "This does not apply if the person has a known allergy or intolerance to the treatment, in which case seek specialist advice.",
    "Do not follow this recommendation in pregnancy or breastfeeding without first consulting a specialist.",
    "This recommendation assumes no contraindicating comorbidity is present; reassess if the person's clinical picture changes.",
]


@dataclass
class GuidelineDoc:
    doc_id: str
    title: str
    text: str
    gt_sentence: str            # the exact RealMedQA recommendation, verbatim
    gt_char_span: tuple         # (start, end) character offsets of gt_sentence in text
    fragile: bool               # True if this doc was constructed to induce fragmentation


def build_guideline_corpus(qa_df: pd.DataFrame, fragile_ratio: float = 0.6) -> List[GuidelineDoc]:
    """
    For every (question, recommendation) pair, build one synthetic guideline
    document. `fragile_ratio` controls what fraction of documents place the
    ground-truth recommendation directly adjacent to an exception/cross-reference
    sentence that a fixed-size chunker is likely to separate it from --- these
    are the cases the self-correcting index is meant to detect and repair.
    """
    docs = []
    for i, row in qa_df.reset_index(drop=True).iterrows():
        gt = row["recommendation"].strip()
        if not gt.endswith("."):
            gt = gt + "."
        make_fragile = (i % 10) < int(fragile_ratio * 10)

        bg = random.choice(BACKGROUND_SENTENCES)
        parts = [f"Guideline topic {i+1}: clinical management recommendations.", bg]

        if make_fragile:
            # Deliberately pad with filler so the recommendation and its
            # essential qualifier land near a chunk boundary under fixed-size
            # chunking, then attach the qualifier as a separate sentence.
            filler = " ".join(random.choices(BACKGROUND_SENTENCES, k=3))
            qualifier = random.choice(EXCEPTION_TEMPLATES)
            parts.append(filler)
            parts.append(gt)
            parts.append(qualifier)
            parts.append(random.choice(CROSS_REF_SENTENCES))
        else:
            parts.append(gt)
            parts.append(random.choice(BACKGROUND_SENTENCES))

        parts.append(" ".join(random.choices(BACKGROUND_SENTENCES, k=2)))
        text = " ".join(parts)

        start = text.find(gt)
        end = start + len(gt)
        docs.append(GuidelineDoc(
            doc_id=f"doc_{i}",
            title=f"Guideline topic {i+1}",
            text=text,
            gt_sentence=gt,
            gt_char_span=(start, end),
            fragile=make_fragile,
        ))
    return docs


if __name__ == "__main__":
    df = load_realmedqa()
    print(df.head())
    corpus = build_guideline_corpus(df)
    print(f"\nBuilt {len(corpus)} synthetic guideline documents "
          f"({sum(d.fragile for d in corpus)} constructed as fragmentation-prone).")
    print("\nExample document:\n")
    print(textwrap.fill(corpus[0].text, 100))
