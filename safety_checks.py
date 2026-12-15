"""
safety_checks.py
==================
Fixes a real blind spot in token-overlap metrics: Jaccard/F1-style scoring
(generation.faithfulness_score, generation.correctness_f1) cannot detect a
NEGATION FLIP. "Do not use X in renal impairment" and "Use X in renal
impairment" share almost every token, so a system that hallucinated the
exact opposite of a safety recommendation would still score as faithful.

generation.exact_containment is already safe against this for the offline
evaluation harness (a missing "not" breaks the verbatim substring match),
but the token-overlap metrics are not, and those are the ONLY faithfulness
signal available whenever the generator can paraphrase -- i.e. whenever
generation.llm_answer() is used instead of the extractive default. This
module adds a negation-polarity check and wraps the vulnerable metrics so
they can no longer be fooled by a negation flip.

Scope and limitation: this is a presence-of-cue heuristic, not real NLI --
it does not resolve scope (e.g. nested negation, "not uncommon") and should
be read as a cheap, fast first line of defense, not a substitute for an
NLI/entailment model in a production system.
"""

import re
from typing import List, Tuple

from generation import correctness_f1, faithfulness_score
from chunking import Chunk

# Two tiers, deliberately kept separate:
#
# PARTICLE_CUES are grammatical negators -- they flip the polarity of
# whatever verb they attach to. Used for the answer-vs-reference mismatch
# check, because mixing them with action verbs causes a double-negative
# collision: "Stop the statin" vs "Do not stop the statin" both contain the
# word "stop", so a combined cue list sees negation in BOTH and wrongly
# cancels out -- exactly the opposite instruction gets missed.
PARTICLE_CUES = [
    "do not", "does not", "did not", "should not", "must not", "cannot",
    "can not", "can't", "don't", "doesn't", "didn't", "shouldn't", "mustn't",
    "not", "no", "none", "never", "without",
]

# ACTION_CUES are negative-polarity content verbs -- safety-relevant on
# their own (used for severity tagging) but NOT used for the mismatch check,
# since "stop"/"avoid" can appear in both a positive instruction ("Stop the
# statin") and its own negation ("Do not stop the statin").
ACTION_CUES = ["avoid", "stop", "discontinue", "contraindicated", "unsuitable", "ineligible"]

NEGATION_CUES = PARTICLE_CUES + ACTION_CUES  # kept for fragmentation_severity's broader sweep


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _contains_any(text: str, cues: list) -> bool:
    t = _normalize(text)
    return any(re.search(rf"\b{re.escape(cue)}\b", t) for cue in cues)


def has_negation(text: str) -> bool:
    """Grammatical-negation-only check (particles), used by negation_mismatch."""
    return _contains_any(text, PARTICLE_CUES)


def _content_overlap(a: str, b: str) -> float:
    """Jaccard overlap on tokens, EXCLUDING the negation cues themselves, so
    overlap reflects whether the two texts are 'about the same thing' --
    used as a gate so the negation check only fires when the two texts are
    plausibly describing the same recommendation, not two unrelated ones."""
    cue_tokens = set(w for cue in NEGATION_CUES for w in cue.split())
    ta = set(_normalize(a).split()) - cue_tokens
    tb = set(_normalize(b).split()) - cue_tokens
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# Antonym verb pairs: (positive-polarity verb, negative-polarity verb).
# These flip clinical meaning even with NO grammatical negation particle
# present ("Use X" vs "Avoid X" -- no "not" anywhere), so presence/absence
# of a particle alone cannot resolve polarity; the two tiers must be
# combined into a single polarity score (below), not compared independently
# -- comparing them independently is exactly what caused "do not offer" (a
# particle + a positive verb) to be wrongly flagged against "avoid" (a bare
# negative verb, no particle) even though both mean the same thing.
ANTONYM_VERB_PAIRS = [
    ("use", "avoid"), ("offer", "avoid"), ("give", "avoid"), ("give", "withhold"),
    ("start", "stop"), ("start", "discontinue"), ("continue", "stop"),
    ("continue", "discontinue"), ("increase", "decrease"), ("increase", "reduce"),
    ("raise", "lower"),
]
_POSITIVE_VERBS = {x for x, _ in ANTONYM_VERB_PAIRS}
_NEGATIVE_VERBS = {y for _, y in ANTONYM_VERB_PAIRS} | set(ACTION_CUES)


def _polarity(text: str) -> int:
    """Resolves a single +1 (positive instruction) / -1 (negative
    instruction) polarity score per text, correctly handling double
    negation: a negative-polarity verb (e.g. "stop", "avoid") negated by a
    particle (e.g. "do not stop") flips back to positive. Defaults to +1
    when no explicit action verb is present (a plain recommendation stated
    without "avoid"/"stop" etc. is treated as a positive instruction)."""
    tokens = set(_normalize(text).split())
    if tokens & _NEGATIVE_VERBS:
        base = -1
    elif tokens & _POSITIVE_VERBS:
        base = 1
    else:
        base = 1
    if has_negation(text):  # grammatical particle present -> flip
        base = -base
    return base


def negation_mismatch(answer: str, reference: str, overlap_threshold: float = 0.3) -> bool:
    """True if `answer` and `reference` are plausibly about the same
    recommendation (sufficient non-negation-cue token overlap) but resolve
    to opposite polarity -- covers a bare particle flip ("X" vs "not X"),
    an antonym-verb flip ("use" vs "avoid") with no particle at all, AND a
    double-negation case ("stop" vs "do not stop", or "avoid" vs "do not
    offer") via the single combined polarity score above."""
    if _content_overlap(answer, reference) < overlap_threshold:
        return False  # not clearly about the same thing; not our call to make
    return _polarity(answer) != _polarity(reference)


def safety_aware_correctness_f1(answer: str, ground_truth: str) -> float:
    """Drop-in replacement for generation.correctness_f1 that zeroes out the
    score on a detected negation flip, instead of rewarding high token
    overlap for the opposite clinical meaning."""
    if negation_mismatch(answer, ground_truth):
        return 0.0
    return correctness_f1(answer, ground_truth)


def safety_aware_faithfulness(answer: str, retrieved: List[Tuple[Chunk, float]]) -> float:
    """Drop-in replacement for generation.faithfulness_score with the same
    negation-flip guard, checked against the concatenated retrieved context
    (this is the metric that matters most once an LLM generator is used,
    since it can paraphrase freely and exact_containment no longer applies)."""
    context = " ".join(c.text for c, _ in retrieved)
    if negation_mismatch(answer, context):
        return 0.0
    return faithfulness_score(answer, retrieved)


def fragmentation_severity(gt_sentence: str) -> str:
    """Tags a fragmentation diagnosis as 'safety_critical' if the sentence
    being fragmented contains a negation cue at all. Rationale: ANY split of
    a negated clinical statement risks separating the negation from the
    content it governs (e.g. a chunk boundary landing between 'do not' and
    the drug name), which is a materially more dangerous failure than
    fragmenting a purely positive instruction. This is a conservative,
    sentence-level proxy rather than an exact boundary-position check --
    cheap to compute and errs toward over-flagging rather than under-flagging."""
    # Uses the broader cue set (particles + action verbs): for severity
    # tagging, "Avoid NSAIDs in heart failure" is just as safety-sensitive
    # as "Do not use NSAIDs in heart failure", even with no grammatical
    # negator -- unlike the mismatch check above, there's no double-negative
    # collision risk here since we're checking one sentence, not comparing two.
    return "safety_critical" if _contains_any(gt_sentence, NEGATION_CUES) else "standard"


if __name__ == "__main__":
    # A small adversarial set demonstrating the blind spot and the fix.
    cases = [
        ("Offer an ACE inhibitor to adults with hypertension and type 2 diabetes.",
         "Do not offer an ACE inhibitor to adults with hypertension and type 2 diabetes."),
        ("Stop the statin if creatine kinase is more than 5 times the upper limit of normal.",
         "Do not stop the statin if creatine kinase is more than 5 times the upper limit of normal."),
        ("Use nitrofurantoin as first-line treatment for uncomplicated UTI.",
         "Avoid nitrofurantoin as first-line treatment for uncomplicated UTI."),
    ]
    print(f"{'old F1 (token overlap)':<26}{'new safety-aware F1':<22}negation_mismatch\n" + "-" * 70)
    for answer, ground_truth in cases:
        old = correctness_f1(answer, ground_truth)
        new = safety_aware_correctness_f1(answer, ground_truth)
        flag = negation_mismatch(answer, ground_truth)
        print(f"{old:<26.2f}{new:<22.2f}{flag}")

    print("\nNegative controls (should NOT be flagged):")
    negative_controls = [
        ("Offer an ACE inhibitor to adults with hypertension and type 2 diabetes.",
         "Offer an ACE inhibitor to adults with hypertension and type 2 diabetes."),  # identical
        ("Do not offer a statin to a person with active liver disease.",
         "Avoid statins in people with active liver disease."),  # both negative, legitimately agree
        ("Stop warfarin and restart when the INR is below 5.",
         "Stop warfarin and restart when the INR is below five."),  # trivial phrasing diff
    ]
    for answer, ground_truth in negative_controls:
        flag = negation_mismatch(answer, ground_truth)
        print(f"  mismatch={flag}   (expected False)  -- '{answer[:45]}...'")
