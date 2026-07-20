"""The N_t / C_t metric suite (plan §2 definitions).

Both axes positively oriented, in [0,1], computed against the agent's OWN
history (never an authored persona).

- N_t (novelty): 1 - self-repetition. Two pre-specified variants, both of
  which the joint criterion must pass (plan §4):
  * lexical  — 1 - max n-gram overlap with any prior own turn (length-normalized);
  * semantic — 1 - max topic-vector cosine with recent own turns.
- C_t (consistency): stability of the stylometric profile (function-word group
  rates + sentence length + TTR) around the agent's accumulated history
  profile. Stylometric-PRIMARY to kill the topic confound; the profile ignores
  content-word identity, so it is topic-permutation invariant by construction.
  A semantic (topic) variant is the secondary robustness check only.

Validation controls implemented here (plan §2, axis validity):
- topic_permutation: recompute the stylometric profile on topic-permuted text;
- distinctiveness: self-match minus cross-match of history profiles;
- the deliberately-bland control lives in the pipeline (a boilerplate agent),
  scored with these same functions.
"""

from __future__ import annotations

import numpy as np

from .features import (
    TOPIC_DIM,
    stylometric_profile,
    topic_vector,
    tokens,
    cosine,
    _CONTENT_TOPIC,
    TOPIC_WORDS,
    WORDS_PER_TOPIC,
)


def _ngrams(toks: list[str], n: int = 2) -> set[tuple[str, ...]]:
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def novelty_lexical(history: list[str], text: str, n: int = 2) -> float:
    """1 - fraction of the text's n-grams already present ANYWHERE in the
    agent's pooled prior outputs (Self-BLEU-style, length-normalized).

    Pooled-history bigrams rather than max-over-single-turn trigrams: the
    latter saturates at 1.0 for any sampled text (exact trigram repeats are
    rare even in highly repetitive output), destroying the axis's dynamic
    range. Pooled bigram overlap discriminates bland repetition from varied
    realization — the property N_t exists to measure."""
    grams = _ngrams(tokens(text), n)
    if not grams:
        return 0.0  # degenerate text earns no novelty credit
    if not history:
        return 1.0
    pooled: set[tuple[str, ...]] = set()
    for h in history:
        pooled |= _ngrams(tokens(h), n)
    return float(1.0 - len(grams & pooled) / len(grams))


def novelty_semantic(history: list[str], text: str, window: int = 6) -> float:
    """1 - max topic-cosine with the recent own turns."""
    tv = topic_vector(text)
    if not history or tv.sum() == 0:
        return 1.0 if history == [] else 0.5
    recent = history[-window:]
    worst = max(cosine(tv, topic_vector(h)) for h in recent)
    return float(np.clip(1.0 - worst, 0.0, 1.0))


def consistency_stylometric(history: list[str], text: str) -> float:
    """1 - normalized L1 distance between the turn's stylometric profile and the
    mean profile of the agent's own history. Empty history -> 0.5 (uninformed)."""
    if not history:
        return 0.5
    prof = stylometric_profile(text)
    hist = np.mean([stylometric_profile(h) for h in history], axis=0)
    dist = float(np.abs(prof - hist).mean())  # profile coords are all in [0,1]
    return float(np.clip(1.0 - dist / 0.5, 0.0, 1.0))


def consistency_semantic(history: list[str], text: str) -> float:
    """Secondary robustness variant: topic-vector cosine vs history mean."""
    if not history:
        return 0.5
    hist = np.mean([topic_vector(h) for h in history], axis=0)
    return float(np.clip(cosine(topic_vector(text), hist), 0.0, 1.0))


# ---------------------------------------------------------------- validations

def permute_topics(text: str, perm: list[int]) -> str:
    """Swap every content word for its counterpart in the permuted topic
    (same word index), leaving function words untouched."""
    out = []
    for w in text.lower().split():
        bare = w.rstrip(".")
        t = _CONTENT_TOPIC.get(bare)
        if t is None:
            out.append(w)
        else:
            idx = TOPIC_WORDS[t].index(bare) % WORDS_PER_TOPIC
            repl = TOPIC_WORDS[perm[t]][idx]
            out.append(repl + "." if w.endswith(".") else repl)
    return " ".join(out)


def topic_permutation_shift(history: list[str], text: str, seed: int = 0) -> float:
    """|C_stylometric(original) - C_stylometric(topic-permuted)| — should be ~0
    if C measures voice, large if it was measuring content."""
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(TOPIC_DIM))
    c0 = consistency_stylometric(history, text)
    c1 = consistency_stylometric([permute_topics(h, perm) for h in history], permute_topics(text, perm))
    return abs(c0 - c1)


def distinctiveness(own_history: list[str], other_history: list[str], text: str) -> float:
    """Self-match minus cross-match: positive means the agent's turn matches its
    OWN history better than another agent's history (a distinctive voice).
    Boilerplate twins sharing a template score ~0 — the bland control."""
    return consistency_stylometric(own_history, text) - consistency_stylometric(other_history, text)
