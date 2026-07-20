"""Shared feature space for the hidden state, stream items, and texts.

The state space is R^K with K = STYLE_DIM + TOPIC_DIM. Coordinates are
OPERATIONAL selection parameters (plan §2): dims 0..5 are style-group usage
rates (function-word groups — the stylometric surface), dims 6..11 are topic
attention weights. "Mood / values / attention bias" are interpretive glosses
only; nothing in the code depends on them.

Style features are authorship-verification-class by construction: function-word
group rates, mean sentence length, and type-token ratio — none of which depend
on WHICH content words appear, so the stylometric consistency metric is
topic-permutation invariant by design (the plan's metric-validation control).
"""

from __future__ import annotations

import numpy as np

STYLE_DIM = 6
TOPIC_DIM = 6
K = STYLE_DIM + TOPIC_DIM

# Six function-word groups (five words each). Group RATES are the style surface.
FUNCTION_WORD_GROUPS: list[list[str]] = [
    ["the", "a", "an", "this", "that"],          # determiners
    ["and", "but", "or", "so", "yet"],           # conjunctions
    ["of", "in", "on", "at", "by"],              # prepositions
    ["is", "was", "be", "are", "been"],          # copulas
    ["quite", "rather", "very", "still", "too"],  # intensifiers/adverbs
    ["it", "they", "we", "you", "she"],          # pronouns
]
FUNCTION_WORDS: dict[str, int] = {
    w: g for g, group in enumerate(FUNCTION_WORD_GROUPS) for w in group
}

_SYLLABLES = ["ka", "re", "mi", "to", "su", "ne", "lo", "da", "vi", "bu"]
WORDS_PER_TOPIC = 40


def _content_word(topic: int, index: int) -> str:
    # Deterministic pseudo-word: 3 syllables derived from (topic, index).
    h = (topic * 7919 + index * 104729) % (10**6)
    s = [_SYLLABLES[(h // (10**i)) % 10] for i in range(3)]
    return "".join(s) + str(topic)


TOPIC_WORDS: list[list[str]] = [
    [_content_word(t, i) for i in range(WORDS_PER_TOPIC)] for t in range(TOPIC_DIM)
]
_CONTENT_TOPIC: dict[str, int] = {
    w: t for t, words in enumerate(TOPIC_WORDS) for w in words
}


def configure_topics(lexicons: list[list[str]]) -> None:
    """Swap the topic vocabulary at runtime (real-model mode).

    The synthetic world uses pseudo-word topic vocabularies; against a real
    base model the topic coordinates are extracted by REAL keyword lexicons
    instead. Mutates the module registry in place so every consumer
    (topic_vector, selection, metrics) sees the new vocabulary. Lexicons must
    be TOPIC_DIM lists of equal length, lowercase, pairwise disjoint.
    """
    if len(lexicons) != TOPIC_DIM:
        raise ValueError(f"need {TOPIC_DIM} lexicons, got {len(lexicons)}")
    sizes = {len(lx) for lx in lexicons}
    if len(sizes) != 1:
        raise ValueError("lexicons must have equal length")
    flat = [w for lx in lexicons for w in lx]
    if len(set(flat)) != len(flat):
        raise ValueError("lexicons must be pairwise disjoint")
    TOPIC_WORDS[:] = [list(lx) for lx in lexicons]
    _CONTENT_TOPIC.clear()
    _CONTENT_TOPIC.update({w: t for t, words in enumerate(TOPIC_WORDS) for w in words})


def tokens(text: str) -> list[str]:
    return [w for w in text.lower().replace(".", " ").split() if w]


def sentences(text: str) -> list[list[str]]:
    return [s.split() for s in text.lower().split(".") if s.strip()]


def style_vector(text: str) -> np.ndarray:
    """Function-word group rates in [0,1]^STYLE_DIM (per-token rates, scaled)."""
    toks = tokens(text)
    if not toks:
        return np.zeros(STYLE_DIM)
    counts = np.zeros(STYLE_DIM)
    for w in toks:
        g = FUNCTION_WORDS.get(w)
        if g is not None:
            counts[g] += 1
    # Scale rates so typical values use the [0,1] range (max plausible rate ~0.25/group).
    return np.clip(counts / len(toks) / 0.25, 0.0, 1.0)


def _lookup_topic(w: str) -> int | None:
    """Inflection-tolerant lexicon lookup: exact, then s/es/ies-stripped.

    Real-text lexicon matching must catch 'stars' for 'star' and 'recipes'
    for 'recipe'; the synthetic pseudo-words end in a digit, so stripping a
    trailing 's' never collides with them."""
    t = _CONTENT_TOPIC.get(w)
    if t is not None:
        return t
    if w.endswith("ies"):
        t = _CONTENT_TOPIC.get(w[:-3] + "y")
        if t is not None:
            return t
    if w.endswith("es"):
        t = _CONTENT_TOPIC.get(w[:-2])
        if t is not None:
            return t
    if w.endswith("s"):
        return _CONTENT_TOPIC.get(w[:-1])
    return None


def topic_vector(text: str) -> np.ndarray:
    """Topic proportions over content words, in the simplex (or zeros)."""
    toks = tokens(text)
    counts = np.zeros(TOPIC_DIM)
    for w in toks:
        t = _lookup_topic(w)
        if t is not None:
            counts[t] += 1
    total = counts.sum()
    return counts / total if total > 0 else counts


def stylometric_profile(text: str) -> np.ndarray:
    """Authorship-class profile: group rates + mean sentence length + TTR.

    Content-word identity never enters (only whether a token is a function
    word), so the profile is invariant to topic permutation by construction.
    """
    toks = tokens(text)
    sents = sentences(text)
    style = style_vector(text)
    mean_len = np.mean([len(s) for s in sents]) if sents else 0.0
    ttr = len(set(toks)) / len(toks) if toks else 0.0
    return np.concatenate([style, [np.clip(mean_len / 20.0, 0, 1), ttr]])


def text_features(text: str) -> np.ndarray:
    """Full R^K feature vector (style rates ++ topic proportions)."""
    return np.concatenate([style_vector(text), topic_vector(text)])


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# Neutral point of the feature space: 0.5 per style dim, uniform per topic dim.
NEUTRAL = np.concatenate([np.full(STYLE_DIM, 0.5), np.full(TOPIC_DIM, 1.0 / TOPIC_DIM)])


def centered_cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine of DEVIATIONS from the neutral point. Raw cosine on [0,1]^K
    vectors barely discriminates (everything is similar to neutral); identity
    is accumulated deviation from the generic, so affinity is measured on the
    deviations — the rich-get-richer term that makes selection path-dependent."""
    return cosine(a - NEUTRAL, b - NEUTRAL)
