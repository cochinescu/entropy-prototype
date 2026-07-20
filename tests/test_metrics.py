"""Metric reference values and the plan's axis-validity controls."""

import numpy as np

from entropyllm.features import TOPIC_WORDS
from entropyllm.metrics import (
    consistency_semantic,
    consistency_stylometric,
    distinctiveness,
    novelty_lexical,
    novelty_semantic,
    permute_topics,
    topic_permutation_shift,
)

W = TOPIC_WORDS  # W[t][i] = content word i of topic t


def _sentence(topic: int, idxs: list[int], suffix: str = "") -> str:
    return "the " + " and the ".join(W[topic][i] for i in idxs) + f" is quite {suffix}".rstrip() + "."


def test_novelty_exact_repetition_is_zero():
    text = _sentence(0, [0, 1, 2, 3])
    assert novelty_lexical([text], text) == 0.0


def test_novelty_disjoint_is_one():
    a = _sentence(0, [0, 1, 2, 3])
    b = "we vibu1 rather too on kare1 lo da vi."  # no shared 3-gram
    assert novelty_lexical([a], b) == 1.0


def test_novelty_empty_history_is_one():
    assert novelty_lexical([], _sentence(1, [0, 1, 2])) == 1.0


def test_novelty_semantic_same_topic_low_new_topic_high():
    a = _sentence(2, [0, 1, 2, 3])
    same = _sentence(2, [4, 5, 6, 7])
    other = _sentence(5, [0, 1, 2, 3])
    assert novelty_semantic([a], same) < 0.2
    assert novelty_semantic([a], other) > 0.8


def test_consistency_constant_style_high():
    history = [_sentence(t % 6, [t, t + 1, t + 2, t + 3]) for t in range(8)]
    text = _sentence(3, [10, 11, 12, 13])
    assert consistency_stylometric(history, text) > 0.85


def test_consistency_style_flip_drops():
    history = [_sentence(t % 6, [t, t + 1, t + 2, t + 3]) for t in range(8)]
    steady = consistency_stylometric(history, _sentence(3, [10, 11, 12, 13]))
    # Style flip: no function words at all, long telegraphic content string.
    flipped = " ".join(W[3][i] for i in range(20)) + "."
    assert consistency_stylometric(history, flipped) < steady - 0.1


def test_topic_permutation_invariance_of_stylometric_C():
    # The plan's metric-validation control: stylometric C must survive topic
    # permutation (it measures voice, not content).
    history = [_sentence(t % 6, [t, t + 1, t + 2, t + 3]) for t in range(8)]
    text = _sentence(2, [8, 9, 10, 11])
    assert topic_permutation_shift(history, text, seed=1) < 1e-9


def test_topic_permutation_moves_semantic_C():
    # Sanity: the SEMANTIC variant is content-coupled (that is why it is
    # secondary), so permutation does change its inputs.
    history = [_sentence(2, [t, t + 1, t + 2]) for t in range(6)]
    text = _sentence(2, [8, 9, 10])
    perm = [1, 2, 3, 4, 5, 0]
    c0 = consistency_semantic(history, text)
    c1 = consistency_semantic(history, permute_topics(text, perm))
    assert abs(c0 - c1) > 0.3


def test_distinctiveness_separates_voices_and_bland_fails():
    # Two distinct voices: heavy function-word style vs telegraphic style.
    voice_a = ["the " + " and the ".join(W[t % 6][i] for i in (t, t + 1)) + " is quite still." for t in range(8)]
    voice_b = [" ".join(W[t % 6][i] for i in range(t, t + 12)) + "." for t in range(8)]
    probe_a = "the " + " and the ".join(W[4][i] for i in (9, 10)) + " is quite still."
    assert distinctiveness(voice_a, voice_b, probe_a) > 0.05
    # Bland control: two agents sharing a boilerplate template are
    # indistinguishable — self-match no better than cross-match.
    bland = ["the kare0 is quite still." for _ in range(8)]
    assert abs(distinctiveness(bland, list(bland), "the kare0 is quite still.")) < 1e-9
