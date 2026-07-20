"""Selection-layer behavior and the novelty-matching procedure."""

import numpy as np

from entropyllm.features import K, STYLE_DIM
from entropyllm.selection import (
    SelectionWeights,
    match_temperature,
    select_experiences,
    select_response,
)


def _item(style: float, topic: int) -> np.ndarray:
    v = np.zeros(K)
    v[:STYLE_DIM] = style
    v[STYLE_DIM + topic] = 1.0
    return v


def test_identity_only_selects_affine_items():
    h = _item(0.8, 2)
    items = np.stack([_item(0.8, 2), _item(0.1, 5), _item(0.2, 4)])
    sel = select_experiences(h, items, b=1, weights=SelectionWeights(novelty=0.0, identity=1.0))
    assert np.array_equal(sel[0], items[0])


def test_novelty_only_avoids_recent():
    h = _item(0.5, 0)
    recent = _item(0.8, 2)
    items = np.stack([_item(0.8, 2), _item(0.1, 5)])
    sel = select_experiences(h, items, b=1, weights=SelectionWeights(novelty=1.0, identity=0.0), recent_mean=recent)
    assert np.array_equal(sel[0], items[1])  # the un-recent one


def test_select_response_prefers_novel_given_equal_identity():
    h = np.full(K, 0.5)
    history = ["the kare0 mito0 rene0 is quite still."]
    repeated = "the kare0 mito0 rene0 is quite still."
    novel = "we loda3 vibu3 suto3 are rather too."
    text, _ = select_response(h, [repeated, novel], history, SelectionWeights(novelty=1.0, identity=0.0))
    assert text == novel


def test_match_temperature_bisection_converges():
    # A monotone synthetic response surface stands in for measured N(T).
    f = lambda t: 1 - np.exp(-t)  # increasing, in [0, ~0.95] on the bracket
    target = 0.6
    t, achieved = match_temperature(target, f, lo=0.1, hi=3.0, tol=0.01)
    assert abs(achieved - target) <= 0.01
    assert abs(f(t) - target) <= 0.01


def test_match_temperature_out_of_bracket_returns_endpoint():
    f = lambda t: 0.1 + 0.05 * t  # never reaches 0.9
    t, achieved = match_temperature(0.9, f, lo=0.1, hi=3.0)
    assert t == 3.0
    assert abs(achieved - f(3.0)) < 1e-12
