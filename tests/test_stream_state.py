"""Stream and identity-state invariants."""

import numpy as np
import pytest

from entropyllm.features import K
from entropyllm.state import DriftConfig, IdentityState, drift_step, neutral_h0
from entropyllm.stream import AmbientStream, StreamConfig


def test_budget_invariant_enforced():
    with pytest.raises(ValueError):
        StreamConfig(m=3, b=3)
    with pytest.raises(ValueError):
        StreamConfig(m=3, b=5)
    StreamConfig(m=12, b=3)  # fine


def test_stream_deterministic_and_shaped():
    a = AmbientStream(seed=42)
    b = AmbientStream(seed=42)
    ia, ib = a.step(), b.step()
    assert ia.shape == (12, K)
    assert np.array_equal(ia, ib)
    assert not np.array_equal(a.step(), ia)  # sequence advances


def test_stream_items_in_range():
    s = AmbientStream(seed=1)
    items = s.step()
    assert items.min() >= 0.0 and items.max() <= 1.0
    # Topic block is a simplex draw.
    np.testing.assert_allclose(items[:, 6:].sum(axis=1), 1.0, atol=1e-9)


def test_drift_deterministic_and_bounded():
    cfg = DriftConfig()
    h = neutral_h0()
    sel = np.full(K, 0.9)
    eps = np.zeros(K)
    h1 = drift_step(h, sel, 0.3, eps, cfg)
    h2 = drift_step(h, sel, 0.3, eps, cfg)
    assert np.array_equal(h1, h2)
    assert h1.min() >= 0.0 and h1.max() <= 1.0


def test_accumulation_toward_selected_experience():
    # Repeatedly selecting the same cluster pulls H toward it: the
    # identity-state update IS an accumulated selection.
    cfg = DriftConfig(noise_scale=0.0, osc_gain=0.0)
    target = np.linspace(0.1, 0.9, K)
    h = neutral_h0()
    for _ in range(150):
        h = drift_step(h, target, 0.0, np.zeros(K), cfg)
    assert np.abs(h - target).max() < 1e-3


def test_reset_restores_h0():
    st = IdentityState(noise_seed=3, osc_seed=3)
    h0 = st.h.copy()
    for _ in range(10):
        st.update(np.random.default_rng(0).uniform(0, 1, K))
    assert not np.array_equal(st.h, h0)
    st.reset()
    assert np.array_equal(st.h, h0)


def test_same_noise_seed_same_trajectory():
    a = IdentityState(noise_seed=5, osc_seed=9)
    b = IdentityState(noise_seed=5, osc_seed=9)
    sel = np.full(K, 0.7)
    for _ in range(20):
        a.update(sel)
        b.update(sel)
    assert np.array_equal(a.h, b.h)
