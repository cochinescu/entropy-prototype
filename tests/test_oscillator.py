"""Oscillator invariants: determinism, open-loop twin phase identity, bounds."""

import numpy as np

from entropyllm.oscillator import Oscillator, OscillatorConfig


def test_deterministic_given_seed():
    a = Oscillator(seed=7)
    b = Oscillator(seed=7)
    assert all(a.value(t) == b.value(t) for t in range(200))


def test_twin_phase_identity_open_loop():
    # The C6 invariant: twins sharing (config, seed) have bit-identical phase.
    # Open-loop holds by API construction — there is no input channel through
    # which state or noise could perturb the trajectory after construction.
    cfg = OscillatorConfig(period_steps=40.0)
    twin_a = Oscillator(cfg, seed=123)
    twin_b = Oscillator(cfg, seed=123)
    va = np.array([twin_a.value(t) for t in range(500)])
    vb = np.array([twin_b.value(t) for t in range(500)])
    assert np.array_equal(va, vb)


def test_different_seed_different_phase():
    a = Oscillator(seed=1)
    b = Oscillator(seed=2)
    va = np.array([a.value(t) for t in range(100)])
    vb = np.array([b.value(t) for t in range(100)])
    assert not np.array_equal(va, vb)


def test_bounded_and_oscillating():
    osc = Oscillator(OscillatorConfig(period_steps=40.0), seed=5)
    vals = np.array([osc.value(t) for t in range(400)])
    assert np.max(np.abs(vals)) <= 1.0 + 1e-9
    # Actually oscillates: both signs visited, several zero crossings.
    assert vals.max() > 0.5 and vals.min() < -0.5
    crossings = np.sum(np.diff(np.sign(vals)) != 0)
    assert crossings >= 10  # ~2 per cycle over 10 cycles
