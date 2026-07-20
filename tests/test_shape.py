"""Shape features on analytic curves: class recovery and offset invariance."""

import numpy as np

from entropyllm.shape import (
    ShapeFeatures,
    agreement,
    curvature_class,
    floor_separation,
    half_full_ratio,
    monotone_fraction,
)

T = np.linspace(0, 1, 41)


def test_curvature_classes_recovered():
    assert curvature_class(np.sqrt(T)) == "saturating"
    assert curvature_class(T) == "linear"
    assert curvature_class(T**2) == "accelerating"


def test_half_full_ratio_offset_invariant():
    # The blind-review F12 fix: an additive measurement floor must not move
    # the ratio, because it is horizon-0-referenced.
    base = np.sqrt(T)
    shifted = base + 0.37
    assert abs(half_full_ratio(base) - half_full_ratio(shifted)) < 1e-12


def test_monotone_fraction():
    assert monotone_fraction(T) == 1.0
    noisy_flat = np.zeros(41)
    noisy_flat[::2] = 0.01  # alternating — heavily non-monotone
    assert monotone_fraction(noisy_flat) < 0.9


def test_floor_separation():
    diff = np.array([0.30, 0.32, 0.28])
    same = np.array([0.10, 0.11, 0.09])
    assert abs(floor_separation(diff, same) - 3.0) < 0.1


def test_agreement_verdict():
    predicted = ShapeFeatures(0.95, 0.70, "saturating", 3.0)
    good = ShapeFeatures(0.90, 0.65, "saturating", 2.5)
    bad = ShapeFeatures(0.90, 0.30, "accelerating", 1.0)
    assert agreement(predicted, good)["overall"] is True
    result = agreement(predicted, bad)
    assert result["overall"] is False
    assert result["curvature_class"] is False and result["floor_separation"] is False
