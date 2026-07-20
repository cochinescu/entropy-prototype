"""State-space model: determinism (freezability) and its core qualitative
predictions — the LLM-free side of C6."""

import numpy as np

from entropyllm.shape import compute_features
from entropyllm.statespace import ModelConfig, divergence_band, simulate_pair

CFG = ModelConfig(n_steps=30, n_pairs=12)


def test_band_deterministic_regenerable():
    # Freeze discipline depends on byte-identical regeneration from the seed.
    a = divergence_band(CFG, master_seed=7)
    b = divergence_band(CFG, master_seed=7)
    for mode in ("different_history", "same_history"):
        assert np.array_equal(a["modes"][mode]["curves"], b["modes"][mode]["curves"])


def test_divergence_starts_at_zero():
    curve = simulate_pair(CFG, "different_history", pair_seed=3)
    assert curve[0] == 0.0  # identical H_0


def test_model_predicts_history_effect():
    # The model's discriminating prediction: different histories diverge more
    # than the same-history noise floor (C6 falsifier (a)/(c) on the model side).
    band = divergence_band(CFG, master_seed=11)
    diff_final = band["modes"]["different_history"]["curves"][:, -1]
    same_final = band["modes"]["same_history"]["curves"][:, -1]
    feats = compute_features(band["modes"]["different_history"]["q50"], diff_final, same_final)
    assert feats.floor_separation > 1.5
    assert feats.monotone_fraction > 0.8


def test_same_history_floor_is_nonzero():
    # eps alone does produce some divergence (the floor is a distribution, not 0).
    curve = simulate_pair(CFG, "same_history", pair_seed=5)
    assert curve[-1] > 0.0
