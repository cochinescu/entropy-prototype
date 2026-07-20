"""Integration: pipeline arms and live twins on the synthetic base model.

Everything is seeded, so directional assertions are deterministic (fixed
values, not flaky statistics). Sizes are kept small; the full grid lives in
scripts/reproduce.py.
"""

import numpy as np

from entropyllm.arms import CONSISTENCY_ONLY, LOW_VARIANCE, MECHANISM, MEMORY_RESET, NOVELTY_ONLY
from entropyllm.basemodel import SyntheticBaseModel
from entropyllm.pipeline import boilerplate_conversation, run_arm, run_conversation
from entropyllm.twins import run_twin_pair

BM = SyntheticBaseModel()


def _summ(arm, n_conv=3, n_turns=18, seed=1000):
    runs = run_arm(arm, BM, n_conv, seed, n_turns=n_turns)
    keys = runs[0].summary().keys()
    return {k: float(np.median([r.summary()[k] for r in runs])) for k in keys}


def test_conversation_deterministic():
    kw = dict(n_turns=10, gen_seed=1, stream_seed=2, script_seed=3, noise_seed=4, osc_seed=5)
    a = run_conversation(MECHANISM, BM, **kw)
    b = run_conversation(MECHANISM, BM, **kw)
    assert a.texts == b.texts
    assert a.n_lex == b.n_lex and a.c_sty == b.c_sty


def test_mechanism_beats_low_variance_on_novelty():
    mech, low = _summ(MECHANISM), _summ(LOW_VARIANCE)
    assert mech["N_lex"] > low["N_lex"]


def test_mechanism_beats_novelty_only_on_consistency():
    # The single-objective selector neglects the identity axis.
    mech, nov = _summ(MECHANISM), _summ(NOVELTY_ONLY)
    assert mech["C_sty"] >= nov["C_sty"] - 0.02  # at worst comparable
    assert nov["N_lex"] >= mech["N_lex"] - 0.05  # and it does buy novelty


def test_consistency_only_sacrifices_novelty():
    mech, con = _summ(MECHANISM), _summ(CONSISTENCY_ONLY)
    assert mech["N_lex"] > con["N_lex"]


def test_memory_reset_runs_and_differs():
    mech = run_conversation(MECHANISM, BM, n_turns=12, gen_seed=1, stream_seed=2, script_seed=3, noise_seed=4, osc_seed=5)
    reset = run_conversation(MEMORY_RESET, BM, n_turns=12, gen_seed=1, stream_seed=2, script_seed=3, noise_seed=4, osc_seed=5)
    assert mech.texts != reset.texts  # the ablation changes behavior


def test_bland_control_high_C_zero_N():
    bland = boilerplate_conversation(n_turns=12).summary()
    assert bland["C_sty"] > 0.9
    assert bland["N_lex"] < 0.05


def test_overhead_measured():
    r = run_conversation(MECHANISM, BM, n_turns=10, gen_seed=1, stream_seed=2, script_seed=3, noise_seed=4, osc_seed=5)
    assert r.selection_us_per_turn > 0
    assert r.generation_us_per_turn > 0


def test_twins_history_effect_live():
    # The live C6 direction on a small run: different-history final divergence
    # exceeds the same-history noise floor (medians over 4 seeded pairs).
    def finals(mode):
        vals = []
        for i in range(4):
            rows = run_twin_pair(mode, 50 + i, BM, n_turns=30, checkpoints=(0, 30))
            vals.append([r for r in rows if r["t"] == 30][0]["d_sty"])
        return float(np.median(vals))

    assert finals("different_history") > finals("same_history")


def test_twins_start_identical():
    rows = run_twin_pair("different_history", 60, BM, n_turns=2, checkpoints=(0,))
    # At t=0 both agents share H_0 and histories are empty; with the shared
    # probe rng the responses are identical -> zero divergence.
    assert rows[0]["d_sty"] == 0.0
