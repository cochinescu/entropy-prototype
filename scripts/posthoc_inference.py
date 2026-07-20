"""Deterministic post-hoc inference addendum for the powered grid.

Derives, from the archived results_powered/ CSVs alone, the three
statistics the manuscript reports beyond the run-time generator output:

  1. Script-paired sign-flip permutation tests for the four pre-registered
     contrasts (the design's blocking: conversations pair by script index
     across arms), Holm-corrected. The run-time joint_check_real.json holds
     the original unrestricted arm-label permutation p-values; this paired
     scheme is the post-data corrective reanalysis the manuscript reports
     alongside them.
  2. The twin floor comparison on the difference scale: median paired
     final-checkpoint difference (different-history minus same-history,
     paired by twin id over the six confirmatory pairs), pairs-bootstrap
     95% CI, and an exhaustive one-sided sign-flip permutation p.
  3. The pairs-bootstrap 95% CI on the measured half-to-full ratio of the
     different-history median curve.

Every number is a pure function of the archived CSVs and the fixed seeds
below. Output: results_powered/posthoc_inference.json.

Usage: python scripts/posthoc_inference.py
"""

import csv
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results_powered")

REAL_MASTER = 20260714          # the powered grid's master seed
SEED_SIGNFLIP = REAL_MASTER + 31
SEED_FLOOR_BOOT = REAL_MASTER + 37
SEED_RATIO_BOOT = REAL_MASTER + 41
N_PERM = 10_000
N_BOOT = 10_000

PILOT_PAIRS = {str(REAL_MASTER * 100), str(REAL_MASTER * 100 + 1)}
CHECKPOINTS = [0, 8, 16, 24]

# pre-registered contrasts: (name, arm_hi, arm_lo, axis); one-sided hi > lo
CONTRASTS = [
    ("N_vs_low_variance", "mechanism", "low_variance", "N_lex"),
    ("C_vs_randomness_matched", "mechanism", "randomness_matched", "C_sty"),
    ("C_vs_novelty_only", "mechanism", "novelty_only", "C_sty"),
    ("N_vs_consistency_only", "mechanism", "consistency_only", "N_lex"),
]


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def paired_signflip():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "quadrant_real.csv"))))
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[int(r["conversation"])] = r
    rng_flip = np.random.default_rng(SEED_SIGNFLIP)      # sign-flip stream
    rng_boot = np.random.default_rng(SEED_SIGNFLIP + 100)  # separate bootstrap stream
    out, raw_ps = {}, []
    for name, hi, lo, axis in CONTRASTS:
        convs = sorted(by_arm[hi])
        diffs = np.array(
            [float(by_arm[hi][c][axis]) - float(by_arm[lo][c][axis]) for c in convs]
        )
        obs = float(np.median(diffs))
        flips = rng_flip.choice([-1.0, 1.0], size=(N_PERM, len(diffs)))
        null = np.median(flips * diffs, axis=1)
        p = float((np.sum(null >= obs) + 1) / (N_PERM + 1))
        idx = rng_boot.integers(0, len(diffs), size=(N_BOOT, len(diffs)))
        boots = np.median(diffs[idx], axis=1)
        ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
        out[name] = {
            "median_paired_diff": obs,
            "paired_bootstrap_ci95": ci,
            "p_raw": p,
            "n_pairs": len(diffs),
        }
        raw_ps.append(p)
    for (name, *_), padj in zip(CONTRASTS, holm(raw_ps)):
        out[name]["p_holm"] = padj
    return out


def load_twin_curves():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "divergence_real.csv"))))
    curves = {}
    for mode in ("different_history", "same_history"):
        ids = sorted(
            {r["pair"] for r in rows if r["mode"] == mode} - PILOT_PAIRS
        )
        curves[mode] = {
            pid: [
                float(
                    next(
                        r["d_sty"]
                        for r in rows
                        if r["mode"] == mode and r["pair"] == pid and int(r["t"]) == t
                    )
                )
                for t in CHECKPOINTS
            ]
            for pid in ids
        }
    return curves


def floor_difference(curves):
    ids = sorted(curves["different_history"])
    paired = np.array(
        [
            curves["different_history"][pid][-1] - curves["same_history"][pid][-1]
            for pid in ids
        ]
    )
    obs = float(np.median(paired))
    rng = np.random.default_rng(SEED_FLOOR_BOOT)
    idx = rng.integers(0, len(paired), size=(N_BOOT, len(paired)))
    boots = np.median(paired[idx], axis=1)
    lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    # exhaustive sign-flip null (2^6 arrangements): one-sided
    ge = sum(
        np.median(np.array(signs) * paired) >= obs
        for signs in itertools.product([-1.0, 1.0], repeat=len(paired))
    )
    p = float(ge / 2 ** len(paired))
    return {
        "median_paired_final_diff": obs,
        "bootstrap_ci95": [lo, hi],
        "p_signflip_onesided": p,
        "n_confirmatory_pairs": len(paired),
        "criterion": "CI excludes 0",
        "met": lo > 0.0,
    }


def ratio_bootstrap(curves):
    mat = np.array([curves["different_history"][pid] for pid in
                    sorted(curves["different_history"])])

    def ratio(c):
        m = np.median(c, axis=0)
        full = m[-1] - m[0]
        return (m[2] - m[0]) / full if full > 0 else np.nan

    obs = float(ratio(mat))
    rng = np.random.default_rng(SEED_RATIO_BOOT)
    boots = []
    for _ in range(N_BOOT):
        r = ratio(mat[rng.integers(0, len(mat), len(mat))])
        if not np.isnan(r):
            boots.append(r)
    return {
        "observed_half_full_ratio": obs,
        "bootstrap_ci95": [float(np.quantile(boots, 0.025)),
                           float(np.quantile(boots, 0.975))],
        "n_valid_resamples": len(boots),
        "frozen_band": [0.772 - 0.20, 0.772 + 0.20],
        "band_excluded": float(np.quantile(boots, 0.975)) < 0.772 - 0.20
        or float(np.quantile(boots, 0.025)) > 0.772 + 0.20,
    }


def wilson_bound_equivalence(margin=0.10):
    """Aggregate-only equivalence check: bound each pairwise accuracy
    difference by the interval arithmetic of the archived Wilson 95%
    bounds; equivalence holds at the margin if that conservative
    interval lies inside (-margin, +margin). Uses no normal
    approximation on the difference and no item-level data."""
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "capability_real.csv"))))
    rows += list(
        csv.DictReader(
            open(os.path.join(RESULTS, "capability_memory_reset_addendum.csv"))
        )
    )
    by_arm = {r["arm"]: r for r in rows}
    mech = by_arm["mechanism"]
    out = {}
    for other in ("low_variance", "randomness_matched", "memory_reset"):
        o = by_arm[other]
        lo = float(mech["wilson_lo"]) - float(o["wilson_hi"])
        hi = float(mech["wilson_hi"]) - float(o["wilson_lo"])
        out[f"mechanism_vs_{other}"] = {
            "diff_bound": [lo, hi],
            "margin": margin,
            "within_margin": -margin < lo and hi < margin,
        }
    return out


def main():
    curves = load_twin_curves()
    result = {
        "source": "derived deterministically from results_powered/ CSVs; "
        "seeds fixed in scripts/posthoc_inference.py",
        "note": "post-data corrective/addendum analyses reported in the "
        "manuscript alongside the run-time joint_check_real.json values",
        "paired_signflip_contrasts": paired_signflip(),
        "twin_floor_difference": floor_difference(curves),
        "half_full_ratio_bootstrap": ratio_bootstrap(curves),
        "capability_wilson_bound_equivalence": wilson_bound_equivalence(),
    }
    out = os.path.join(RESULTS, "posthoc_inference.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
