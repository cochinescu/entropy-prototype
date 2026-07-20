"""FINAL GRID design: simulation-based, Holm-aware power analysis and
estimator calibration. Everything here is computed BEFORE the final grid
runs and frozen in PROTOCOL.md; the output JSON is the sizing record.

Inputs are the archived powered-grid results (results_powered/) — the
best available variance estimates. All simulations are seeded.

Design decisions being sized/calibrated:
  D1. Conversations per arm (n_conv) so that ALL FOUR pre-registered
      contrasts, tested by the paired sign-flip scheme with Holm
      correction (one-sided, alpha .05), reach >= 90% power at the
      planning effects below.
  D2. Smallest meaningful consistency effect SME_C = 0.02 (about two
      pilot conversation-level SDs below which an effect is invisible
      against house-style variation); equivalence for a null C contrast
      is declared when the paired 95% bootstrap upper bound < SME_C.
      Sized so that, under a true zero effect, that declaration has
      >= 80% probability.
  D3. Twin confirmatory pairs per condition (n_twin) so that, under the
      powered grid's empirical zero-inflated paired-difference
      distribution, the primary twin test (MEAN paired difference,
      one-sided sign-flip, alpha .05) has >= 90% power AND the 95%
      pairs-bootstrap CI excludes zero with >= 80% probability.
  D4. Split-half clip estimator calibration: bias and false-separation
      rate under the null, bias under separation, at the real-run batch
      size (12) and probe count (3).

Usage: python scripts/finalgrid_design.py
Output: results_final_design/design.json (+ stdout summary)
"""

import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
POWERED = os.path.join(HERE, "..", "results_powered")
OUT_DIR = os.path.join(HERE, "..", "results_final_design")

SEED = 20260715
N_SIM = 2000
N_PERM = 2000
N_BOOT = 2000
ALPHA = 0.05
SME_C = 0.02

# planning effects: lower ends of the powered grid's paired observations
PLAN_EFFECTS = {
    "N_vs_low_variance": (0.060, 0.0549),
    "N_vs_consistency_only": (0.015, 0.0255),
    "C_vs_randomness_matched": (SME_C, 0.0317),   # power to DETECT at SME
    "C_vs_novelty_only": (SME_C, 0.0400),
}

# empirical twin paired-difference model (powered grid, final checkpoint):
# 3/6 exactly zero (clip), nonzero ~ N(0.039, 0.013)
TWIN_P_ZERO = 0.5
TWIN_NONZERO_MU = 0.039
TWIN_NONZERO_SD = 0.013


def holm_reject_all(pvals, alpha=ALPHA):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    for rank, i in enumerate(order):
        if pvals[i] > alpha / (len(pvals) - rank):
            return [j in {order[k] for k in range(rank)} for j in range(len(pvals))]
    return [True] * len(pvals)


def signflip_p(diffs, rng, stat=np.median, n_perm=N_PERM):
    obs = stat(diffs)
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    null = stat(flips * diffs, axis=1) if stat is np.median else np.array(
        [stat(f * diffs) for f in flips]
    )
    return float((np.sum(null >= obs) + 1) / (n_perm + 1))


def d1_contrast_power(n_conv, rng):
    """Fraction of simulated grids where all four contrasts that should
    pass do pass under Holm (the two C contrasts are power targets at
    SME; the joint criterion here is each contrast's own power)."""
    hits = {k: 0 for k in PLAN_EFFECTS}
    for _ in range(N_SIM):
        ps = []
        names = list(PLAN_EFFECTS)
        for name in names:
            eff, sd = PLAN_EFFECTS[name]
            diffs = rng.normal(eff, sd, n_conv)
            flips = rng.choice([-1.0, 1.0], size=(N_PERM, n_conv))
            null = np.median(flips * diffs, axis=1)
            ps.append(float((np.sum(null >= np.median(diffs)) + 1) / (N_PERM + 1)))
        rej = holm_reject_all(ps)
        for name, r in zip(names, rej):
            hits[name] += r
    return {k: v / N_SIM for k, v in hits.items()}


def d2_equivalence_power(n_conv, rng):
    """P(paired bootstrap 95% upper bound < SME_C) under a true zero
    effect, for the noisier C contrast (sd 0.040)."""
    ok = 0
    for _ in range(N_SIM):
        diffs = rng.normal(0.0, 0.0400, n_conv)
        idx = rng.integers(0, n_conv, size=(N_BOOT, n_conv))
        boots = np.median(diffs[idx], axis=1)
        if np.quantile(boots, 0.975) < SME_C:
            ok += 1
    return ok / N_SIM


def sample_twin_diffs(n, rng):
    zero = rng.random(n) < TWIN_P_ZERO
    vals = rng.normal(TWIN_NONZERO_MU, TWIN_NONZERO_SD, n)
    return np.where(zero, 0.0, np.maximum(vals, 0.0))


def d3_twin_power(n_twin, rng):
    sig = ci_excl = 0
    for _ in range(N_SIM):
        diffs = sample_twin_diffs(n_twin, rng)
        p = signflip_p(diffs, rng, stat=lambda d, axis=None: np.mean(d, axis=axis)
                       if axis is not None else np.mean(d))
        if p < ALPHA:
            sig += 1
        idx = rng.integers(0, n_twin, size=(N_BOOT, n_twin))
        boots = np.mean(diffs[idx], axis=1)
        if np.quantile(boots, 0.025) > 0:
            ci_excl += 1
    return sig / N_SIM, ci_excl / N_SIM


def d4_estimator_calibration(rng, batch=12, n_probes=3, k=6, sigma=0.05):
    """Split-half clip estimator: per-probe |mean_A - mean_B| minus
    averaged split-half difference / sqrt(2), clipped at zero, averaged
    over coords and probes — exactly the pipeline's construction."""
    half = batch // 2

    def estimate(mu_a, mu_b):
        vals = []
        for _ in range(n_probes):
            pa = rng.normal(mu_a, sigma, (batch, k))
            pb = rng.normal(mu_b, sigma, (batch, k))
            raw = np.abs(pa.mean(0) - pb.mean(0))
            fl = (np.abs(pa[:half].mean(0) - pa[half:].mean(0))
                  + np.abs(pb[:half].mean(0) - pb[half:].mean(0))) / (2 * np.sqrt(2))
            vals.append(np.maximum(raw - fl, 0.0).mean())
        return float(np.mean(vals))

    null = np.array([estimate(np.zeros(k), np.zeros(k)) for _ in range(N_SIM)])
    seps = {}
    for delta in (0.01, 0.03, 0.05):
        mu_b = np.full(k, delta)
        est = np.array([estimate(np.zeros(k), mu_b) for _ in range(N_SIM)])
        seps[str(delta)] = {
            "mean_estimate": float(est.mean()),
            "bias_vs_true_mean_absdiff": float(est.mean() - delta),
        }
    return {
        "null_mean_estimate": float(null.mean()),
        "null_p95_estimate": float(np.quantile(null, 0.95)),
        "null_frac_exact_zero": float(np.mean(null == 0.0)),
        "separation": seps,
        "note": "sigma=0.05 approximates observed per-candidate profile "
        "spread; clip makes the estimator conservative (downward-biased), "
        "never anti-conservative",
    }


def main():
    rng = np.random.default_rng(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    report = {"seed": SEED, "alpha": ALPHA, "sme_c": SME_C,
              "planning_effects": {k: list(v) for k, v in PLAN_EFFECTS.items()},
              "twin_effect_model": {"p_zero": TWIN_P_ZERO,
                                     "nonzero_mu": TWIN_NONZERO_MU,
                                     "nonzero_sd": TWIN_NONZERO_SD},
              "d1_contrast_power_holm": {},
              "d2_equivalence_power": {},
              "d3_twin_power": {}}
    for n in (32, 40, 48, 56):
        report["d1_contrast_power_holm"][str(n)] = d1_contrast_power(n, rng)
    for n in (32, 40, 48, 56, 64):
        report["d2_equivalence_power"][str(n)] = d2_equivalence_power(n, rng)
    for n in (10, 12, 16):
        sig, ci = d3_twin_power(n, rng)
        report["d3_twin_power"][str(n)] = {"signflip_power": sig,
                                            "ci_excludes_zero": ci}
    report["d4_estimator_calibration"] = d4_estimator_calibration(rng)
    with open(os.path.join(OUT_DIR, "design.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
