"""FINAL GRID frozen primary inference. Written and frozen BEFORE the final
grid runs (see PROTOCOL.md "FINAL GRID" section and
results_final_design/design.json for the simulation-based sizing).

Reads results_final/ CSVs only; every number is a pure function of the
archived files and the fixed seeds below.

Decision rules (all FROZEN):
  A1 Contrasts (primary): paired sign-flip scheme — conversations pair by
     script index across arms; statistic = median of within-pair
     differences; 10,000 seeded sign flips independent across script
     blocks; one-sided in the four pre-registered directions; Holm across
     the four contrasts; paired pairs-bootstrap 95% CIs. A contrast is
     ESTABLISHED iff p_holm < .05.
  A2 Consistency equivalence: for each C contrast, equivalence to zero at
     the smallest meaningful effect SME_C = 0.02 is DECLARED iff the
     paired bootstrap 95% upper bound < SME_C.
  A3 Semantic guard (non-vacuous replacement for the vacuous theta_Nsem):
     N_sem non-inferiority of mechanism vs randomness_matched — the guard
     HOLDS iff the paired bootstrap 95% lower bound > -0.05.
  A4 Accumulation (C3, now inferential): mechanism vs memory_reset on
     C_sty, paired by script — accumulation SUPPORTED iff p_holm-free
     one-sided sign-flip p < .05 AND CI excludes 0; equivalence-to-zero
     declared as in A2.
  A5 Twins (primary statistic = MEAN paired final-checkpoint difference,
     different_history minus same_history, paired by twin id over the 16
     confirmatory pairs): separation ESTABLISHED iff one-sided sign-flip
     p < .05 (10,000 MC flips, seeded) AND the pairs-bootstrap 95% CI
     excludes 0. Shape: features computed on the MEAN curve across
     confirmatory pairs; the half-to-full ratio's pairs-bootstrap 95% CI
     vs the frozen band [0.572, 0.972]: CORROBORATED if CI inside the
     band, FALSIFIED if CI disjoint from it, NOT ESTABLISHED otherwise;
     curvature class ESTABLISHED (either way) iff >= 80% of pairs-bootstrap
     resamples agree on one class.
  A6 Capability (item-level, from capability_items.csv): per pair vs
     mechanism, paired accuracy difference over the 150 shared items;
     items-bootstrap 95% CI; EQUIVALENT iff CI inside (-0.10, +0.10).
     The joint all-three-equivalent claim is an intersection-union test:
     valid at level .05 with no multiplicity correction.

Usage: python scripts/finalgrid_analysis.py
Output: results_final/final_inference.json
"""

import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results_final")

MASTER = 20260716
SEED_FLIP = MASTER + 31
SEED_BOOT = MASTER + 100
SEED_TWIN = MASTER + 41
N_PERM = 10_000
N_BOOT = 10_000
ALPHA = 0.05
SME_C = 0.02
SEM_NONINF = -0.05
CAP_MARGIN = 0.10
FROZEN_BAND = (0.772 - 0.20, 0.772 + 0.20)
N_PILOT_PAIRS = 2

CONTRASTS = [
    ("N_vs_low_variance", "mechanism", "low_variance", "N_lex"),
    ("C_vs_randomness_matched", "mechanism", "randomness_matched", "C_sty"),
    ("C_vs_novelty_only", "mechanism", "novelty_only", "C_sty"),
    ("N_vs_consistency_only", "mechanism", "consistency_only", "N_lex"),
]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def paired(hi, lo, axis, by_arm):
    convs = sorted(by_arm[hi])
    return np.array([float(by_arm[hi][c][axis]) - float(by_arm[lo][c][axis]) for c in convs])


def signflip_p(diffs, rng, stat):
    flips = rng.choice([-1.0, 1.0], size=(N_PERM, len(diffs)))
    null = stat(flips * diffs, axis=1)
    return float((np.sum(null >= stat(diffs)) + 1) / (N_PERM + 1))


def boot_ci(diffs, rng, stat):
    idx = rng.integers(0, len(diffs), size=(N_BOOT, len(diffs)))
    boots = stat(diffs[idx], axis=1)
    return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]


def main():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "quadrant_real.csv"))))
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[int(r["conversation"])] = r

    rng_flip = np.random.default_rng(SEED_FLIP)
    rng_boot = np.random.default_rng(SEED_BOOT)

    # A1 + A2
    a1, raw = {}, []
    for name, hi, lo, axis in CONTRASTS:
        d = paired(hi, lo, axis, by_arm)
        p = signflip_p(d, rng_flip, np.median)
        ci = boot_ci(d, rng_boot, np.median)
        a1[name] = {"median_paired_diff": float(np.median(d)),
                    "paired_bootstrap_ci95": ci, "p_raw": p, "n_pairs": len(d)}
        raw.append(p)
    for (name, *_), padj in zip(CONTRASTS, holm(raw)):
        a1[name]["p_holm"] = padj
        a1[name]["established"] = padj < ALPHA
    for name in ("C_vs_randomness_matched", "C_vs_novelty_only"):
        a1[name]["equivalent_to_zero_at_sme"] = a1[name]["paired_bootstrap_ci95"][1] < SME_C

    # A3 semantic guard
    d_sem = paired("mechanism", "randomness_matched", "N_sem", by_arm)
    ci_sem = boot_ci(d_sem, rng_boot, np.median)
    a3 = {"median_paired_diff": float(np.median(d_sem)), "ci95": ci_sem,
          "noninferiority_margin": SEM_NONINF, "guard_holds": ci_sem[0] > SEM_NONINF}

    # A4 accumulation
    d_acc = paired("mechanism", "memory_reset", "C_sty", by_arm)
    p_acc = signflip_p(d_acc, rng_flip, np.median)
    ci_acc = boot_ci(d_acc, rng_boot, np.median)
    a4 = {"median_paired_diff": float(np.median(d_acc)), "ci95": ci_acc,
          "p_onesided": p_acc,
          "accumulation_supported": p_acc < ALPHA and ci_acc[0] > 0,
          "equivalent_to_zero_at_sme": ci_acc[1] < SME_C}

    # A5 twins
    drows = list(csv.DictReader(open(os.path.join(RESULTS, "divergence_real.csv"))))
    pilots = {str(MASTER * 100 + i) for i in range(N_PILOT_PAIRS)}
    cps = sorted({int(r["t"]) for r in drows})
    ids = sorted({r["pair"] for r in drows if r["mode"] == "different_history"} - pilots)

    def val(mode, pid, t):
        return float(next(r["d_sty"] for r in drows
                          if r["mode"] == mode and r["pair"] == pid and int(r["t"]) == t))

    rng_twin = np.random.default_rng(SEED_TWIN)
    pd = np.array([val("different_history", p, cps[-1]) - val("same_history", p, cps[-1]) for p in ids])
    p_twin = signflip_p(pd, rng_twin, np.mean)
    ci_twin = boot_ci(pd, rng_twin, np.mean)
    dh = np.array([[val("different_history", p, t) for t in cps] for p in ids])

    def ratio_of(mat_idx):
        m = dh[mat_idx].mean(axis=0)
        full = m[-1] - m[0]
        return (m[len(cps) // 2] - m[0]) / full if full > 0 else np.nan

    def curv_of(mat_idx):
        m = dh[mat_idx].mean(axis=0)
        full, half = m[-1] - m[0], m[len(cps) // 2] - m[0]
        if full <= 0:
            return "flat"
        r = half / full
        return "saturating" if r > 0.6 else ("accelerating" if r < 0.4 else "linear")

    all_idx = np.arange(len(ids))
    obs_ratio = float(ratio_of(all_idx))
    obs_curv = curv_of(all_idx)
    ratios, curvs = [], []
    for _ in range(N_BOOT):
        idx = rng_twin.integers(0, len(ids), len(ids))
        r = ratio_of(idx)
        if not np.isnan(r):
            ratios.append(r)
        curvs.append(curv_of(idx))
    ratio_ci = [float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))]
    from collections import Counter
    curv_frac = {k: v / N_BOOT for k, v in Counter(curvs).items()}
    top_curv, top_frac = max(curv_frac.items(), key=lambda kv: kv[1])
    if ratio_ci[0] >= FROZEN_BAND[0] and ratio_ci[1] <= FROZEN_BAND[1]:
        shape_verdict = "corroborated"
    elif ratio_ci[1] < FROZEN_BAND[0] or ratio_ci[0] > FROZEN_BAND[1]:
        shape_verdict = "falsified"
    else:
        shape_verdict = "not established"
    a5 = {"n_confirmatory_pairs": len(ids), "checkpoints": cps,
          "mean_paired_final_diff": float(np.mean(pd)),
          "ci95": ci_twin, "p_signflip_onesided": p_twin,
          "separation_established": p_twin < ALPHA and ci_twin[0] > 0,
          "mean_curve_half_full_ratio": obs_ratio, "ratio_ci95": ratio_ci,
          "frozen_band": list(FROZEN_BAND), "shape_verdict": shape_verdict,
          "mean_curve_curvature": obs_curv,
          "curvature_bootstrap_fractions": curv_frac,
          "curvature_established": top_frac >= 0.8,
          "curvature_top_class": top_curv}

    # A6 capability
    a6 = {}
    ipath = os.path.join(RESULTS, "capability_items.csv")
    if os.path.exists(ipath):
        irows = list(csv.DictReader(open(ipath)))
        by = {}
        for r in irows:
            by.setdefault(r["arm"], {})[(r["seed"], r["probe_idx"])] = int(r["hit"])
        mech = by["mechanism"]
        keys = sorted(mech)
        rng_cap = np.random.default_rng(MASTER + 55)
        all_equiv = True
        for other in sorted(k for k in by if k != "mechanism"):
            d = np.array([mech[k] - by[other][k] for k in keys], dtype=float)
            ci = boot_ci(d, rng_cap, np.mean)
            eq = -CAP_MARGIN < ci[0] and ci[1] < CAP_MARGIN
            all_equiv &= eq
            a6[f"mechanism_vs_{other}"] = {"mean_paired_diff": float(d.mean()),
                                            "items_bootstrap_ci95": ci,
                                            "margin": CAP_MARGIN, "equivalent": eq,
                                            "n_items": len(d)}
        a6["joint_all_equivalent_IUT"] = all_equiv
    else:
        a6["error"] = "capability_items.csv missing"

    out = {"master_seed": MASTER, "alpha": ALPHA, "sme_c": SME_C,
           "a1_contrasts_paired": a1, "a3_semantic_guard": a3,
           "a4_accumulation": a4, "a5_twins": a5, "a6_capability_paired": a6}
    # joint C2 verdict under the frozen final rule
    jc = json.load(open(os.path.join(RESULTS, "joint_check_real.json")))
    out["a0_joint_check"] = {
        "informative_thresholds_met": jc["thresholds_met"]["N_lex >= theta_N"] and jc["thresholds_met"]["C_sty >= theta_C"],
        "semantic_guard_holds": a3["guard_holds"],
        "outside_sampling_envelope": jc["outside_sampling_envelope"],
        "all_four_contrasts_established": all(a1[n]["established"] for n, *_ in CONTRASTS),
        "joint_pass": (jc["thresholds_met"]["N_lex >= theta_N"] and jc["thresholds_met"]["C_sty >= theta_C"]
                       and a3["guard_holds"] and jc["outside_sampling_envelope"]
                       and all(a1[n]["established"] for n, *_ in CONTRASTS)),
    }
    with open(os.path.join(RESULTS, "final_inference.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
