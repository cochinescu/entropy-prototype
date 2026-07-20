"""Regenerate every CSV, figure, and RESULTS.md from one fixed seed.

Order is load-bearing (plan §4, C6's evidential order):
  Stage A  state-space model -> results/model_predictions.csv + predicted
           shape features, FROZEN (sha256 recorded; regeneration must match).
  Stage B  novelty matching on the CALIBRATION split (cross-fitting).
  Stage C  seven arms + validations on untouched CONFIRMATORY seeds.
  Stage D  live twin experiment; measured shape vs the frozen prediction.
  Stage E  figures + RESULTS.md + run_meta.json.

Everything here runs against the SYNTHETIC base model: the outputs are
pipeline validation, not the paper's results (banner in RESULTS.md). The one
paper-grade artifact is Stage A, which is LLM-free by design.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from entropyllm.arms import (  # noqa: E402
    CORE_ARMS,
    MECHANISM,
    RANDOMNESS_MATCHED,
    sampling_grid,
)
from entropyllm.basemodel import SyntheticBaseModel  # noqa: E402
from entropyllm.metrics import distinctiveness, topic_permutation_shift  # noqa: E402
from entropyllm.pipeline import boilerplate_conversation, run_arm  # noqa: E402
from entropyllm.selection import match_temperature  # noqa: E402
from entropyllm.shape import agreement, compute_features  # noqa: E402
from entropyllm.statespace import ModelConfig, divergence_band  # noqa: E402
from entropyllm.twins import CHECKPOINTS, run_twin_experiment  # noqa: E402
from scripts.plot import fig_accumulation, fig_divergence, fig_quadrant  # noqa: E402

RESULTS = ROOT / "results"
MASTER_SEED = 20260711
CAL_SEED = MASTER_SEED + 1_000_000   # calibration split (matching only)
CONF_SEED = MASTER_SEED + 2_000_000  # confirmatory split (all reported numbers)
N_CONV = 8
N_TURNS = 24
N_TWIN_PAIRS = 12
TWIN_TURNS = 40
N_PILOT_PAIRS = 2  # affine-overlay calibration pairs (figure only)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def band_pct(vals: list[float]) -> str:
    v = np.array(vals)
    return f"{np.median(v):.3f} [{np.quantile(v, 0.025):.3f}, {np.quantile(v, 0.975):.3f}]"


# ---------------------------------------------------------------- Stage A

def stage_a() -> tuple[dict, dict]:
    cfg = ModelConfig(n_steps=TWIN_TURNS, n_pairs=48)
    band = divergence_band(cfg, master_seed=MASTER_SEED)
    rows = []
    for mode, data in band["modes"].items():
        for t in range(cfg.n_steps + 1):
            rows.append(
                {
                    "mode": mode,
                    "t": t,
                    "q05": f"{data['q05'][t]:.6f}",
                    "q50": f"{data['q50'][t]:.6f}",
                    "q95": f"{data['q95'][t]:.6f}",
                }
            )
    path = RESULTS / "model_predictions.csv"
    write_csv(path, rows)

    diff = band["modes"]["different_history"]
    same = band["modes"]["same_history"]
    predicted = compute_features(diff["q50"], diff["curves"][:, -1], same["curves"][:, -1])
    (RESULTS / "predicted_shape.json").write_text(json.dumps(predicted.to_dict(), indent=2))

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    frozen = RESULTS / "FROZEN_model_predictions.sha256"
    if frozen.exists():
        recorded = frozen.read_text().split()[0]
        if recorded != digest:
            raise RuntimeError(
                "model_predictions.csv no longer matches its frozen hash — "
                "the pre-registered prediction may have been altered. "
                f"frozen={recorded} current={digest}"
            )
        freshly_frozen = False
    else:
        frozen.write_text(f"{digest}  model_predictions.csv\n")
        freshly_frozen = True
    return {"band": band, "predicted": predicted, "digest": digest, "freshly_frozen": freshly_frozen}, {
        "n_steps": cfg.n_steps,
        "n_pairs": cfg.n_pairs,
    }


# ---------------------------------------------------------------- Stage B

def stage_b(bm: SyntheticBaseModel) -> dict:
    mech_cal = run_arm(MECHANISM, bm, N_CONV, CAL_SEED, n_turns=N_TURNS)
    target = float(np.median([r.summary()["N_lex"] for r in mech_cal]))

    def measure(temp: float) -> float:
        from dataclasses import replace

        arm = replace(RANDOMNESS_MATCHED, temperature=temp)
        runs = run_arm(arm, bm, 4, CAL_SEED + 500, n_turns=N_TURNS)
        return float(np.median([r.summary()["N_lex"] for r in runs]))

    temp, achieved = match_temperature(target, measure, tol=0.02)
    info = {"target_N_lex": target, "matched_temperature": temp, "achieved_N_lex": achieved, "tolerance": 0.02}
    (RESULTS / "matching.json").write_text(json.dumps(info, indent=2))
    return info


# ---------------------------------------------------------------- Stage C

def stage_c(bm: SyntheticBaseModel, matched_temp: float) -> dict:
    from dataclasses import replace

    arms = [replace(a, temperature=matched_temp) if a.name == "randomness_matched" else a for a in CORE_ARMS]
    quadrant_rows, results_by_arm = [], {}
    for arm in arms:
        runs = run_arm(arm, bm, N_CONV, CONF_SEED, n_turns=N_TURNS)
        results_by_arm[arm.name] = runs
        for i, r in enumerate(runs):
            quadrant_rows.append({"arm": arm.name, "conversation": i, **{k: f"{v:.4f}" for k, v in r.summary().items()}})
    bland = boilerplate_conversation(N_TURNS)
    quadrant_rows.append({"arm": "bland_boilerplate", "conversation": 0, **{k: f"{v:.4f}" for k, v in bland.summary().items()}})
    write_csv(RESULTS / "quadrant.csv", quadrant_rows)

    grid_rows = []
    for arm in sampling_grid():
        runs = run_arm(arm, bm, 3, CONF_SEED + 7000, n_turns=N_TURNS)
        n = float(np.median([r.summary()["N_lex"] for r in runs]))
        c = float(np.median([r.summary()["C_sty"] for r in runs]))
        grid_rows.append({"arm": arm.name, "temperature": arm.temperature, "top_p": arm.top_p, "N_lex": f"{n:.4f}", "C_sty": f"{c:.4f}"})
    write_csv(RESULTS / "axes.csv", grid_rows)
    grid_n = np.array([float(r["N_lex"]) for r in grid_rows])
    grid_c = np.array([float(r["C_sty"]) for r in grid_rows])
    grid_corr = float(np.corrcoef(grid_n, grid_c)[0, 1])

    acc_rows, acc_series = [], {}
    for name in ("mechanism", "memory_reset", "randomness_matched"):
        per_turn = np.median(np.array([r.c_sty for r in results_by_arm[name]]), axis=0)
        acc_series[name] = per_turn
        for t, v in enumerate(per_turn):
            acc_rows.append({"arm": name, "t": t + 1, "C_sty_median": f"{v:.4f}"})
    write_csv(RESULTS / "accumulation.csv", acc_rows)

    mech_runs = results_by_arm["mechanism"]
    shifts = [topic_permutation_shift(r.texts[:-1], r.texts[-1], seed=i) for i, r in enumerate(mech_runs)]
    d_pairs = [
        distinctiveness(mech_runs[i].texts, mech_runs[j].texts, mech_runs[i].texts[-1])
        for i in range(len(mech_runs))
        for j in range(len(mech_runs))
        if i != j
    ]
    bland_texts = bland.texts
    bland_dist = distinctiveness(bland_texts, list(bland_texts), bland_texts[-1])

    overhead_rows = [
        {
            "arm": "mechanism",
            "selection_us_per_turn": band_pct([r.selection_us_per_turn for r in mech_runs]),
            "generation_us_per_turn": band_pct([r.generation_us_per_turn for r in mech_runs]),
        }
    ]
    write_csv(RESULTS / "overhead.csv", overhead_rows)

    return {
        "arms": results_by_arm,
        "bland": bland,
        "grid_rows": grid_rows,
        "grid_corr": grid_corr,
        "acc_series": acc_series,
        "topic_shift_max": float(np.max(shifts)),
        "distinctiveness_median": float(np.median(d_pairs)),
        "bland_distinctiveness": float(bland_dist),
        "overhead": overhead_rows[0],
    }


# ---------------------------------------------------------------- Stage D

def stage_d(bm: SyntheticBaseModel, a_out: dict) -> dict:
    rows = run_twin_experiment(bm, N_TWIN_PAIRS, MASTER_SEED, n_turns=TWIN_TURNS)
    write_csv(RESULTS / "divergence.csv", [{**r, "d_sty": f"{r['d_sty']:.5f}", "d_sem": f"{r['d_sem']:.5f}"} for r in rows])

    cps = np.array(sorted({r["t"] for r in rows}))
    pilots = set(range(MASTER_SEED * 100, MASTER_SEED * 100 + N_PILOT_PAIRS))

    def curves(mode: str, confirmatory_only: bool) -> np.ndarray:
        pair_ids = sorted({r["pair"] for r in rows if r["mode"] == mode})
        if confirmatory_only:
            pair_ids = [p for p in pair_ids if p not in pilots]
        return np.array([[next(r["d_sty"] for r in rows if r["mode"] == mode and r["pair"] == p and r["t"] == t) for t in cps] for p in pair_ids])

    diff_conf, same_conf = curves("different_history", True), curves("same_history", True)
    diff_pilot = curves("different_history", False)[:N_PILOT_PAIRS]

    measured = compute_features(np.median(diff_conf, axis=0), diff_conf[:, -1], same_conf[:, -1])
    predicted = a_out["predicted"]
    checks = agreement(predicted, measured)

    # Affine overlay (figure only): fit scale>0 + offset on the PILOT pairs.
    model_md = a_out["band"]["modes"]["different_history"]["q50"][cps]
    pilot_md = np.median(diff_pilot, axis=0)
    A = np.vstack([model_md, np.ones_like(model_md)]).T
    scale, offset = np.linalg.lstsq(A, pilot_md, rcond=None)[0]
    miscalibrated = bool(scale <= 0)
    if miscalibrated:
        scale, offset = 1.0, 0.0  # report, never invert (plan §2ii)

    return {
        "cps": cps,
        "diff_conf": diff_conf,
        "same_conf": same_conf,
        "measured": measured,
        "checks": checks,
        "affine": {"scale": float(scale), "offset": float(offset), "miscalibrated": miscalibrated},
    }


# ---------------------------------------------------------------- Stage E

def stage_e(a_out: dict, b_out: dict, c_out: dict, d_out: dict) -> None:
    arm_points = {
        name: (
            float(np.median([r.summary()["C_sty"] for r in runs])),
            float(np.median([r.summary()["N_lex"] for r in runs])),
        )
        for name, runs in c_out["arms"].items()
    }
    arm_points["bland_boilerplate"] = (c_out["bland"].summary()["C_sty"], c_out["bland"].summary()["N_lex"])
    grid_points = [(float(r["C_sty"]), float(r["N_lex"])) for r in c_out["grid_rows"]]
    fig_quadrant(RESULTS / "fig1_quadrant.png", arm_points, grid_points)
    fig_accumulation(RESULTS / "fig2_accumulation.png", c_out["acc_series"])

    band = a_out["band"]["modes"]["different_history"]
    same_band = a_out["band"]["modes"]["same_history"]
    steps = np.arange(len(band["q50"]))
    sc, off = d_out["affine"]["scale"], d_out["affine"]["offset"]
    fig_divergence(
        RESULTS / "fig3_divergence.png",
        steps,
        sc * band["q05"] + off,
        sc * band["q50"] + off,
        sc * band["q95"] + off,
        sc * same_band["q50"] + off,
        d_out["cps"],
        np.median(d_out["diff_conf"], axis=0),
        np.quantile(d_out["diff_conf"], 0.025, axis=0),
        np.quantile(d_out["diff_conf"], 0.975, axis=0),
        np.median(d_out["same_conf"], axis=0),
    )

    pred, meas, checks = a_out["predicted"], d_out["measured"], d_out["checks"]
    mech = arm_points["mechanism"]
    lines = [
        "# Synthetic validation results (generated by scripts/reproduce.py)",
        "",
        f"Seed: `{MASTER_SEED}` · conversations/arm: {N_CONV} × {N_TURNS} turns · twin pairs: {N_TWIN_PAIRS}/mode × {TWIN_TURNS} turns",
        "",
        "> **Honesty banner.** Every number below was produced against the bundled",
        "> SYNTHETIC base model (a seeded stand-in emulating an LLM's candidate",
        "> distribution). These are PIPELINE-VALIDATION numbers — they demonstrate",
        "> that the mechanism, metrics, arms, matching, and twin machinery run",
        "> end-to-end and behave directionally as designed. They are NOT the",
        "> paper's measured results; those require the real open-weight base model",
        "> (plan §5, W2–W3). The one paper-grade artifact here is",
        "> `model_predictions.csv`: the state-space model's divergence band is",
        "> LLM-free by design and is FROZEN (sha256 below) before any base-model run.",
        "",
        "## Stage A — frozen model prediction (C6, LLM-free)",
        "",
        f"- `model_predictions.csv` sha256: `{a_out['digest']}`"
        + (" (frozen this run)" if a_out["freshly_frozen"] else " (matches existing freeze)"),
        f"- Predicted shape features: monotone_fraction={pred.monotone_fraction:.3f}, "
        f"half_full_ratio={pred.half_full_ratio:.3f}, curvature={pred.curvature_class}, "
        f"floor_separation={pred.floor_separation:.2f}",
        "",
        "## Stage B — novelty matching (calibration split only)",
        "",
        f"- target mechanism N_lex = {b_out['target_N_lex']:.3f}; matched pure-sampling "
        f"temperature = {b_out['matched_temperature']:.3f} (achieved N_lex = {b_out['achieved_N_lex']:.3f}, tol {b_out['tolerance']})",
        "",
        "## Stage C — arms on the confirmatory split",
        "",
        "| arm | N_lex | N_sem | C_sty | C_sem |",
        "|---|---|---|---|---|",
    ]
    for name, runs in c_out["arms"].items():
        s = {k: band_pct([r.summary()[k] for r in runs]) for k in ("N_lex", "N_sem", "C_sty", "C_sem")}
        lines.append(f"| {name} | {s['N_lex']} | {s['N_sem']} | {s['C_sty']} | {s['C_sem']} |")
    bl = c_out["bland"].summary()
    lines += [
        f"| bland_boilerplate | {bl['N_lex']:.3f} | {bl['N_sem']:.3f} | {bl['C_sty']:.3f} | {bl['C_sem']:.3f} |",
        "",
        f"- Mechanism quadrant position (C_sty, N_lex) = ({mech[0]:.3f}, {mech[1]:.3f}).",
        f"- Pure-sampling grid N–C correlation: r = {c_out['grid_corr']:.3f} (the knob trade-off; see `axes.csv`).",
        "- **Honest note on C2/C3:** against the SYNTHETIC stand-in the mechanism does",
        "  not visibly escape the sampling envelope on C_sty (all arms cluster in a",
        "  narrow consistency range) and the accumulation curves (Fig. 2) do not",
        "  separate the mechanism from memory_reset either — per-turn C_sty is",
        "  dominated by the stand-in's sampling noise, since its voice is strongly",
        "  conditioned by construction in EVERY arm. This is a property of the",
        "  stand-in, not evidence about C2/C3 on a real base model; the",
        "  quadrant-separation and accumulation contrasts are exactly what the",
        "  real-model grid (W2) must answer, and the paper commits to publishing",
        "  the quadrant wherever the points land (plan R1). The twin experiment",
        "  (Stage D) does NOT share this limitation: its estimator averages the",
        "  sampling noise out by design, which is why the C6 contrast is visible",
        "  already on the stand-in.",
        f"- Topic-permutation shift of stylometric C (max over mechanism runs): {c_out['topic_shift_max']:.2e} (voice, not content).",
        f"- Between-agent distinctiveness (mechanism, median): {c_out['distinctiveness_median']:.3f}; bland twins: {c_out['bland_distinctiveness']:.3f}.",
        f"- Selection-layer overhead: {c_out['overhead']['selection_us_per_turn']} µs/turn vs generation {c_out['overhead']['generation_us_per_turn']} µs/turn.",
        "",
        "## Stage D — twin divergence: measured vs the frozen prediction (C6)",
        "",
        "| feature | predicted | measured | criterion | pass |",
        "|---|---|---|---|---|",
        f"| monotone_fraction | {pred.monotone_fraction:.3f} | {meas.monotone_fraction:.3f} | ≥ 0.80 | {checks['monotone']} |",
        f"| curvature_class | {pred.curvature_class} | {meas.curvature_class} | equal | {checks['curvature_class']} |",
        f"| half_full_ratio | {pred.half_full_ratio:.3f} | {meas.half_full_ratio:.3f} | ± 0.20 | {checks['half_full_ratio']} |",
        f"| floor_separation | {pred.floor_separation:.2f} | {meas.floor_separation:.2f} | ≥ 1.5 | {checks['floor_separation']} |",
        "",
        f"**Model/measurement agreement (synthetic validation): {'YES' if checks['overall'] else 'NO'}**",
        "",
        f"- Affine figure overlay: scale = {d_out['affine']['scale']:.4f} (> 0 required), offset = {d_out['affine']['offset']:.4f}, "
        f"fit on {N_PILOT_PAIRS} pilot pairs, applied once to the confirmatory pairs"
        + (" — **MISCALIBRATED (scale ≤ 0), identity overlay used and reported**" if d_out["affine"]["miscalibrated"] else "") + ".",
        "- The confirmatory shape features are computed on raw curves; the affine map is figure-only (plan §2ii).",
        "",
        "## Files",
        "",
        "`model_predictions.csv` `predicted_shape.json` `FROZEN_model_predictions.sha256` "
        "`matching.json` `quadrant.csv` `axes.csv` `accumulation.csv` `overhead.csv` "
        "`divergence.csv` `fig1_quadrant.png` `fig2_accumulation.png` `fig3_divergence.png` `run_meta.json`",
        "",
    ]
    (RESULTS / "RESULTS.md").write_text("\n".join(lines))


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    bm = SyntheticBaseModel()
    a_out, a_meta = stage_a()
    b_out = stage_b(bm)
    c_out = stage_c(bm, b_out["matched_temperature"])
    d_out = stage_d(bm, a_out)
    stage_e(a_out, b_out, c_out, d_out)
    (RESULTS / "run_meta.json").write_text(
        json.dumps(
            {
                "master_seed": MASTER_SEED,
                "calibration_seed": CAL_SEED,
                "confirmatory_seed": CONF_SEED,
                "n_conversations_per_arm": N_CONV,
                "n_turns": N_TURNS,
                "n_twin_pairs_per_mode": N_TWIN_PAIRS,
                "twin_turns": TWIN_TURNS,
                "statespace": a_meta,
                "base_model": "SyntheticBaseModel (pipeline validation only)",
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
            indent=2,
        )
    )
    print("reproduce: OK — results/ regenerated. Agreement:",
          "YES" if d_out["checks"]["overall"] else "NO")


if __name__ == "__main__":
    main()
