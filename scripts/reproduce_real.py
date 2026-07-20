"""W2: the real-base-model PILOT grid. Writes results_real/, never results/.

Stages (order is load-bearing):
  R0  verify the FROZEN model prediction hash (evidential order: the C6 band
      predates every generation run, synthetic or real), configure real
      topic lexicons, load the pinned model.
  R1  CALIBRATION split: mechanism conversations -> freeze theta_N/theta_C by
      the pre-registered rule (floor-to-0.05 of the calibration 25th
      percentile) into results_real/THRESHOLDS_FROZEN.json (verified, never
      recomputed, on re-runs); novelty matching by bisection.
  R2  CONFIRMATORY split: six core arms + sampling grid -> quadrant_real.csv,
      accumulation_real.csv; joint manipulation check evaluated against the
      frozen thresholds with conversation-level bootstrap contrasts.
  R3  twins at pilot scale -> divergence_real.csv; shape features evaluated
      on the frozen band's matching horizon prefix (documented convention).
  R4  capability probes (pilot: accuracies with Wilson intervals; the
      pre-registered equivalence margins are NOT assessable at this n and
      the report says so).
  R5  figures + RESULTS_REAL.md + run_meta_real.json.

PILOT framing: sizes here are the pilot constants frozen in PROTOCOL.md;
the full pre-registered grid (seed counts with power rationale) remains
future work and nothing here claims otherwise.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from entropyllm.arms import (  # noqa: E402
    ArmConfig,
    CONSISTENCY_ONLY,
    LOW_VARIANCE,
    MECHANISM,
    MEMORY_RESET,
    NOVELTY_ONLY,
    RANDOMNESS_MATCHED,
)
from entropyllm.capability import run_probes  # noqa: E402
from entropyllm.pipeline import run_arm, run_conversation  # noqa: E402
from entropyllm.realmodel import (  # noqa: E402
    GRID_MODEL_NAME,
    GRID_MODEL_REVISION,
    PILOT_MODEL_NAME,
    PILOT_MODEL_REVISION,
    RealBaseModel,
    configure_real_topics,
)
from entropyllm.selection import match_temperature  # noqa: E402
from entropyllm.shape import (  # noqa: E402
    ShapeFeatures,
    agreement,
    compute_features,
    curvature_class,
    half_full_ratio,
    monotone_fraction,
)
from entropyllm.state import IdentityState  # noqa: E402
from entropyllm.twins import run_twin_pair  # noqa: E402
from scripts.plot import fig_accumulation, fig_divergence, fig_quadrant  # noqa: E402

RESULTS = ROOT / "results"

SMOKE = "--smoke" in sys.argv
POWERED = "--powered" in sys.argv
FINAL = "--final" in sys.argv
if POWERED and FINAL:
    raise SystemExit("--powered and --final are mutually exclusive")
SIZED = POWERED or FINAL  # both stages carry the pre-registered inference sizes
MODEL_OVERRIDE = None
for i, a in enumerate(sys.argv):
    if a == "--model" and i + 1 < len(sys.argv):
        MODEL_OVERRIDE = sys.argv[i + 1]

OUT = ROOT / ("results_final" if FINAL else ("results_powered" if POWERED else "results_real"))

REAL_MASTER = 20260716 if FINAL else (20260714 if POWERED else 20260712)
CAL_SEED = REAL_MASTER + 1_000_000
CONF_SEED = REAL_MASTER + 2_000_000

# Pilot constants (PROTOCOL.md real-model pilot section); POWERED constants are
# the frozen powered-grid section (n=24/arm gives 80% power for C-contrasts
# >= 0.024 at the pilot's conversation-level SD of 0.030; capability n=150/arm
# makes the +/-0.10 TOST margin assessable).
N_TURNS = 4 if SMOKE else 12
WINDOW = 2 if SMOKE else 6
N_CAND = 2 if SMOKE else 4
CAL_CONV = 1 if SMOKE else (6 if SIZED else 4)
CONF_CONV = 1 if SMOKE else (56 if FINAL else (24 if POWERED else 6))
GRID = [(0.9, 0.9)] if SMOKE else [(0.4, 0.9), (0.9, 0.9), (1.5, 0.9), (0.9, 0.7)]
GRID_CONV = 1 if SMOKE else (8 if SIZED else 3)
MATCH_CONV = 1 if SMOKE else (3 if SIZED else 2)
MATCH_TOL = 0.05 if SMOKE else 0.03
# per mode; FINAL sizes from results_final_design/design.json (simulation-based)
TWIN_PAIRS = 1 if SMOKE else (18 if FINAL else (8 if POWERED else 4))
TWIN_PILOT_PAIRS = 2 if SIZED else 1
TWIN_TURNS = 6 if SMOKE else 24
TWIN_CHECKPOINTS = (0, 3, 6) if SMOKE else (0, 8, 16, 24)
TWIN_PROBES = 1 if SMOKE else 3
PROBE_BATCH = 2 if SMOKE else 12
CAP_SEEDS = [REAL_MASTER + 77] if SMOKE else [REAL_MASTER + 77 + i for i in range(15 if SIZED else 2)]
CAP_TOST_MARGIN = 0.10  # pre-registered equivalence margin on probe accuracy


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def band_pct(vals) -> str:
    v = np.array(list(vals), dtype=float)
    return f"{np.median(v):.3f} [{np.quantile(v, 0.025):.3f}, {np.quantile(v, 0.975):.3f}]"


def pilot_arm(arm: ArmConfig) -> ArmConfig:
    return replace(arm, n_candidates=N_CAND) if arm.use_selection else arm


def perm_p_greater(a, b, rng: np.random.Generator, n: int = 10_000) -> float:
    """One-sided permutation p-value for median(a) > median(b), seeded."""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    obs = np.median(a) - np.median(b)
    pooled = np.concatenate([a, b])
    k = len(a)
    hits = 0
    for _ in range(n):
        rng.shuffle(pooled)
        if np.median(pooled[:k]) - np.median(pooled[k:]) >= obs:
            hits += 1
    return (1 + hits) / (n + 1)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, p * (m - rank)))
        adj[k] = running
    return adj


def tost_two_proportions(h1: int, n1: int, h2: int, n2: int, margin: float) -> float:
    """TOST p-value for |p1 - p2| < margin (normal approximation)."""
    from math import erf, sqrt

    p1, p2 = h1 / n1, h2 / n2
    se = sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2) or 1e-9
    z_lower = ((p1 - p2) + margin) / se   # H0: diff <= -margin
    z_upper = (margin - (p1 - p2)) / se   # H0: diff >= +margin
    phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    return max(1 - phi(z_lower), 1 - phi(z_upper))


# ------------------------------------------------------------------- R0

def stage_r0() -> RealBaseModel:
    frozen = (RESULTS / "FROZEN_model_predictions.sha256").read_text().split()[0]
    current = hashlib.sha256((RESULTS / "model_predictions.csv").read_bytes()).hexdigest()
    if frozen != current:
        raise RuntimeError("frozen model prediction hash mismatch — aborting real run")
    log(f"R0 frozen prediction verified ({frozen[:8]}...)")
    configure_real_topics()
    default_model = GRID_MODEL_NAME if SIZED else PILOT_MODEL_NAME
    default_revision = GRID_MODEL_REVISION if SIZED else PILOT_MODEL_REVISION
    bm = RealBaseModel(
        model_name=MODEL_OVERRIDE or default_model,
        revision=None if MODEL_OVERRIDE else default_revision,
    )
    bm._ensure()
    log(f"R0 model loaded: {bm.model_name} revision={bm.revision or 'unconstrained'} (powered={POWERED})")
    return bm


# ------------------------------------------------------------------- R1

def stage_r1(bm: RealBaseModel) -> dict:
    tpath = OUT / "THRESHOLDS_FROZEN.json"
    log("R1 calibration: mechanism arm")
    cal = run_arm(pilot_arm(MECHANISM), bm, CAL_CONV, CAL_SEED, n_turns=N_TURNS)
    n_vals = [r.summary(WINDOW)["N_lex"] for r in cal]
    nsem_vals = [r.summary(WINDOW)["N_sem"] for r in cal]
    c_vals = [r.summary(WINDOW)["C_sty"] for r in cal]

    def floor05(x: float) -> float:
        return float(np.floor(x * 20) / 20)

    # Pilot revision 2: each novelty VARIANT gets its own threshold from its
    # own calibration distribution — applying the lexical theta to the
    # semantic variant (whose scale under recurring-intent scripts is near
    # zero by design) was a pilot-1 mis-specification, documented in PROTOCOL.
    computed = {
        "theta_N": floor05(float(np.quantile(n_vals, 0.25))),
        "theta_Nsem": floor05(float(np.quantile(nsem_vals, 0.25))),
        "theta_C": floor05(float(np.quantile(c_vals, 0.25))),
        "rule": "floor-to-0.05 of the calibration 25th percentile, per axis and per novelty variant (pre-registered)",
        "calibration_N": n_vals,
        "calibration_Nsem": nsem_vals,
        "calibration_C": c_vals,
    }
    if tpath.exists():
        frozen = json.loads(tpath.read_text())
        log(f"R1 thresholds already frozen: theta_N={frozen['theta_N']} theta_C={frozen['theta_C']} (kept)")
        thresholds = frozen
    else:
        tpath.write_text(json.dumps(computed, indent=2))
        thresholds = computed
        log(f"R1 thresholds FROZEN: theta_N={computed['theta_N']} theta_C={computed['theta_C']}")

    target = float(np.median(n_vals))

    def measure(temp: float) -> float:
        arm = replace(RANDOMNESS_MATCHED, temperature=temp)
        runs = run_arm(arm, bm, MATCH_CONV, CAL_SEED + 500, n_turns=N_TURNS)
        v = float(np.median([r.summary(WINDOW)["N_lex"] for r in runs]))
        log(f"R1 matching probe T={temp:.3f} -> N_lex={v:.3f}")
        return v

    temp, achieved = match_temperature(target, measure, lo=0.2, hi=1.8, tol=MATCH_TOL, max_iter=4)
    matching = {"target_N_lex": target, "matched_temperature": temp, "achieved_N_lex": achieved, "tolerance": MATCH_TOL}
    (OUT / "matching_real.json").write_text(json.dumps(matching, indent=2))
    log(f"R1 matched temperature {temp:.3f} (achieved {achieved:.3f}, target {target:.3f})")
    return {"thresholds": thresholds, "matching": matching}


# ------------------------------------------------------------------- R2

def stage_r2(bm: RealBaseModel, matched_temp: float, thresholds: dict) -> dict:
    arms = [
        pilot_arm(MECHANISM),
        LOW_VARIANCE,
        replace(RANDOMNESS_MATCHED, temperature=matched_temp),
        pilot_arm(MEMORY_RESET),
        pilot_arm(NOVELTY_ONLY),
        pilot_arm(CONSISTENCY_ONLY),
    ]
    rows, by_arm = [], {}
    for arm in arms:
        log(f"R2 confirmatory arm: {arm.name}")
        runs = run_arm(arm, bm, CONF_CONV, CONF_SEED, n_turns=N_TURNS)
        by_arm[arm.name] = runs
        for i, r in enumerate(runs):
            rows.append({"arm": arm.name, "conversation": i, **{k: f"{v:.4f}" for k, v in r.summary(WINDOW).items()}})
    write_csv(OUT / "quadrant_real.csv", rows)

    grid_rows = []
    for t, p in GRID:
        arm = ArmConfig(f"grid_T{t}_p{p}", use_selection=False, temperature=t, top_p=p, stream_on=False)
        log(f"R2 grid point T={t} p={p}")
        runs = run_arm(arm, bm, GRID_CONV, CONF_SEED + 7000, n_turns=N_TURNS)
        grid_rows.append({
            "arm": arm.name, "temperature": t, "top_p": p,
            "N_lex": f"{np.median([r.summary(WINDOW)['N_lex'] for r in runs]):.4f}",
            "C_sty": f"{np.median([r.summary(WINDOW)['C_sty'] for r in runs]):.4f}",
        })
    write_csv(OUT / "axes_real.csv", grid_rows)

    acc_rows, acc_series = [], {}
    for name in ("mechanism", "memory_reset", "randomness_matched"):
        per_turn = np.median(np.array([r.c_sty for r in by_arm[name]]), axis=0)
        acc_series[name] = per_turn
        for t, v in enumerate(per_turn):
            acc_rows.append({"arm": name, "t": t + 1, "C_sty_median": f"{v:.4f}"})
    write_csv(OUT / "accumulation_real.csv", acc_rows)

    # Joint manipulation check vs frozen thresholds + bootstrap contrasts.
    rng = np.random.default_rng(REAL_MASTER + 9)
    mech = by_arm["mechanism"]
    mech_summ = [r.summary(WINDOW) for r in mech]

    def boot_diff(a_vals, b_vals, n=2000):
        a, b = np.array(a_vals), np.array(b_vals)
        diffs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(n)]
        return float(np.median(a) - np.median(b)), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))

    def vals(name, key):
        return [r.summary(WINDOW)[key] for r in by_arm[name]]

    contrast_data = {
        "N_vs_low_variance": (vals("mechanism", "N_lex"), vals("low_variance", "N_lex")),
        "C_vs_randomness_matched": (vals("mechanism", "C_sty"), vals("randomness_matched", "C_sty")),
        "C_vs_novelty_only": (vals("mechanism", "C_sty"), vals("novelty_only", "C_sty")),
        "N_vs_consistency_only": (vals("mechanism", "N_lex"), vals("consistency_only", "N_lex")),
    }
    contrasts = {k: boot_diff(a, b) for k, (a, b) in contrast_data.items()}
    # Pre-registered inference (powered grid): one-sided permutation tests in
    # the stated directions, Holm-corrected across the four contrasts.
    perm_rng = np.random.default_rng(REAL_MASTER + 11)
    pvals = {k: perm_p_greater(a, b, perm_rng) for k, (a, b) in contrast_data.items()}
    pvals_holm = holm(pvals)
    mech_N = float(np.median([s["N_lex"] for s in mech_summ]))
    mech_Nsem = float(np.median([s["N_sem"] for s in mech_summ]))
    mech_C = float(np.median([s["C_sty"] for s in mech_summ]))
    thresholds_met = {
        "N_lex >= theta_N": mech_N >= thresholds["theta_N"],
        "N_sem >= theta_Nsem": mech_Nsem >= thresholds["theta_Nsem"],
        "C_sty >= theta_C": mech_C >= thresholds["theta_C"],
    }
    envelope_escape = all(
        not (float(g["N_lex"]) >= mech_N and float(g["C_sty"]) >= mech_C) for g in grid_rows
    )
    contrasts_pass = {k: bool(pvals_holm[k] < 0.05) for k in pvals_holm}
    check = {
        "thresholds_met": thresholds_met,
        "contrasts_median_and_CI": contrasts,
        "contrast_p_holm": pvals_holm,
        "contrasts_pass_holm05": contrasts_pass,
        "outside_sampling_envelope": envelope_escape,
        "joint_check_pass": bool(all(thresholds_met.values()) and all(contrasts_pass.values()) and envelope_escape),
        "note": (
            f"final grid: run-time unrestricted permutation tests, Holm-corrected, n={CONF_CONV} conversations/arm; "
            "the FROZEN primary inference (paired sign-flip scheme, equivalence rules) is scripts/finalgrid_analysis.py"
            if FINAL else
            "powered grid: one-sided permutation tests, Holm-corrected, n=24 conversations/arm"
            if POWERED else
            "pilot scale: contrasts are bootstrap medians with 95% CIs over few conversations; the powered grid carries the pre-registered inference"
        ),
    }
    (OUT / "joint_check_real.json").write_text(json.dumps(check, indent=2))
    log(f"R2 joint check: thresholds {thresholds_met}, envelope escape {envelope_escape}")
    return {"by_arm": by_arm, "grid_rows": grid_rows, "acc_series": acc_series, "check": check, "mech_point": (mech_C, mech_N)}


# ------------------------------------------------------------------- R3

def stage_r3(bm: RealBaseModel) -> dict:
    rows = []
    for mode in ("different_history", "same_history"):
        for i in range(TWIN_PAIRS):
            log(f"R3 twins {mode} pair {i + 1}/{TWIN_PAIRS}")
            rows.extend(
                run_twin_pair(
                    mode, REAL_MASTER * 100 + i, bm,
                    n_turns=TWIN_TURNS, checkpoints=TWIN_CHECKPOINTS,
                    arm=pilot_arm(MECHANISM), n_probes=TWIN_PROBES, probe_batch=PROBE_BATCH,
                )
            )
    write_csv(OUT / "divergence_real.csv", [{**r, "d_sty": f"{r['d_sty']:.5f}", "d_sem": f"{r['d_sem']:.5f}"} for r in rows])

    # Frozen-band prefix at the pilot checkpoints (no refitting: rows are read
    # straight from the frozen file).
    band = {}
    with (RESULTS / "model_predictions.csv").open() as fh:
        for r in csv.DictReader(fh):
            band.setdefault(r["mode"], {})[int(r["t"])] = (float(r["q05"]), float(r["q50"]), float(r["q95"]))
    cps = np.array(TWIN_CHECKPOINTS)
    pred_diff_md = np.array([band["different_history"][t][1] for t in cps])
    pred_same_md = np.array([band["same_history"][t][1] for t in cps])
    predicted = ShapeFeatures(
        monotone_fraction=monotone_fraction(pred_diff_md),
        half_full_ratio=half_full_ratio(pred_diff_md),
        curvature_class=curvature_class(pred_diff_md),
        floor_separation=float(pred_diff_md[-1] / pred_same_md[-1]) if pred_same_md[-1] > 0 else float("inf"),
    )

    pilots = {REAL_MASTER * 100 + i for i in range(TWIN_PILOT_PAIRS)}

    def curves(mode: str, confirmatory_only: bool) -> np.ndarray:
        ids = sorted({r["pair"] for r in rows if r["mode"] == mode})
        if confirmatory_only and len(ids) > TWIN_PILOT_PAIRS:
            ids = [p for p in ids if p not in pilots]
        return np.array([[next(r["d_sty"] for r in rows if r["mode"] == mode and r["pair"] == p and r["t"] == t) for t in cps] for p in ids])

    diff_conf, same_conf = curves("different_history", True), curves("same_history", True)
    diff_pilot = curves("different_history", False)[:TWIN_PILOT_PAIRS]
    measured = compute_features(np.median(diff_conf, axis=0), diff_conf[:, -1], same_conf[:, -1])
    checks = agreement(predicted, measured)

    pilot_md = np.median(diff_pilot, axis=0)
    A = np.vstack([pred_diff_md, np.ones_like(pred_diff_md)]).T
    scale, offset = np.linalg.lstsq(A, pilot_md, rcond=None)[0]
    miscal = bool(scale <= 0)
    if miscal:
        scale, offset = 1.0, 0.0

    log(f"R3 measured features: {measured.to_dict()} | agreement {checks['overall']}")
    return {
        "cps": cps, "pred_diff_md": pred_diff_md, "pred_same_md": pred_same_md,
        "pred_q05": np.array([band["different_history"][t][0] for t in cps]),
        "pred_q95": np.array([band["different_history"][t][2] for t in cps]),
        "diff_conf": diff_conf, "same_conf": same_conf,
        "predicted": predicted, "measured": measured, "checks": checks,
        "affine": {"scale": float(scale), "offset": float(offset), "miscalibrated": miscal},
    }


# ------------------------------------------------------------------- R4

def stage_r4(bm: RealBaseModel, matched_temp: float) -> list[dict]:
    log("R4 capability probes")
    state = IdentityState(osc_seed=REAL_MASTER + 5, noise_seed=REAL_MASTER + 6)
    run_conversation(pilot_arm(MECHANISM), bm, n_turns=N_TURNS, gen_seed=REAL_MASTER + 50,
                     stream_seed=REAL_MASTER + 51, script_seed=REAL_MASTER + 52,
                     noise_seed=REAL_MASTER + 53, osc_seed=REAL_MASTER + 54, state=state)
    conditioning = state.h
    out = []
    cap_arms = [pilot_arm(MECHANISM), LOW_VARIANCE, replace(RANDOMNESS_MATCHED, temperature=matched_temp)]
    if FINAL:
        cap_arms.append(pilot_arm(MEMORY_RESET))  # the handoff pair, in-protocol this time
    item_rows: list[dict] = []
    for arm in cap_arms:
        res = run_probes(bm, arm, conditioning, CAP_SEEDS, item_rows=item_rows if FINAL else None)
        log(f"R4 {arm.name}: {res['accuracy']:.2f} [{res['wilson_lo']:.2f}, {res['wilson_hi']:.2f}] (n={res['n']})")
        out.append(res)
    if FINAL and item_rows:
        write_csv(OUT / "capability_items.csv", item_rows)
        log(f"R4 wrote capability_items.csv ({len(item_rows)} item-level outcomes)")
    if SIZED:
        mech = out[0]
        mech["tost_p_vs_mechanism"] = ""
        for other in out[1:]:
            p = tost_two_proportions(mech["hits"], mech["n"], other["hits"], other["n"], CAP_TOST_MARGIN)
            other["tost_p_vs_mechanism"] = p
            log(f"R4 TOST |mechanism - {other['arm']}| < {CAP_TOST_MARGIN}: p = {p:.4f}")
    write_csv(OUT / "capability_real.csv", [{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in out])
    return out


# ------------------------------------------------------------------- R5

def stage_r5(r1, r2, r3, r4, model_name: str, model_revision: str | None) -> None:
    arm_points = {
        name: (
            float(np.median([r.summary(WINDOW)["C_sty"] for r in runs])),
            float(np.median([r.summary(WINDOW)["N_lex"] for r in runs])),
        )
        for name, runs in r2["by_arm"].items()
    }
    grid_points = [(float(g["C_sty"]), float(g["N_lex"])) for g in r2["grid_rows"]]
    kind_short = "final grid" if FINAL else ("powered grid" if POWERED else "real-model pilot")
    fig_quadrant(OUT / "fig1_quadrant_real.png", arm_points, grid_points,
                 title=f"The quadrant ({kind_short})")
    fig_accumulation(OUT / "fig2_accumulation_real.png", r2["acc_series"],
                     title=f"Accumulation: consistency vs horizon ({kind_short})")
    sc, off = r3["affine"]["scale"], r3["affine"]["offset"]
    fig_divergence(
        OUT / "fig3_divergence_real.png",
        r3["cps"],
        sc * r3["pred_q05"] + off, sc * r3["pred_diff_md"] + off, sc * r3["pred_q95"] + off,
        sc * r3["pred_same_md"] + off,
        r3["cps"],
        np.median(r3["diff_conf"], axis=0),
        np.quantile(r3["diff_conf"], 0.025, axis=0),
        np.quantile(r3["diff_conf"], 0.975, axis=0),
        np.median(r3["same_conf"], axis=0),
        title=f"C6: band vs measured divergence ({kind_short})",
    )

    th, match, check = r1["thresholds"], r1["matching"], r2["check"]
    pred, meas, ck = r3["predicted"], r3["measured"], r3["checks"]
    mech = r2["by_arm"]["mechanism"]
    kind = "FINAL-GRID" if FINAL else ("POWERED-GRID" if POWERED else "PILOT")
    evidence = (
        [
            "> **Evidence class.** FINAL-GRID measurements on a real open-weight base",
            "> model, at the simulation-based sizes frozen in PROTOCOL.md and",
            "> results_final_design/design.json BEFORE this run. Thresholds were",
            "> frozen from the calibration split BEFORE the confirmatory stage ran;",
            "> the C6 band comparison uses the hash-frozen prediction evaluated on",
            "> the matching horizon prefix, nothing refit. The frozen primary",
            "> inference is scripts/finalgrid_analysis.py (paired sign-flip scheme,",
            "> equivalence rules, twin mean-difference test).",
        ]
        if FINAL else
        [
            "> **Evidence class.** " + ("POWERED-GRID" if POWERED else "PILOT") + "-scale measurements on a real open-weight base",
            "> model. Stage constants are frozen in PROTOCOL.md. Thresholds were",
            "> frozen from the calibration split BEFORE the confirmatory stage ran;",
            "> the C6 band comparison uses the hash-frozen prediction evaluated on",
            "> the matching horizon prefix, nothing refit.",
        ]
    )
    lines = [
        f"# Real-base-model {kind} results (generated by scripts/reproduce_real.py)",
        "",
        f"Model: `{model_name}` · master seed `{REAL_MASTER}` · {CONF_CONV} conversations/arm x {N_TURNS} turns (final window {WINDOW}) · twins {TWIN_PAIRS}/mode x {TWIN_TURNS} turns ({TWIN_PAIRS - TWIN_PILOT_PAIRS} confirmatory) · smoke={SMOKE} · powered={POWERED} · final={FINAL}",
        "",
        *evidence,
        "",
        "## R1 — frozen thresholds + matching (calibration split)",
        "",
        f"- theta_N = {th['theta_N']}, theta_Nsem = {th['theta_Nsem']}, theta_C = {th['theta_C']} ({th['rule']})",
        f"- matched pure-sampling temperature = {match['matched_temperature']:.3f} (target N_lex {match['target_N_lex']:.3f}, achieved {match['achieved_N_lex']:.3f}, tol {match['tolerance']})",
        "",
        "## R2 — confirmatory arms",
        "",
        "| arm | N_lex | N_sem | C_sty | C_sem |",
        "|---|---|---|---|---|",
    ]
    for name, runs in r2["by_arm"].items():
        s = {k: band_pct([r.summary(WINDOW)[k] for r in runs]) for k in ("N_lex", "N_sem", "C_sty", "C_sem")}
        lines.append(f"| {name} | {s['N_lex']} | {s['N_sem']} | {s['C_sty']} | {s['C_sem']} |")
    lines += [
        "",
        f"- Mechanism (C_sty, N_lex) = ({r2['mech_point'][0]:.3f}, {r2['mech_point'][1]:.3f}).",
        f"- Joint check vs frozen thresholds: {json.dumps(check['thresholds_met'])}.",
        f"- Outside tested sampling envelope: {check['outside_sampling_envelope']}.",
        "- Contrasts (median diff [95% bootstrap CI]; one-sided permutation p, Holm-corrected):",
    ]
    for k, (d, lo, hi) in check["contrasts_median_and_CI"].items():
        lines.append(f"  - {k}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], p_holm = {check['contrast_p_holm'][k]:.4f} ({'pass' if check['contrasts_pass_holm05'][k] else 'fail'})")
    lines += [
        f"- **Joint manipulation check (all conjuncts): {'PASS' if check['joint_check_pass'] else 'FAIL'}**",
        f"- {check['note']}.",
        "",
        f"## R3 — twins vs the frozen band ({'matching' if SIZED else 'pilot'} horizon prefix)",
        "",
        "| feature | predicted (frozen band prefix) | measured | criterion | pass |",
        "|---|---|---|---|---|",
        f"| monotone_fraction | {pred.monotone_fraction:.3f} | {meas.monotone_fraction:.3f} | >= 0.80 | {ck['monotone']} |",
        f"| curvature_class | {pred.curvature_class} | {meas.curvature_class} | equal | {ck['curvature_class']} |",
        f"| half_full_ratio | {pred.half_full_ratio:.3f} | {meas.half_full_ratio:.3f} | +/- 0.20 | {ck['half_full_ratio']} |",
        f"| floor_separation | {pred.floor_separation:.2f} | {meas.floor_separation:.2f} | >= 1.5 | {ck['floor_separation']} |",
        "",
        f"**Model/measurement point-criteria agreement ({kind_short}): {'YES' if ck['overall'] else 'NO'}**"
        + (" — interval verdicts live in finalgrid_analysis.py output" if FINAL else ""),
        "",
        f"- Confirmatory pairs per mode: {max(1, TWIN_PAIRS - TWIN_PILOT_PAIRS)}; affine overlay scale {r3['affine']['scale']:.4f}, offset {r3['affine']['offset']:.4f}"
        + (" — MISCALIBRATED (scale <= 0), identity overlay used and reported" if r3["affine"]["miscalibrated"] else "") + ".",
        "- Caveat: the table's shape features are point criteria on median curves; per-pair values in divergence_real.csv.",
        "",
        f"## R4 — capability probes ({kind_short})",
        "",
        "| arm | accuracy | Wilson 95% | n |",
        "|---|---|---|---|",
    ]
    for r in r4:
        lines.append(f"| {r['arm']} | {r['accuracy']:.2f} | [{r['wilson_lo']:.2f}, {r['wilson_hi']:.2f}] | {r['n']} |")
    if SIZED:
        lines += [""]
        for r in r4:
            if isinstance(r.get("tost_p_vs_mechanism"), float):
                verdict = "equivalent" if r["tost_p_vs_mechanism"] < 0.05 else "equivalence NOT established"
                lines.append(f"- TOST |mechanism − {r['arm']}| < ±{CAP_TOST_MARGIN}: p = {r['tost_p_vs_mechanism']:.4f} → {verdict}.")
        lines += [""]
    else:
        lines += [
            "",
            "- The pre-registered equivalence margins are NOT assessable at this n;",
            "  accuracies with intervals are reported instead, and the equivalence",
            "  test is deferred to the powered grid (stated, not glossed).",
            "",
        ]
    lines += [
        f"- Selection-layer overhead (mechanism): {band_pct([r.selection_us_per_turn for r in mech])} us/turn vs generation {band_pct([r.generation_us_per_turn for r in mech])} us/turn.",
        "",
    ]
    (OUT / "RESULTS_REAL.md").write_text("\n".join(lines))

    (OUT / "run_meta_real.json").write_text(json.dumps({
        "model": model_name,
        "model_revision": model_revision,
        "software": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "matplotlib", "mlx", "mlx-lm", "transformers", "huggingface-hub")
        },
        "powered": POWERED,
        "master_seed": REAL_MASTER,
        "calibration_seed": CAL_SEED,
        "confirmatory_seed": CONF_SEED,
        "n_turns": N_TURNS, "final_window": WINDOW, "n_candidates": N_CAND,
        "cal_conversations": CAL_CONV, "conf_conversations": CONF_CONV,
        "grid": GRID, "grid_conversations": GRID_CONV,
        "twin_pairs_per_mode": TWIN_PAIRS, "twin_pilot_pairs": TWIN_PILOT_PAIRS,
        "twin_turns": TWIN_TURNS,
        "twin_checkpoints": list(TWIN_CHECKPOINTS), "twin_probes": TWIN_PROBES,
        "probe_batch": PROBE_BATCH, "capability_seeds": len(CAP_SEEDS),
        "tost_margin": CAP_TOST_MARGIN, "smoke": SMOKE,
        "python": platform.python_version(), "platform": platform.platform(),
    }, indent=2))
    log("R5 wrote RESULTS_REAL.md + figures + run_meta_real.json")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    bm = stage_r0()
    r1 = stage_r1(bm)
    r2 = stage_r2(bm, r1["matching"]["matched_temperature"], r1["thresholds"])
    r3 = stage_r3(bm)
    r4 = stage_r4(bm, r1["matching"]["matched_temperature"])
    stage_r5(r1, r2, r3, r4, bm.model_name, bm.revision)
    log(f"DONE in {(time.time() - t0) / 60:.1f} min — twin agreement {'YES' if r3['checks']['overall'] else 'NO'}, joint check {'PASS' if r2['check']['joint_check_pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
