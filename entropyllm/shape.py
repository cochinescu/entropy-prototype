"""Dimensionless shape features for the C6 model-vs-measurement comparison.

These are the plan §2 pre-registered features — computable from raw divergence
curves WITHOUT fitting anything to LLM data, and offset-invariant where the
plan requires it:

- monotone_fraction: fraction of non-negative increments of the smoothed curve;
- half_full_ratio: (d(T/2) - d(0)) / (d(T) - d(0)) — BASELINE-SUBTRACTED
  (horizon-0-referenced), so a measurement floor cannot move it;
- curvature_class from that ratio: saturating (> 0.55) / linear / accelerating (< 0.45);
- floor_separation: median different-history final divergence over median
  same-history final divergence (the discriminating feature: a memoryless or
  static-persona process has no history effect, so its factor ~ 1).

`agreement()` applies the provisional thresholds from PROTOCOL.md and returns
per-feature pass/fail plus the overall verdict — the RESULTS.md YES/NO line
(the ECO/CPO-DAG "model/measurement agreement" pattern).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


def _smooth(curve: np.ndarray, w: int = 5) -> np.ndarray:
    if len(curve) < w:
        return curve.astype(float)
    kernel = np.ones(w) / w
    return np.convolve(curve, kernel, mode="valid")


def monotone_fraction(curve: np.ndarray, rel_tol: float = 0.02) -> float:
    """Fraction of increments of the smoothed curve that are non-decreasing up
    to a tolerance of rel_tol x curve range — at a saturated plateau the
    increments are noise-signed, and 'monotone rise to saturation' should not
    fail on plateau wobble."""
    s = _smooth(np.asarray(curve, dtype=float))
    inc = np.diff(s)
    if not len(inc):
        return 1.0
    tol = rel_tol * float(s.max() - s.min())
    return float(np.mean(inc >= -tol))


def half_full_ratio(curve: np.ndarray) -> float:
    """Baseline-subtracted d(T/2)/d(T); offset-invariant by construction."""
    c = np.asarray(curve, dtype=float) - float(curve[0])
    full = c[-1]
    if full <= 0:
        return float("nan")
    return float(c[len(c) // 2] / full)


def curvature_class(curve: np.ndarray) -> str:
    r = half_full_ratio(curve)
    if np.isnan(r):
        return "flat"
    if r > 0.55:
        return "saturating"
    if r < 0.45:
        return "accelerating"
    return "linear"


def floor_separation(diff_final: np.ndarray, same_final: np.ndarray) -> float:
    """median(different-history finals) / median(same-history finals)."""
    same = float(np.median(same_final))
    if same <= 0:
        return float("inf")
    return float(np.median(diff_final)) / same


@dataclass(frozen=True)
class ShapeFeatures:
    monotone_fraction: float
    half_full_ratio: float
    curvature_class: str
    floor_separation: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_features(median_diff_curve: np.ndarray, diff_finals: np.ndarray, same_finals: np.ndarray) -> ShapeFeatures:
    return ShapeFeatures(
        monotone_fraction=monotone_fraction(median_diff_curve),
        half_full_ratio=half_full_ratio(median_diff_curve),
        curvature_class=curvature_class(median_diff_curve),
        floor_separation=floor_separation(diff_finals, same_finals),
    )


# Provisional thresholds — PROTOCOL.md items, frozen before the real-model grid.
MONOTONE_MIN = 0.80
# The measured divergence is a BOUNDED stylometric-profile distance — a
# compressive transform of the state distance — so measured curves saturate
# slightly earlier than state-space curves and the measured ratio runs high.
# The validation tolerance accounts for that compression; the real-grid width
# must still be chosen so a generic-memory / flat-curve process (ratio ~ 1.0)
# fails it (PROTOCOL.md discriminating-power rule).
RATIO_TOLERANCE = 0.20
FLOOR_FACTOR_MIN = 1.5


def agreement(predicted: ShapeFeatures, measured: ShapeFeatures) -> dict:
    """Per-feature pass/fail against the pre-registered criteria."""
    checks = {
        "monotone": measured.monotone_fraction >= MONOTONE_MIN,
        "curvature_class": measured.curvature_class == predicted.curvature_class,
        "half_full_ratio": (
            not np.isnan(measured.half_full_ratio)
            and abs(measured.half_full_ratio - predicted.half_full_ratio) <= RATIO_TOLERANCE
        ),
        "floor_separation": measured.floor_separation >= FLOOR_FACTOR_MIN,
    }
    checks["overall"] = all(checks.values())
    return checks
