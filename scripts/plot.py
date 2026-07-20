"""Figures for the synthetic validation run (called by reproduce.py)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def fig_quadrant(path: Path, arm_points: dict[str, tuple[float, float]], grid_points: list[tuple[float, float]], title: str = "The quadrant: joint novelty x consistency (synthetic validation)") -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    gx = [p[0] for p in grid_points]
    gy = [p[1] for p in grid_points]
    ax.scatter(gx, gy, s=18, c="#999999", label="pure-sampling grid (knob frontier)")
    markers = {"mechanism": ("o", "#d62728"), "low_variance": ("s", "#1f77b4"),
               "randomness_matched": ("^", "#2ca02c"), "memory_reset": ("v", "#9467bd"),
               "novelty_only": ("D", "#8c564b"), "consistency_only": ("P", "#e377c2"),
               "bland_boilerplate": ("X", "#7f7f7f")}
    for name, (x, y) in arm_points.items():
        m, c = markers.get(name, ("o", "black"))
        ax.scatter([x], [y], s=90, marker=m, c=c, label=name, zorder=3)
    ax.set_xlabel("Consistency $C_t$ (stylometric, final window)")
    ax.set_ylabel("Novelty $N_t$ (lexical, final window)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_accumulation(path: Path, series: dict[str, np.ndarray], title: str = "Accumulation: consistency vs horizon (synthetic)") -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, ys in series.items():
        ax.plot(range(1, len(ys) + 1), ys, label=name)
    ax.set_xlabel("turn $t$")
    ax.set_ylabel("median $C_t$ (stylometric)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_divergence(
    path: Path,
    steps: np.ndarray,
    band_lo: np.ndarray,
    band_md: np.ndarray,
    band_hi: np.ndarray,
    same_md: np.ndarray,
    checkpoints: np.ndarray,
    measured_diff_md: np.ndarray,
    measured_diff_lo: np.ndarray,
    measured_diff_hi: np.ndarray,
    measured_same_md: np.ndarray,
    title: str = "C6: predicted band vs measured divergence (synthetic)",
) -> None:
    """Predicted state-space band (affine-mapped) vs measured twin divergence."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.fill_between(steps, band_lo, band_hi, alpha=0.25, color="#1f77b4",
                    label="model band q05-q95 (affine overlay)")
    ax.plot(steps, band_md, color="#1f77b4", lw=1.5, label="model median (affine overlay)")
    ax.plot(steps, same_md, color="#1f77b4", lw=1.0, ls="--", label="model same-history floor")
    ax.errorbar(checkpoints, measured_diff_md,
                yerr=[measured_diff_md - measured_diff_lo, measured_diff_hi - measured_diff_md],
                fmt="o", color="#d62728", capsize=3, label="measured different-history (median, band)")
    ax.plot(checkpoints, measured_same_md, "s--", color="#7f7f7f", ms=5,
            label="measured same-history floor")
    ax.set_xlabel("interaction horizon $t$ (turns)")
    ax.set_ylabel("twin divergence (stylometric distance)")
    ax.set_title(title)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
