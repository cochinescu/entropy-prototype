"""LLM-free state-space simulator — the C6 predicted divergence band.

Simulates ONLY the drift model (state.drift_step — the same pure function the
live pipeline runs) with synthetic feature-space inputs for both the ambient
stream and the conversation turns: no base model, no text, no LLM traces
anywhere (plan §2: "the simulation is entirely LLM-free"). Its output —
results/model_predictions.csv plus the predicted dimensionless shape features —
is generated and FROZEN before any base-model run; reproduce.py enforces the
order and records the file hash.

Twin conditions:
- different_history: same H_0, same oscillator phase, different stream/prompt
  sequences AND different eps;
- same_history (noise floor): identical stream/prompt sequences, ONLY eps
  differs — measured under the same wrapper dynamics as the text-generating twins.

Divergence d(t) = ||H_A - H_B||_2. The band is quantiles over seeded pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import K
from .pipeline import make_script
from .selection import SelectionWeights, experience_weights, select_experiences
from .state import DriftConfig, drift_step, neutral_h0
from .oscillator import Oscillator, OscillatorConfig
from .stream import AmbientStream, StreamConfig


@dataclass(frozen=True)
class ModelConfig:
    n_steps: int = 40
    n_pairs: int = 48
    drift: DriftConfig = DriftConfig()
    stream: StreamConfig = StreamConfig()
    weights: SelectionWeights = SelectionWeights()


def _simulate_agent(
    cfg: ModelConfig,
    stream_seed: int,
    script_seed: int,
    noise_seed: int,
    osc: Oscillator,
) -> np.ndarray:
    """H trajectory (n_steps+1, K), index 0 = H_0."""
    h = neutral_h0()
    traj = np.empty((cfg.n_steps + 1, K))
    traj[0] = h
    stream = AmbientStream(cfg.stream, seed=stream_seed)
    script = make_script(script_seed, cfg.n_steps)
    noise = np.random.default_rng(noise_seed)
    recent = np.zeros(K)
    for t in range(cfg.n_steps):
        pool = np.vstack([stream.step(), script[t][None, :]])
        selected = select_experiences(h, pool, cfg.stream.b, experience_weights(cfg.weights), recent)
        sel_mean = selected.mean(axis=0)
        recent = sel_mean if not recent.any() else 0.7 * recent + 0.3 * sel_mean
        eps = noise.normal(0, cfg.drift.noise_scale, K)
        h = drift_step(h, selected.mean(axis=0), osc.value(t), eps, cfg.drift)
        traj[t + 1] = h
    return traj


def simulate_pair(cfg: ModelConfig, mode: str, pair_seed: int) -> np.ndarray:
    """Divergence curve d(t), length n_steps+1, d(0)=0 by construction."""
    osc = Oscillator(OscillatorConfig(), seed=pair_seed)  # SHARED phase (open-loop)
    base = 1_000_003 * (pair_seed + 1)
    if mode == "different_history":
        a = _simulate_agent(cfg, base + 1, base + 2, base + 3, osc)
        b = _simulate_agent(cfg, base + 4, base + 5, base + 6, osc)
    elif mode == "same_history":
        a = _simulate_agent(cfg, base + 1, base + 2, base + 3, osc)
        b = _simulate_agent(cfg, base + 1, base + 2, base + 7, osc)  # only eps differs
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return np.linalg.norm(a - b, axis=1)


def divergence_band(cfg: ModelConfig = ModelConfig(), master_seed: int = 0) -> dict:
    """Monte Carlo band per mode: q05/q50/q95 at each step; deterministic in
    (cfg, master_seed)."""
    out: dict = {"config": cfg, "modes": {}}
    for mode in ("different_history", "same_history"):
        curves = np.array(
            [simulate_pair(cfg, mode, master_seed * 10_007 + i) for i in range(cfg.n_pairs)]
        )
        out["modes"][mode] = {
            "curves": curves,
            "q05": np.quantile(curves, 0.05, axis=0),
            "q50": np.quantile(curves, 0.50, axis=0),
            "q95": np.quantile(curves, 0.95, axis=0),
        }
    return out
