"""Persistent identity state H_t and the drift equation.

H_{t+1} = clip( (1-lam) * H_t + lam * mean(selected) + gain * O_t * U + noise, 0, 1 )

- H_t lives in [0,1]^K, the same space as stream-item and text features, so the
  state IS an accumulated (exponentially weighted) summary of the agent's own
  selections — the path-dependence C3/C6 measure.
- `drift_step` is a pure function shared verbatim by the live pipeline and the
  LLM-free state-space simulator (statespace.py): the pre-registered C6 band is
  produced by the SAME update rule the mechanism runs, with synthetic inputs.
- The oscillation pattern U touches only the style coordinates (temporal
  texture), never the topic coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import K, STYLE_DIM
from .oscillator import Oscillator, OscillatorConfig


@dataclass(frozen=True)
class DriftConfig:
    lam: float = 0.08          # selection-experience learning rate (time constant
    #                             ~1/λ turns: slow enough that divergence is still
    #                             accumulating at mid-horizon — the saturating
    #                             curve C6 predicts — instead of plateauing early)
    osc_gain: float = 0.05     # O_t coupling into style dims
    noise_scale: float = 0.002  # eps_t scale — small vs the history signal, so the
    #                             same-history noise floor stays below the
    #                             different-history divergence (C6's separation;
    #                             PROVISIONAL in PROTOCOL.md)


# Oscillation modulates style dims only, alternating sign; unit L2 norm.
_U = np.zeros(K)
_U[:STYLE_DIM] = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
_U /= np.linalg.norm(_U)


def drift_step(
    h: np.ndarray,
    selected_mean: np.ndarray,
    o_t: float,
    eps: np.ndarray,
    cfg: DriftConfig,
) -> np.ndarray:
    """One drift update; pure and deterministic in its inputs."""
    nxt = (1 - cfg.lam) * h + cfg.lam * selected_mean + cfg.osc_gain * o_t * _U + eps
    return np.clip(nxt, 0.0, 1.0)


def neutral_h0() -> np.ndarray:
    return np.full(K, 0.5)


class IdentityState:
    """Stateful wrapper: owns H, the open-loop oscillator, and the eps RNG.

    `noise_seed` is the ONLY between-twin difference in the same-history
    condition; the oscillator seed is shared so twin phases are identical.
    """

    def __init__(
        self,
        drift: DriftConfig = DriftConfig(),
        osc_config: OscillatorConfig = OscillatorConfig(),
        osc_seed: int = 0,
        noise_seed: int = 0,
        h0: np.ndarray | None = None,
    ):
        self.drift_config = drift
        self.oscillator = Oscillator(osc_config, seed=osc_seed)
        self._noise_rng = np.random.default_rng(noise_seed)
        self._h0 = neutral_h0() if h0 is None else h0.copy()
        self.h = self._h0.copy()
        self.t = 0

    def update(self, selected_mean: np.ndarray) -> np.ndarray:
        eps = self._noise_rng.normal(0, self.drift_config.noise_scale, K)
        self.h = drift_step(self.h, selected_mean, self.oscillator.value(self.t), eps, self.drift_config)
        self.t += 1
        return self.h

    def reset(self) -> None:
        """Memory ablation: return to H_0 (the memory-reset arm)."""
        self.h = self._h0.copy()
