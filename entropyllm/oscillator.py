"""Open-loop Van der Pol oscillator — the drift equation's O_t term.

Instantiates the series' Paper 1 (SCN-LLM) oscillation term in the simplest
honest form: a single Van der Pol unit integrated with fixed-step RK4 at
construction time. OPEN-LOOP BY CONSTRUCTION (plan §2): the trajectory is a
pure function of (config, seed) computed up front; nothing about the agent's
state, selections, or noise can feed back into it — the API provides no such
input. Twins sharing (config, seed) therefore have bit-identical phase, which
is what keeps the C6 noise floor uncontaminated (pytest invariant).

Being open-loop and common-mode across twins, O_t contributes no observer-side
unpredictability and no identity differentiation; its role is temporal texture
(slow within-agent modulation of the style coordinates) and series continuity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OscillatorConfig:
    period_steps: float = 40.0  # steps per cycle (conversation turns)
    mu: float = 0.5             # Van der Pol nonlinearity
    n_steps: int = 4096         # precomputed horizon
    substeps: int = 8           # RK4 substeps per conversation step


class Oscillator:
    """Precomputed VdP trajectory; value(t) in [-1, 1]."""

    def __init__(self, config: OscillatorConfig = OscillatorConfig(), seed: int = 0):
        self.config = config
        rng = np.random.default_rng(seed)
        omega = 2 * np.pi / config.period_steps
        phase0 = rng.uniform(0, 2 * np.pi)
        x, v = np.cos(phase0), -omega * np.sin(phase0)
        dt = 1.0 / config.substeps
        traj = np.empty(config.n_steps)

        def acc(x_: float, v_: float) -> float:
            return config.mu * (1 - x_ * x_) * v_ - omega * omega * x_

        for i in range(config.n_steps):
            traj[i] = x
            for _ in range(config.substeps):
                k1x, k1v = v, acc(x, v)
                k2x, k2v = v + dt / 2 * k1v, acc(x + dt / 2 * k1x, v + dt / 2 * k1v)
                k3x, k3v = v + dt / 2 * k2v, acc(x + dt / 2 * k2x, v + dt / 2 * k2v)
                k4x, k4v = v + dt * k3v, acc(x + dt * k3x, v + dt * k3v)
                x += dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
                v += dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        amp = float(np.max(np.abs(traj))) or 1.0
        self._traj = traj / amp

    def value(self, step: int) -> float:
        return float(self._traj[step % self.config.n_steps])
