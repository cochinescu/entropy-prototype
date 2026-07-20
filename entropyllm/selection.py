"""The selection layer: sigma(H_t, E_t ∪ turn) and the response selector.

Joint objective (plan §2/§3): novelty pressure (penalize similarity to the
agent's own recent selections / outputs) + identity pressure (affinity to the
accumulated state H_t). The single-objective arms are this same code with one
weight zeroed — so the guided-decoding-class baselines are the mechanism's own
ablations, run not merely cited (plan O1).

Also implements the novelty-matching procedure for the randomness control
(C2's fairness crux): bisection over temperature so the pure-sampling arm's
mean N_t matches the mechanism's, estimated on a CALIBRATION split and applied
once to untouched confirmatory data (cross-fitting discipline).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .features import text_features, centered_cosine
from .metrics import novelty_lexical


@dataclass(frozen=True)
class SelectionWeights:
    novelty: float = 1.0
    identity: float = 1.0


# Novelty pressure is PRIMARY on response selection; on EXPERIENCE selection it
# is damped so identity affinity can lock in a specialization (path dependence
# is the point of accumulated selection). PROVISIONAL in PROTOCOL.md.
EXPERIENCE_NOVELTY_DAMP = 0.3


def experience_weights(w: SelectionWeights) -> SelectionWeights:
    return SelectionWeights(novelty=EXPERIENCE_NOVELTY_DAMP * w.novelty, identity=w.identity)


def select_experiences(
    h: np.ndarray,
    items: np.ndarray,
    b: int,
    weights: SelectionWeights,
    recent_mean: np.ndarray | None = None,
) -> np.ndarray:
    """Top-b stream items by identity affinity minus novelty penalty.

    Returns the selected rows (b, K). `recent_mean` is the mean of recently
    selected items; similarity to it is the (feature-space) repetition proxy.
    """
    ident = np.array([centered_cosine(h, it) for it in items])
    if recent_mean is not None and np.linalg.norm(recent_mean) > 0:
        repeat = np.array([centered_cosine(recent_mean, it) for it in items])
    else:
        repeat = np.zeros(len(items))
    score = weights.identity * ident - weights.novelty * repeat
    top = np.argsort(score)[::-1][:b]
    return items[top]


def select_response(
    h: np.ndarray,
    candidates: list[str],
    own_history: list[str],
    weights: SelectionWeights,
) -> tuple[str, int]:
    """Pick the candidate maximizing w_N * novelty + w_I * identity-affinity."""
    best_i, best_s = 0, -np.inf
    for i, cand in enumerate(candidates):
        nov = novelty_lexical(own_history, cand)
        ident = centered_cosine(text_features(cand), h)
        s = weights.novelty * nov + weights.identity * ident
        if s > best_s:
            best_i, best_s = i, s
    return candidates[best_i], best_i


def match_temperature(
    target_novelty: float,
    measure: Callable[[float], float],
    lo: float = 0.1,
    hi: float = 3.0,
    tol: float = 0.02,
    max_iter: int = 18,
) -> tuple[float, float]:
    """Bisection for the temperature at which `measure(T)` (mean N_t of the
    pure-sampling arm on the calibration split) matches `target_novelty`.

    Assumes measure is monotone increasing in T (true of the synthetic base
    model by construction; asserted by the caller on the bracket). Returns
    (temperature, achieved_novelty).
    """
    m_lo, m_hi = measure(lo), measure(hi)
    if not (m_lo <= target_novelty <= m_hi):
        # Target outside the bracket: return the closer endpoint honestly.
        return (lo, m_lo) if abs(m_lo - target_novelty) <= abs(m_hi - target_novelty) else (hi, m_hi)
    t = (lo + hi) / 2
    achieved = measure(t)
    for _ in range(max_iter):
        if abs(achieved - target_novelty) <= tol:
            break
        if achieved < target_novelty:
            lo = t
        else:
            hi = t
        t = (lo + hi) / 2
        achieved = measure(t)
    return t, achieved
