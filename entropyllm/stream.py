"""Ambient stream simulator — the oversized experience source E_t.

Each step emits m candidate experience items as feature vectors in R^K, drawn
from a fixed "world" of topic clusters (shared across all agents so different
stream seeds sample different item sequences from the SAME world). The
attention budget b is strictly smaller than m — enforced at construction —
which is what makes selection non-trivial and identity path-dependent
("identity as accumulated selection from an oversized input stream", plan §2).

The stream is a SIMULATOR, not the world (honesty boundary §3); its content
model and the b-sensitivity range are pre-registration items in PROTOCOL.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import K, STYLE_DIM, TOPIC_DIM

_WORLD_SEED = 12345  # fixed world: cluster centers shared by every agent/stream


def topic_style_centers(n_topics: int = TOPIC_DIM) -> np.ndarray:
    """Per-topic style-center matrix (n_topics, STYLE_DIM), fixed world-wide."""
    rng = np.random.default_rng(_WORLD_SEED)
    return rng.uniform(0.2, 0.8, size=(n_topics, STYLE_DIM))


@dataclass(frozen=True)
class StreamConfig:
    m: int = 12               # items per step (the oversized stream)
    b: int = 3                # attention budget
    style_noise: float = 0.08
    topic_concentration: float = 8.0  # Dirichlet peakedness around the item's topic

    def __post_init__(self) -> None:
        if not self.b < self.m:
            raise ValueError(
                f"stream-budget invariant violated: need b < m, got b={self.b}, m={self.m}"
            )


class AmbientStream:
    """Seeded generator of per-step item batches, shape (m, K)."""

    def __init__(self, config: StreamConfig = StreamConfig(), seed: int = 0):
        self.config = config
        self._rng = np.random.default_rng(seed)
        self._centers = topic_style_centers()

    def step(self) -> np.ndarray:
        cfg = self.config
        items = np.empty((cfg.m, K))
        for i in range(cfg.m):
            topic = int(self._rng.integers(TOPIC_DIM))
            alpha = np.ones(TOPIC_DIM)
            alpha[topic] = cfg.topic_concentration
            topic_vec = self._rng.dirichlet(alpha)
            style = np.clip(
                self._centers[topic] + self._rng.normal(0, cfg.style_noise, STYLE_DIM),
                0.0,
                1.0,
            )
            items[i, :STYLE_DIM] = style
            items[i, STYLE_DIM:] = topic_vec
        return items
