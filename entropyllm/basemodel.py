"""Base-model interface + the synthetic stand-in.

`BaseModel.candidates()` is the seam where a real open-weight model plugs in
later (W2/W3 of the plan's build schedule): given a conditioning vector in the
shared feature space and decoding params (temperature, top_p), return n
candidate utterances. All arms share ONE base model instance — the plan's
matched-base-model identification.

`SyntheticBaseModel` emulates an LLM's candidate distribution so the pipeline,
metrics, arms, and twin machinery can be validated end-to-end on one machine
with no weights. It reproduces the two failure modes the paper targets:
- temperature -> 0: near-deterministic, repetitive output (bland degeneration);
- temperature high: word/topic choice decouples from the conditioning
  (incoherent variation).
Numbers measured against it are PIPELINE VALIDATION, not paper results
(results/RESULTS.md carries the banner).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .features import (
    STYLE_DIM,
    TOPIC_DIM,
    TOPIC_WORDS,
    WORDS_PER_TOPIC,
    FUNCTION_WORD_GROUPS,
)


class BaseModel(Protocol):
    def candidates(
        self,
        conditioning: np.ndarray,
        n: int,
        temperature: float,
        top_p: float,
        rng: np.random.Generator,
    ) -> list[str]: ...


def _tempered(p: np.ndarray, temperature: float) -> np.ndarray:
    q = np.power(np.maximum(p, 1e-9), 1.0 / max(temperature, 0.05))
    return q / q.sum()


def _top_p(p: np.ndarray, top_p: float) -> np.ndarray:
    order = np.argsort(p)[::-1]
    keep = np.zeros_like(p, dtype=bool)
    acc = 0.0
    for i in order:
        keep[i] = True
        acc += p[i]
        if acc >= top_p:
            break
    q = np.where(keep, p, 0.0)
    return q / q.sum()


class SyntheticBaseModel:
    """Seeded synthetic candidate generator over the shared vocabulary."""

    def candidates(
        self,
        conditioning: np.ndarray,
        n: int,
        temperature: float,
        top_p: float,
        rng: np.random.Generator,
    ) -> list[str]:
        style = np.clip(conditioning[:STYLE_DIM], 0.0, 1.0)
        topic_w = np.maximum(conditioning[STYLE_DIM : STYLE_DIM + TOPIC_DIM], 1e-9)
        topic_p = _top_p(_tempered(topic_w / topic_w.sum(), temperature), top_p)

        # Style surface derived from the conditioning's style coordinates.
        # group_p is sharpened (style^2) so per-dim style differences reach the
        # function-word GROUP rates — the stylometric surface the metrics read.
        fw_rate = 0.2 + 0.4 * float(style.mean())
        mean_len = 4.0 + 12.0 * float(style[0])
        group_p = np.maximum(style, 1e-9) ** 2
        group_p = group_p / group_p.sum()
        # Word-index spread: low temperature -> same few words (repetition).
        word_geo_p = float(np.clip(1.0 / (1.0 + 2.0 * temperature), 0.05, 0.95))

        out: list[str] = []
        for _ in range(n):
            n_sent = 1 + int(rng.poisson(1.0))
            sents = []
            for _ in range(n_sent):
                length = max(3, int(round(rng.normal(mean_len, 0.5 + 2.0 * temperature))))
                words = []
                for _ in range(length):
                    if rng.random() < fw_rate:
                        g = int(rng.choice(STYLE_DIM, p=group_p))
                        words.append(FUNCTION_WORD_GROUPS[g][int(rng.integers(5))])
                    else:
                        t = int(rng.choice(TOPIC_DIM, p=topic_p))
                        idx = int(rng.geometric(word_geo_p) - 1) % WORDS_PER_TOPIC
                        words.append(TOPIC_WORDS[t][idx])
                sents.append(" ".join(words))
            out.append(". ".join(sents) + ".")
        return out
