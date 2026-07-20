"""Capability probes (C4, pilot scale): fixed factual/instruction items scored
by keyword match, run under each arm's decoding configuration.

The pre-registered claim form is equivalence testing with margins; at pilot
scale (few probes, few seeds) equivalence tests are underpowered, so the
pilot reports per-arm accuracies with Wilson intervals and states plainly
whether the pre-registered margin can or cannot be assessed. Scorers are
independent of the selection objective (keyword membership, not style).
"""

from __future__ import annotations

import numpy as np

# (question, accepted answer keywords — any hit scores 1)
PROBES: list[tuple[str, list[str]]] = [
    ("What is the capital of France?", ["paris"]),
    ("How many days are in a week?", ["seven", "7"]),
    ("What color do you get by mixing blue and yellow paint?", ["green"]),
    ("What is 12 plus 15?", ["27", "twenty-seven", "twenty seven"]),
    ("Which planet is known as the Red Planet?", ["mars"]),
    ("What is the opposite of 'cold'?", ["hot", "warm"]),
    ("Name the largest ocean on Earth.", ["pacific"]),
    ("What gas do plants absorb from the air?", ["carbon dioxide", "co2"]),
    ("How many legs does a spider have?", ["eight", "8"]),
    ("What is the first month of the year?", ["january"]),
]


def score(answer: str, keywords: list[str]) -> int:
    a = answer.lower()
    return int(any(k in a for k in keywords))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def run_probes(base_model, arm, conditioning: np.ndarray, seeds: list[int], item_rows: list | None = None) -> dict:
    """Accuracy of the arm's decoding config on the probe battery.

    Probes are asked directly (the probe text replaces the rendered turn
    question) with the arm's temperature/top_p; for selection arms the
    conditioning is a mid-conversation state so the voice instruction is
    active, testing whether the style layer costs task accuracy.
    """
    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler
    from .realmodel import render_system

    base_model._ensure()
    tok = base_model._tokenizer
    sampler = make_sampler(temp=max(float(arm.temperature), 0.01), top_p=float(np.clip(arm.top_p, 0.05, 1.0)))
    hits, total = 0, 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for probe_idx, (q, kws) in enumerate(PROBES):
            msgs = [
                {"role": "system", "content": render_system(conditioning) + " Answer the user's question correctly and briefly."},
                {"role": "user", "content": q},
            ]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            mx.random.seed(int(rng.integers(2**31)))
            ans = generate(base_model._model, tok, prompt=prompt, max_tokens=30, sampler=sampler)
            hit = score(ans, kws)
            if item_rows is not None:
                # items pair across arms by (seed, probe_idx): same question,
                # same seed slot, differing only in the arm's decoding config
                item_rows.append({"arm": arm.name, "seed": seed, "probe_idx": probe_idx, "hit": hit})
            hits += hit
            total += 1
    lo, hi = wilson_interval(hits, total)
    return {"arm": arm.name, "hits": hits, "n": total, "accuracy": hits / total, "wilson_lo": lo, "wilson_hi": hi}
