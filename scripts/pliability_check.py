"""Renderer-level manipulation check (the powered grid's gate).

The pilot's principal finding was a transmission failure: the hidden state's
footprint did not reach the measured surface through the 0.5B model and
renderer v1. Before any powered grid may run, this check verifies DIRECTLY,
channel by channel, that moving H moves the surfaces the instruments read
(paper §7: "verified by a manipulation check on the renderer itself before
the grid is run"). It also selects the base model.

Channels (n generations per cell, fixed neutral user question so only the
system prompt varies):
  LENGTH  style[0] in {0.1, 0.5, 0.9}  -> measured mean sentence length.
          PASS: high-vs-low gap >= 2 words AND bootstrap CI of the gap > 0.
  GROUPS  for target groups {0 determiners, 3 copulas, 4 intensifiers}:
          style one-hot-ish on g vs neutral -> measured rate of group g.
          PASS per g: targeted-minus-neutral bootstrap CI > 0. Channel
          passes if >= 2 of 3 groups pass.
  TOPIC   dominant topic t (one-hot-ish) for all 6 topics -> fraction of
          generations whose measured topic argmax == t. Measured AS THE
          PIPELINE TRANSMITS IT: the user question is produced by
          render_user from the same conditioning (the question renderer is
          the topic channel's main carrier in the actual instrument chain),
          with the system prompt reinforcing. PASS: mean accuracy >= 0.8.

Verdict per model; the powered grid uses the smallest model passing ALL
channels. Results: results_real/pliability.csv + pliability.json.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from entropyllm.features import (  # noqa: E402
    K,
    STYLE_DIM,
    TOPIC_DIM,
    sentences,
    style_vector,
    topic_vector,
)
from entropyllm.realmodel import configure_real_topics, render_system, render_user  # noqa: E402

MODELS = [
    "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
    "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
]
N_PER_CELL = 24
MAX_TOKENS = 60
SEED = 20260713
USER_QUESTION = "Tell me what's on your mind today."
TARGET_GROUPS = [0, 3, 4]
OUT = ROOT / "results_real"


def _conditioning(style0: float | None = None, group: int | None = None, topic: int | None = None) -> np.ndarray:
    c = np.full(K, 0.5)
    c[STYLE_DIM:] = 1.0 / TOPIC_DIM
    if style0 is not None:
        c[0] = style0
    if group is not None:
        c[:STYLE_DIM] = 0.2
        c[group] = 0.95
    if topic is not None:
        c[STYLE_DIM:] = 0.04
        c[STYLE_DIM + topic] = 0.8
    return c


def _generate_batch(model, tok, conditioning: np.ndarray, n: int, seed: int, pipeline_question: bool = False) -> list[str]:
    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    user = (
        render_user(conditioning, np.random.default_rng(seed))
        if pipeline_question
        else USER_QUESTION
    )
    msgs = [
        {"role": "system", "content": render_system(conditioning)},
        {"role": "user", "content": user},
    ]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    sampler = make_sampler(temp=1.0, top_p=0.95)
    out = []
    rng = np.random.default_rng(seed)
    for _ in range(n):
        mx.random.seed(int(rng.integers(2**31)))
        out.append(generate(model, tok, prompt=prompt, max_tokens=MAX_TOKENS, sampler=sampler).strip().lower())
    return out


def _mean_sentence_len(text: str) -> float:
    ss = sentences(text)
    return float(np.mean([len(s) for s in ss])) if ss else 0.0


def _boot_ci_diff(a: list[float], b: list[float], seed: int, n: int = 4000) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    a, b = np.array(a), np.array(b)
    diffs = [np.mean(rng.choice(a, len(a))) - np.mean(rng.choice(b, len(b))) for _ in range(n)]
    return float(np.mean(a) - np.mean(b)), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def check_model(name: str, rows: list[dict]) -> dict:
    from mlx_lm import load

    print(f"[{time.strftime('%H:%M:%S')}] loading {name}", flush=True)
    model, tok = load(name)
    verdict: dict = {"model": name}

    # LENGTH
    lens = {}
    for s0 in (0.1, 0.5, 0.9):
        batch = _generate_batch(model, tok, _conditioning(style0=s0), N_PER_CELL, SEED + int(s0 * 10))
        lens[s0] = [_mean_sentence_len(t) for t in batch]
        rows.append({"model": name, "channel": "length", "cell": f"style0={s0}",
                     "value": f"{np.mean(lens[s0]):.2f}", "n": N_PER_CELL})
    gap, lo, hi = _boot_ci_diff(lens[0.9], lens[0.1], SEED)
    verdict["length"] = {"gap_words": gap, "ci": [lo, hi], "pass": bool(gap >= 2.0 and lo > 0)}
    print(f"  length: gap {gap:.2f} [{lo:.2f}, {hi:.2f}] -> {verdict['length']['pass']}", flush=True)

    # GROUPS
    neutral = _generate_batch(model, tok, _conditioning(), N_PER_CELL, SEED + 100)
    group_pass = 0
    verdict["groups"] = {}
    for g in TARGET_GROUPS:
        batch = _generate_batch(model, tok, _conditioning(group=g), N_PER_CELL, SEED + 200 + g)
        targeted = [float(style_vector(t)[g]) for t in batch]
        base = [float(style_vector(t)[g]) for t in neutral]
        d, lo, hi = _boot_ci_diff(targeted, base, SEED + g)
        ok = bool(lo > 0)
        group_pass += ok
        verdict["groups"][f"g{g}"] = {"diff": d, "ci": [lo, hi], "pass": ok}
        rows.append({"model": name, "channel": "group", "cell": f"g={g}",
                     "value": f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]", "n": N_PER_CELL})
        print(f"  group {g}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] -> {ok}", flush=True)
    verdict["groups"]["pass"] = bool(group_pass >= 2)

    # TOPIC
    accs = []
    for t in range(TOPIC_DIM):
        batch = _generate_batch(model, tok, _conditioning(topic=t), N_PER_CELL, SEED + 300 + t, pipeline_question=True)
        acc = float(np.mean([int(topic_vector(x).argmax() == t and topic_vector(x).sum() > 0) for x in batch]))
        accs.append(acc)
        rows.append({"model": name, "channel": "topic", "cell": f"t={t}", "value": f"{acc:.2f}", "n": N_PER_CELL})
    verdict["topic"] = {"per_topic_accuracy": accs, "mean": float(np.mean(accs)), "pass": bool(np.mean(accs) >= 0.8)}
    print(f"  topic: mean argmax accuracy {np.mean(accs):.2f} {['%.2f' % a for a in accs]} -> {verdict['topic']['pass']}", flush=True)

    verdict["all_pass"] = bool(verdict["length"]["pass"] and verdict["groups"]["pass"] and verdict["topic"]["pass"])
    return verdict


def main() -> None:
    configure_real_topics()
    OUT.mkdir(exist_ok=True)
    rows: list[dict] = []
    verdicts = [check_model(m, rows) for m in MODELS]
    with (OUT / "pliability.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "pliability.json").write_text(json.dumps(verdicts, indent=2))
    chosen = next((v["model"] for v in verdicts if v["all_pass"]), None)
    print(f"\nCHOSEN MODEL: {chosen or 'NONE PASSED — escalate (larger model or renderer v3)'}", flush=True)


if __name__ == "__main__":
    main()
