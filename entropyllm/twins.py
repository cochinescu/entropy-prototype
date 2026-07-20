"""Twin-divergence experiment on the scripted-turn pipeline (C6 measurement).

Two agents identical at t=0: same base model (one shared instance), same code,
same H_0, same open-loop oscillator seed (identical phase — pytest invariant).
Conditions (plan §4):
- different_history: different scripts, streams, generation and state noise;
- same_history (noise floor): identical scripts, streams, and generation
  seeds; ONLY the state-noise seed differs. Neither condition passes prior
  dialogue to the base model. Both retain the same wrapper feedback: state
  changes candidate conditioning, and selected outputs affect later selection.
  A fixed-candidate diagnostic remains a PROTOCOL.md item.

Divergence at each checkpoint = mean over shared probe prompts of the
stylometric-profile L1 distance between the two agents' PROBE VOICE PROFILES
(primary; topic-cosine distance is the secondary robustness row). The probe
voice profile is the mean stylometric profile over a batch of candidates
generated from the agent's conditioning at the probe — a low-variance
estimator of the agent's conditional voice. A single selected response would
be a near-binary chaotic estimator: the generator consumes randomness in a
data-dependent way, so any nonzero state difference can desynchronize the RNG
streams and produce large text differences, swamping the floor-separation
contrast. Batch-mean profiles track ||H_A - H_B|| instead. The probe RNG is
seeded identically for both agents; probes are not appended to either history.
PROVISIONAL protocol items: batch size, estimator choice (PROTOCOL.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .arms import MECHANISM
from .basemodel import BaseModel
from .features import K, STYLE_DIM, TOPIC_DIM, stylometric_profile, topic_vector, cosine
from .pipeline import make_script
from .selection import SelectionWeights, experience_weights, select_experiences, select_response
from .state import IdentityState
from .stream import AmbientStream, StreamConfig

PROBE_SEED = 999
N_PROBES = 6
N_PROBE_CANDIDATES = 64   # voice-profile batch size (PROVISIONAL, PROTOCOL.md)
PROBE_H_WEIGHT = 1.0      # probes condition on the agent's state ALONE: the probe
#                           asks the agent about its own current dominant interest,
#                           so developed differences (topic attention, voice) carry
#                           the divergence signal. Pilot revision 2 — the earlier
#                           0.75 H / 0.25 probe mix let the probe question pin the
#                           topic channel and mute d_sem (PROVISIONAL, PROTOCOL.md).
CHECKPOINTS = (0, 5, 10, 15, 20, 25, 30, 35, 40)


def make_probes(n: int = N_PROBES) -> np.ndarray:
    rng = np.random.default_rng(PROBE_SEED)
    probes = np.empty((n, K))
    for i in range(n):
        topic = int(rng.integers(TOPIC_DIM))
        alpha = np.ones(TOPIC_DIM)
        alpha[topic] = 10.0
        probes[i, :STYLE_DIM] = 0.5
        probes[i, STYLE_DIM:] = rng.dirichlet(alpha)
    return probes


@dataclass
class _Agent:
    state: IdentityState
    stream: AmbientStream
    script: np.ndarray
    gen_rng: np.random.Generator
    history: list[str]
    recent_mean: np.ndarray


def _make_agent(pair_seed: int, variant: int, mode: str, n_turns: int, base: int) -> _Agent:
    """variant 0/1 = the two twins; seeds differ per the mode's contract."""
    if mode == "different_history":
        stream_seed = base + 10 + variant
        script_seed = base + 20 + variant
        gen_seed = base + 30 + variant
        noise_seed = base + 40 + variant
    elif mode == "same_history":
        stream_seed = base + 10          # shared
        script_seed = base + 20          # shared
        gen_seed = base + 30             # shared
        noise_seed = base + 40 + variant  # ONLY eps differs
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return _Agent(
        state=IdentityState(osc_seed=pair_seed, noise_seed=noise_seed),  # shared phase
        stream=AmbientStream(StreamConfig(), seed=stream_seed),
        script=make_script(script_seed, n_turns),
        gen_rng=np.random.default_rng(gen_seed),
        history=[],
        recent_mean=np.zeros(K),
    )


def _turn(agent: _Agent, t: int, base_model: BaseModel, weights: SelectionWeights, arm=MECHANISM) -> None:
    prompt = agent.script[t]
    pool = np.vstack([agent.stream.step(), prompt[None, :]])
    selected = select_experiences(agent.state.h, pool, StreamConfig().b, experience_weights(weights), agent.recent_mean)
    sel_mean = selected.mean(axis=0)
    agent.recent_mean = sel_mean if not agent.recent_mean.any() else 0.7 * agent.recent_mean + 0.3 * sel_mean
    agent.state.update(sel_mean)
    conditioning = 0.5 * agent.state.h + 0.5 * prompt
    cands = base_model.candidates(conditioning, arm.n_candidates, arm.temperature, arm.top_p, agent.gen_rng)
    text, _ = select_response(agent.state.h, cands, agent.history, weights)
    agent.history.append(text)


def _probe_divergence(a: _Agent, b: _Agent, base_model: BaseModel, probes: np.ndarray, checkpoint_seed: int, weights: SelectionWeights, arm=MECHANISM, probe_batch: int | None = None) -> tuple[float, float]:
    """Batch-mean voice profiles with a SPLIT-HALF NOISE-FLOOR CORRECTION.

    |mean_A - mean_B| has a positive bias of order sigma/sqrt(n) even when the
    two candidate distributions are identical (the batches are effectively
    independent samples once the rng streams desync). Each agent's split-half
    mean difference estimates that floor: for half-batches, E|half1 - half2| =
    sqrt(2) x the null expectation of |mean_A - mean_B|, so we subtract the
    averaged split-half estimate divided by sqrt(2), clipped at zero.
    PROVISIONAL estimator choice (PROTOCOL.md)."""
    d_sty, d_sem = [], []
    batch = probe_batch if probe_batch is not None else N_PROBE_CANDIDATES
    half = batch // 2
    for j, probe in enumerate(probes):
        means, halves, topics = [], [], []
        for agent in (a, b):
            rng = np.random.default_rng(checkpoint_seed * 1000 + j)  # identical for both
            conditioning = PROBE_H_WEIGHT * agent.state.h + (1 - PROBE_H_WEIGHT) * probe
            cands = base_model.candidates(conditioning, batch, arm.temperature, arm.top_p, rng)
            profs = np.array([stylometric_profile(c) for c in cands])
            means.append(profs.mean(axis=0))
            halves.append(np.abs(profs[:half].mean(axis=0) - profs[half:].mean(axis=0)))
            topics.append(np.mean([topic_vector(c) for c in cands], axis=0))
        raw = np.abs(means[0] - means[1])
        floor = (halves[0] + halves[1]) / (2.0 * np.sqrt(2.0))
        d_sty.append(float(np.maximum(raw - floor, 0.0).mean()))
        d_sem.append(float(1.0 - cosine(topics[0], topics[1])))
    return float(np.mean(d_sty)), float(np.mean(d_sem))


def run_twin_pair(
    mode: str,
    pair_seed: int,
    base_model: BaseModel,
    n_turns: int = 40,
    checkpoints: tuple[int, ...] = CHECKPOINTS,
    arm=MECHANISM,
    n_probes: int = N_PROBES,
    probe_batch: int | None = None,
) -> list[dict]:
    """Rows: {mode, pair, t, d_sty, d_sem} at each checkpoint (t=0 included)."""
    base = 7_000_001 * (pair_seed + 1)
    weights = SelectionWeights(novelty=arm.w_novelty, identity=arm.w_identity)
    a = _make_agent(pair_seed, 0, mode, n_turns, base)
    b = _make_agent(pair_seed, 1, mode, n_turns, base)
    probes = make_probes(n_probes)
    rows = []
    for t in range(n_turns + 1):
        if t in checkpoints:
            d_sty, d_sem = _probe_divergence(a, b, base_model, probes, base + t, weights, arm, probe_batch)
            rows.append({"mode": mode, "pair": pair_seed, "t": t, "d_sty": d_sty, "d_sem": d_sem})
        if t < n_turns:
            _turn(a, t, base_model, weights, arm)
            _turn(b, t, base_model, weights, arm)
    return rows


def run_twin_experiment(base_model: BaseModel, n_pairs: int, master_seed: int, n_turns: int = 40) -> list[dict]:
    rows = []
    for mode in ("different_history", "same_history"):
        for i in range(n_pairs):
            rows.extend(run_twin_pair(mode, master_seed * 100 + i, base_model, n_turns=n_turns))
    return rows
