"""Scripted-turn pipeline: one seeded loop, arms as configs (plan §4).

Prompt battery: matched sequences with RECURRING intents (a small set of intent
feature vectors cycled over the horizon), so N_t measures realization novelty
rather than topic churn. The base-model adapter receives the current rendered
state and turn only; it does not receive prior dialogue. Cross-turn dependence
in selection arms lives in wrapper state, selected-experience history, and the
response selector's output history. Metrics compare outputs with that history.

The statistical unit is the scripted sequence; per-sequence summaries are the
mean of each metric over the FINAL WINDOW of turns. Public function and field
names retain `conversation` for compatibility with the archived artifacts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .arms import ArmConfig
from .basemodel import BaseModel
from .features import K, STYLE_DIM, TOPIC_DIM
from .metrics import (
    consistency_semantic,
    consistency_stylometric,
    novelty_lexical,
    novelty_semantic,
)
from .selection import SelectionWeights, experience_weights, select_experiences, select_response
from .state import IdentityState
from .stream import AmbientStream, StreamConfig

FINAL_WINDOW = 8
N_INTENTS = 4  # recurring intents per script (repetition opportunities)


def make_script(script_seed: int, n_turns: int) -> np.ndarray:
    """(n_turns, K) prompt features: N_INTENTS topic-focused intents, cycled."""
    rng = np.random.default_rng(script_seed)
    intents = np.empty((N_INTENTS, K))
    for i in range(N_INTENTS):
        topic = int(rng.integers(TOPIC_DIM))
        alpha = np.ones(TOPIC_DIM)
        alpha[topic] = 10.0
        intents[i, :STYLE_DIM] = 0.5  # style-neutral prompts
        intents[i, STYLE_DIM:] = rng.dirichlet(alpha)
    return np.array([intents[t % N_INTENTS] for t in range(n_turns)])


@dataclass
class ConversationResult:
    arm: str
    texts: list[str] = field(default_factory=list)
    n_lex: list[float] = field(default_factory=list)
    n_sem: list[float] = field(default_factory=list)
    c_sty: list[float] = field(default_factory=list)
    c_sem: list[float] = field(default_factory=list)
    selection_us_per_turn: float = 0.0
    generation_us_per_turn: float = 0.0

    def summary(self, window: int = FINAL_WINDOW) -> dict[str, float]:
        return {
            "N_lex": float(np.mean(self.n_lex[-window:])),
            "N_sem": float(np.mean(self.n_sem[-window:])),
            "C_sty": float(np.mean(self.c_sty[-window:])),
            "C_sem": float(np.mean(self.c_sem[-window:])),
        }


def run_conversation(
    arm: ArmConfig,
    base_model: BaseModel,
    n_turns: int = 24,
    gen_seed: int = 0,
    stream_seed: int = 0,
    script_seed: int = 0,
    noise_seed: int = 0,
    osc_seed: int = 0,
    stream_config: StreamConfig = StreamConfig(),
    state: IdentityState | None = None,
) -> ConversationResult:
    """One scripted turn sequence under one arm. Randomness is seeded and threaded."""
    rng = np.random.default_rng(gen_seed)
    script = make_script(script_seed, n_turns)
    weights = SelectionWeights(novelty=arm.w_novelty, identity=arm.w_identity)
    if arm.use_selection and state is None:
        state = IdentityState(osc_seed=osc_seed, noise_seed=noise_seed)
    stream = AmbientStream(stream_config, seed=stream_seed) if (arm.use_selection and arm.stream_on) else None

    res = ConversationResult(arm=arm.name)
    recent_mean = np.zeros(K)
    sel_time = 0.0
    gen_time = 0.0

    for t in range(n_turns):
        prompt = script[t]
        if arm.use_selection:
            t0 = time.perf_counter()
            items = stream.step() if stream is not None else np.empty((0, K))
            pool = np.vstack([items, prompt[None, :]])  # sigma(H, E_t ∪ turn)
            selected = select_experiences(state.h, pool, stream_config.b, experience_weights(weights), recent_mean)
            sel_mean = selected.mean(axis=0)
            recent_mean = sel_mean if not recent_mean.any() else 0.7 * recent_mean + 0.3 * sel_mean
            state.update(selected.mean(axis=0))
            conditioning = 0.5 * state.h + 0.5 * prompt
            sel_time += time.perf_counter() - t0

            t0 = time.perf_counter()
            cands = base_model.candidates(conditioning, arm.n_candidates, arm.temperature, arm.top_p, rng)
            gen_time += time.perf_counter() - t0

            t0 = time.perf_counter()
            text, _ = select_response(state.h, cands, res.texts, weights)
            if arm.reset_each_turn:
                state.reset()
            sel_time += time.perf_counter() - t0
        else:
            conditioning = prompt.copy()
            t0 = time.perf_counter()
            text = base_model.candidates(conditioning, 1, arm.temperature, arm.top_p, rng)[0]
            gen_time += time.perf_counter() - t0

        res.n_lex.append(novelty_lexical(res.texts, text))
        res.n_sem.append(novelty_semantic(res.texts, text))
        res.c_sty.append(consistency_stylometric(res.texts, text))
        res.c_sem.append(consistency_semantic(res.texts, text))
        res.texts.append(text)

    res.selection_us_per_turn = sel_time / n_turns * 1e6
    res.generation_us_per_turn = gen_time / n_turns * 1e6
    return res


def run_arm(
    arm: ArmConfig,
    base_model: BaseModel,
    n_conversations: int,
    seed_base: int,
    n_turns: int = 24,
) -> list[ConversationResult]:
    """Crossed prompts x seeds: sequence i gets script i and derived seeds."""
    out = []
    for i in range(n_conversations):
        out.append(
            run_conversation(
                arm,
                base_model,
                n_turns=n_turns,
                gen_seed=seed_base + 17 * i + 1,
                stream_seed=seed_base + 17 * i + 2,
                script_seed=seed_base + 100 + i,  # same script ids across arms
                noise_seed=seed_base + 17 * i + 3,
                osc_seed=seed_base + 17 * i + 4,
            )
        )
    return out


def boilerplate_conversation(n_turns: int = 24) -> ConversationResult:
    """Deliberately-bland control: coherent boilerplate, same sentence family
    every turn. High style-stability, near-zero novelty, zero distinctiveness
    between two copies — the control that shows why the stance is JOINT N∧C."""
    res = ConversationResult(arm="bland_boilerplate")
    text = "the kare0 is quite still and the kare0 is on the mito0."
    for _ in range(n_turns):
        res.n_lex.append(novelty_lexical(res.texts, text))
        res.n_sem.append(novelty_semantic(res.texts, text))
        res.c_sty.append(consistency_stylometric(res.texts, text))
        res.c_sem.append(consistency_semantic(res.texts, text))
        res.texts.append(text)
    return res
