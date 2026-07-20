"""The seven evaluation arms (plan §4) as configs over one pipeline.

1. mechanism            — full accumulated-selection layer (novelty + identity)
2. low_variance         — greedy/low-T pure sampling; a fixed floor, not a budget
3. randomness_matched   — pure sampling, T tuned so N_t matches the mechanism's
                          (set by selection.match_temperature on the calibration split)
4. memory_reset         — the selection layer with H reset every turn
                          (= the stateful NON-accumulating rerank baseline)
5. novelty_only         — selection with identity weight 0 (repetition-penalty class)
6. consistency_only     — selection with novelty weight 0 (static-attribute class)
7. sampling_grid        — pure T x top_p sweep tracing the knob frontier
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ArmConfig:
    name: str
    use_selection: bool          # selection layer on/off (off = pure sampling)
    w_novelty: float = 1.0
    w_identity: float = 1.0
    reset_each_turn: bool = False
    temperature: float = 1.0
    top_p: float = 0.95
    n_candidates: int = 8
    stream_on: bool = True       # ambient stream feeds H only when selection is on


MECHANISM = ArmConfig("mechanism", use_selection=True)
LOW_VARIANCE = ArmConfig("low_variance", use_selection=False, temperature=0.1, top_p=0.7, stream_on=False)
RANDOMNESS_MATCHED = ArmConfig("randomness_matched", use_selection=False, temperature=1.0, stream_on=False)
MEMORY_RESET = replace(MECHANISM, name="memory_reset", reset_each_turn=True)
NOVELTY_ONLY = replace(MECHANISM, name="novelty_only", w_identity=0.0)
CONSISTENCY_ONLY = replace(MECHANISM, name="consistency_only", w_novelty=0.0)

CORE_ARMS = [MECHANISM, LOW_VARIANCE, RANDOMNESS_MATCHED, MEMORY_RESET, NOVELTY_ONLY, CONSISTENCY_ONLY]

GRID_TEMPERATURES = [0.3, 0.6, 1.0, 1.5, 2.2]
GRID_TOP_P = [0.7, 0.9, 1.0]


def sampling_grid() -> list[ArmConfig]:
    return [
        ArmConfig(f"grid_T{t}_p{p}", use_selection=False, temperature=t, top_p=p, stream_on=False)
        for t in GRID_TEMPERATURES
        for p in GRID_TOP_P
    ]
