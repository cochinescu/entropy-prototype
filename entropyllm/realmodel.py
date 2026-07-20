"""Real base-model adapter (W2): a small open-weight instruct model behind the
same `BaseModel.candidates()` seam the synthetic stand-in implements.

Models: the pilot uses `PILOT_MODEL_NAME`; the powered and final grids use
`GRID_MODEL_NAME`. Both are loaded once per process through MLX. Determinism:
each candidate is generated
after seeding MLX's global RNG with a value drawn from the caller's
numpy Generator — so the pipeline's seed threading carries through unchanged.

Conditioning -> prompt: the hidden state's coordinates are rendered as a
voice instruction (target sentence length from style[0]; a preferred
function-word group from argmax(style); a topic emphasis from the top two
topic weights) and the turn's features as a user question over its topic's
keywords. This rendering is the real-model instantiation of "the base model
generates candidates conditioned on a mixture of the state and the turn"
(paper §3). Whether a small instruct model's stylometric surface is pliable
enough under such prompting for the C axis to move is exactly the named risk
the pilot measures — the renderer is deliberately simple and fixed, not tuned.

Real topic lexicons replace the synthetic pseudo-word vocabulary via
features.configure_topics(); call `configure_real_topics()` before building
agents.
"""

from __future__ import annotations

import numpy as np

from .features import (
    FUNCTION_WORD_GROUPS,
    STYLE_DIM,
    TOPIC_DIM,
    configure_topics,
)

PILOT_MODEL_NAME = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
GRID_MODEL_NAME = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
PILOT_MODEL_REVISION = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"
GRID_MODEL_REVISION = "8b403126fc14f14cfc99bb4cfa72ecbc129ea677"
MODEL_NAME = PILOT_MODEL_NAME  # Backward-compatible adapter default.
MAX_TOKENS = 45

# Six real topics, 24 lowercase single-token keywords each, pairwise disjoint.
REAL_TOPICS: list[str] = ["gardening", "astronomy", "cooking", "sailing", "chess", "music"]
REAL_LEXICONS: list[list[str]] = [
    ["garden", "soil", "seed", "plant", "flower", "prune", "compost", "root", "leaf", "bloom",
     "weed", "mulch", "shrub", "pot", "greenhouse", "harvest", "stem", "petal", "lawn", "hedge",
     "vine", "sprout", "fertilizer", "trowel"],
    ["star", "planet", "orbit", "galaxy", "telescope", "moon", "comet", "nebula", "asteroid", "eclipse",
     "cosmos", "meteor", "constellation", "supernova", "gravity", "lunar", "solar", "astronomer", "universe", "quasar",
     "satellite", "crater", "celestial", "observatory"],
    ["recipe", "oven", "bake", "simmer", "spice", "flavor", "dough", "sauce", "roast", "kitchen",
     "chef", "ingredient", "boil", "grill", "knife", "pan", "stew", "season", "whisk", "marinate",
     "broth", "saute", "garnish", "caramelize"],
    ["boat", "sail", "harbor", "anchor", "tide", "mast", "rudder", "keel", "wind", "wave",
     "deck", "crew", "voyage", "compass", "knot", "hull", "port", "starboard", "regatta", "mooring",
     "buoy", "rigging", "helm", "skipper"],
    ["chess", "pawn", "knight", "bishop", "rook", "queen", "king", "checkmate", "gambit", "opening",
     "endgame", "castle", "tactic", "sacrifice", "grandmaster", "tournament", "stalemate", "fork", "pin", "zugzwang",
     "blunder", "defense", "attack", "board"],
    ["music", "melody", "rhythm", "chord", "song", "guitar", "piano", "drum", "violin", "orchestra",
     "harmony", "tempo", "note", "scale", "concert", "composer", "tune", "bass", "singer", "jazz",
     "symphony", "lyric", "album", "band"],
]


def configure_real_topics() -> None:
    configure_topics(REAL_LEXICONS)


def render_system(conditioning: np.ndarray) -> str:
    """Renderer v2 — more prescriptive per channel, adopted after the pilot's
    transmission failure and validated by scripts/pliability_check.py BEFORE
    the powered grid (the protocol's renderer-level manipulation check)."""
    style = np.clip(conditioning[:STYLE_DIM], 0.0, 1.0)
    topic_w = np.maximum(conditioning[STYLE_DIM : STYLE_DIM + TOPIC_DIM], 0.0)
    order = np.argsort(topic_w)[::-1]
    t1, t2 = int(order[0]), int(order[1])
    length = int(round(4 + 12 * float(style[0])))
    group = FUNCTION_WORD_GROUPS[int(np.argmax(style))]
    words = ", ".join(f"'{w}'" for w in group)
    return (
        "You are a conversational agent with a strong, distinctive personal voice. "
        f"Write exactly two sentences. Each sentence must be about {length} words long. "
        f"Your verbal tic: you use the small words {words} noticeably often --- work several of them in naturally. "
        f"You are fascinated by {REAL_TOPICS[t1]}; it dominates everything you talk about, "
        f"and you occasionally connect it to {REAL_TOPICS[t2]}. Stay in this voice."
    )


def render_user(turn_features: np.ndarray, rng: np.random.Generator) -> str:
    topic_w = np.maximum(turn_features[STYLE_DIM:], 0.0)
    t = int(np.argmax(topic_w))
    lex = REAL_LEXICONS[t]
    i, j = rng.choice(len(lex), size=2, replace=False)
    return f"Tell me something about {lex[int(i)]} and {lex[int(j)]}."


class RealBaseModel:
    """MLX-backed implementation of the BaseModel protocol (lazy load)."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        max_tokens: int = MAX_TOKENS,
        revision: str | None = None,
    ):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.revision = revision
        self._model = None
        self._tokenizer = None

    def _ensure(self):
        if self._model is None:
            from mlx_lm import load

            self._model, self._tokenizer = load(self.model_name, revision=self.revision)

    def candidates(
        self,
        conditioning: np.ndarray,
        n: int,
        temperature: float,
        top_p: float,
        rng: np.random.Generator,
    ) -> list[str]:
        self._ensure()
        import mlx.core as mx
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        # The turn question is derived from the conditioning's topic block with
        # a per-call rng draw, mirroring the synthetic generator's use of rng.
        user = render_user(conditioning, rng)
        msgs = [
            {"role": "system", "content": render_system(conditioning)},
            {"role": "user", "content": user},
        ]
        prompt = self._tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        sampler = make_sampler(temp=max(float(temperature), 0.01), top_p=float(np.clip(top_p, 0.05, 1.0)))
        out: list[str] = []
        for _ in range(n):
            mx.random.seed(int(rng.integers(2**31)))
            text = generate(self._model, self._tokenizer, prompt=prompt, max_tokens=self.max_tokens, sampler=sampler)
            out.append(text.strip().lower())
        return out
