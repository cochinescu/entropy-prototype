"""entropyllm — synthetic reference implementation of the entropy mechanism.

Identity as accumulated selection: a persistent hidden state H_t drifts under
experience selected from an oversized ambient stream, modulated by an open-loop
oscillator (the series' Paper 1 term) and small noise. The package implements
the paper's formal model (state-space simulator, LLM-free), the mechanism
(selection layer over a base-model interface), the N_t/C_t metric suite, the
seven evaluation arms, and the twin-divergence experiment.

Honesty framing (mirrors the ECO/CPO-DAG and SCN-LLM prototypes): everything
here is a single-machine synthetic build. The bundled base model is a seeded
SYNTHETIC stand-in that emulates an LLM's candidate distribution so the full
pipeline can be validated end-to-end; numbers produced against it are pipeline
validation, NOT the paper's measured results. The one artifact that is real by
design is `results/model_predictions.csv` — the state-space model's divergence
band is LLM-free and is frozen before any base-model run (C6's evidential
order).
"""

__version__ = "0.1.0"
