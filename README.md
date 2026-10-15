# entropyllm — artifact for the Entropy paper

This directory contains the synthetic reference implementation, the open-weight
model adapter, frozen protocol material, generated data, figures, and analysis
scripts for *Entropy in Conversational AI: Structured Unpredictability as
Inferrable Interiority*.

## Experimental boundary

The real-model experiments use scripted sequences of independent prompt turns.
On each turn, the base model receives a rendered system instruction derived from
the current wrapper state and a current user prompt. It does **not** receive the
preceding dialogue. Cross-turn dependence in selection arms is carried by the
wrapper's hidden state, recent selected-experience features, and the response
selector's record of prior selected outputs. The sampling controls carry no
semantic history. Archived code and filenames use `conversation` as a legacy
name for one scripted sequence.

The synthetic generator in `entropyllm/basemodel.py` validates the pipeline and
instruments; it is not an empirical substitute for an open-weight model. The
real-model adapter is in `entropyllm/realmodel.py`.

## Archived stages

- `results/`: synthetic pipeline validation and the hash-frozen state-space
  prediction.
- `results_real/`: 0.5B open-weight pilot.
- `results_powered/`: 1.5B powered grid and labeled corrective reanalysis.
- `results_final/`: 1.5B final grid and frozen final-grid analysis.
- `results_final_design/`: simulation-based sizing and estimator calibration.

The powered and final grids use
`mlx-community/Qwen2.5-1.5B-Instruct-4bit`, Hugging Face revision
`8b403126fc14f14cfc99bb4cfa72ecbc129ea677`. See
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for environment and chronology.

## Setup and tests

```sh
uv venv
uv pip install --override overrides.txt -e '.[dev,real]'
.venv/bin/pytest
```

`overrides.txt` pins `transformers`/`huggingface-hub` to the audited versions:
`mlx-lm` 0.31.3's PyPI metadata requires `transformers>=5.0.0`, but the
audited environment that produced the archived results ran `transformers`
4.57.6; the override reproduces the audited environment exactly.

The synthetic artifact regenerates without model weights:

```sh
.venv/bin/python scripts/reproduce.py
```

Real-model modes select the archived model family by default:

```sh
# pilot: 0.5B model
.venv/bin/python scripts/reproduce_real.py

# powered and final grids: 1.5B model
.venv/bin/python scripts/reproduce_real.py --powered
.venv/bin/python scripts/reproduce_real.py --final
```

These commands are computationally expensive and overwrite generated files in
their corresponding output directories. Use `--smoke` for a code-path check;
use `--model MODEL_ID` only for a new, explicitly labeled run.

## Layout

```text
entropyllm/                 mechanism, model adapters, metrics, and twin code
scripts/reproduce.py        synthetic regeneration
scripts/reproduce_real.py   pilot/powered/final runner
scripts/finalgrid_analysis.py
                            frozen final-grid inference
tests/                      unit and integration tests
PROTOCOL.md                 versioned protocol and amendments
REPRODUCIBILITY.md          environment, model revision, and registry chronology
results*/                   archived generated artifacts
```

No human-subjects data are included. The fixed probe battery is a narrow
capability check; conversational output quality and human perception were not
evaluated.

## Citation and archive

This repository is the extracted, citable artifact for *Entropy in
Conversational AI: Structured Unpredictability as Inferrable Interiority*,
[arXiv:2609.19044](https://arxiv.org/abs/2609.19044) (Paper 2 of the
Perceived AGI series; the framework paper is
[arXiv:2607.15883](https://arxiv.org/abs/2607.15883)). Cite via
`CITATION.cff`. Archived at Zenodo:
[doi:10.5281/zenodo.21462383](https://doi.org/10.5281/zenodo.21462383).
License: MIT.
