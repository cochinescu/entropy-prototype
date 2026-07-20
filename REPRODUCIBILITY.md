# Reproducibility and provenance note

This note was added during the pre-submission audit on 2026-07-17. It does not
change an experimental outcome or a frozen decision rule.

## Real-model environment

The powered and final grids record the model identifier
`mlx-community/Qwen2.5-1.5B-Instruct-4bit` in their run metadata. The local
Hugging Face cache used for the runs contains one snapshot for that identifier:

```text
revision: 8b403126fc14f14cfc99bb4cfa72ecbc129ea677
snapshot created locally: 2026-07-11 11:42 EEST
model repository current revision verified on 2026-07-17: same hash
```

The pilot model `mlx-community/Qwen2.5-0.5B-Instruct-4bit` resolves to revision
`a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`, also verified on 2026-07-17.

The archived run metadata record Python 3.12.11 and macOS 26.5.2 arm64. The
audited environment contains:

```text
numpy             2.5.1
matplotlib        3.11.0
mlx               0.32.0
mlx-lm            0.31.3
transformers      4.57.6
huggingface-hub   0.36.2
```

A strict dependency resolver will refuse to co-install the audited pins,
because `mlx-lm` 0.31.3's PyPI metadata requires `transformers>=5.0.0` while
the audited environment ran `transformers` 4.57.6. Install with the override
file to reproduce the audited environment exactly:

```sh
uv pip install --override overrides.txt -e '.[dev,real]'
```

The original run metadata did not record the model revision or package
versions. The revision above is recovered from the sole local snapshot that
predates the powered and final runs; this is strong provenance evidence, but it
is a post-run audit rather than a field written by the runner at execution.

## Final-grid chronology

Times below are Europe/Bucharest (EEST, UTC+3):

```text
2026-07-11 20:03:51  repository commit 23c269a freezes final-grid design,
                     sizing, master seed, and analysis script
2026-07-11 20:06:22  final-grid calibration thresholds written
2026-07-11 20:07:29  novelty-matching result written
2026-07-11 20:33:17  OSF registration dyt3w created (17:33:17 UTC)
2026-07-11 21:33:54  confirmatory arm-output file first written
2026-07-11 23:38:18  final inference file written
2026-07-11 23:39:07  repository commit b92da98 archives final outputs
```

Accordingly, the design and decision rules were frozen in version control before
execution. The OSF registration followed the registered calibration and matching
steps but preceded confirmatory outputs. It should not be described as preceding
every final-grid artifact.

## Evaluation unit

The real-model runner calls each 12-turn unit a `conversation`, but every model
call is independent of prior dialogue context. The adapter constructs only a
system message from the current conditioning vector and a current user message.
Persistent effects arise in the wrapper state and response-selection history.
The manuscript calls these units *scripted turn sequences* while retaining the
legacy artifact filenames.

## Terminology in frozen artifacts

Some frozen outputs and historical code comments use `pre-registered` for
rules that were prospectively fixed in version control. That wording does not
mean that the OSF timestamp preceded calibration; the chronology above is the
controlling account.

The frozen verdict file also names the later mechanism-versus-memory-reset
contrast `a4_accumulation` and records `accumulation_supported: true`. Those are
legacy labels for the final-grid state-retention estimand introduced after the
powered grid. They do not overturn the original two-part C3, which required an
arm-specific rise in consistency and collapse under reset and was not
supported. The frozen result file is left unchanged so that the archived
analysis output remains auditable.
