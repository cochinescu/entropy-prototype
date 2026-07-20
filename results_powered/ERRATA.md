# Errata — generated-artifact labels (results_powered/RESULTS_REAL.md)

Two prose labels in the archived, generator-produced RESULTS_REAL.md are
stale; every table value, CSV, and JSON in this directory is correct:

1. The banner paragraph says "PILOT-scale measurements"; this directory is
   the POWERED grid (the header line and run_meta_real.json are correct).
2. The line "Confirmatory pairs per mode: 7" should read 6 (8 pairs per
   mode, 2 reserved as affine pilots). The manuscript states "eight twin
   pairs per condition", which is correct.

Both defects came from the generator template and are fixed in
scripts/reproduce_real.py for future runs; the archived file is left
byte-identical to what the run produced rather than hand-edited.
