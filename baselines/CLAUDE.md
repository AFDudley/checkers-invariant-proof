# `baselines/` — Classical (Non-NN) Checkers Baseline Suite

P19a (chk-49e, CHK-006): evaluates a canonical material-`SliceManifest`
(`slices.py`) and reports a benchmark-report (`reports/baselines_8pc.json`)
across all three mandatory classical baselines named in
`docs/process.md`'s Layer 2 plus Explicit/zstd: `explicit_baseline.py`
(exact multinomial state count + compressed representative encoding),
`threshold_bdd.py` (a from-scratch canonical counting ROBDD standing in for
CUDD, which is not installed in this sandbox), `threshold_aig.py` (a
from-scratch structurally-hashed ripple-adder AIG standing in for Berkeley
`abc`, likewise not installed), and `hand_crafted_baseline.py` (a
from-scratch CART over material-diff features). `run_baselines.py` is the
entrypoint `scripts/gate.sh --check p19a` grades the output of; its module
docstring and `provenance` field in every report explain exactly which real
tool each pure-Python engine substitutes for and why (no network egress, no
`cudd`/`abc`/`zstd`/`ssh` binaries on `PATH`). Formal Bitwuzla/Lean
certification of any reported point is P19b's job, not this directory's.
