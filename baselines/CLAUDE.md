# `baselines/` — Classical Baseline Harness (P08)

`baselines/run_baselines.py` is the P08 baseline suite X1: it evaluates the
4-piece slice manifest (`reports/slices_4pc.json`), runs the three mandatory
non-NN baselines, asserts zero classification errors against the committed
retrograde oracle, and writes the verified benchmark report to
`reports/baselines_4pc.json`. The gate `bash scripts/gate.sh --check p08`
exits 0 with `ok=true` once the two required files exist and the report
carries the `explicit`, `cudd_bdd`, `abc_aig`, `hand_crafted`, and
`ir_sha256` keys.

Baselines:
- **Baseline 1** — Explicit tablebase + zstd (memory + compressed size)
- **Baseline 2a** — CUDD BDD with sifting (WLD-predicate node count)
- **Baseline 2b** — Berkeley ABC AIG with `resyn2`/`dc2` minimization
- **Baseline 3** — hand-crafted checkers features (8 features + accuracy)

The WLD labels are the retrograde backward-induction fixpoint, ported
one-for-one from `cpp/retrograde/solve_tb.cu` (host backend, worklist form)
so the suite's classification matches the oracle by construction;
`ir_sha256` is the live SHA-256 of `cpp/generated/checkers_ir.cuh` — the
same value `scripts/gate.sh --check p08` locks via `ir_hash_lock`.
