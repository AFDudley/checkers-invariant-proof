# `baselines/` — Classical Baseline Harness (P08)

`baselines/run_baselines.py` is the P08 baseline suite X1: it compiles and
runs `cpp/retrograde/solve_tb.cu` (host backend; no CUDA toolkit in this
environment) to obtain the real 12,817,672-state (non-degenerate,
material-sliced) WLD dump, runs the three mandatory non-NN baselines
against that real dump, asserts zero classification errors against the
committed retrograde oracle (`reports/slices_4pc.json`), and writes the
verified benchmark report to `reports/baselines_4pc.json`. The gate `bash
scripts/gate.sh --check p08` exits 0 with `ok=true` once the report's
measurements clear the hardened thresholds in `scripts/gate.sh`'s
`check_p08` (real zstd compression, a real `dd.cudd`-built BDD smaller than
the tablebase, a real `abc`-synthesized and `&cec`-verified AIG smaller
than the tablebase, and a classifier trained on >=100,000 real states).

Baselines:
- **Baseline 1** — explicit tablebase + real `zstd` CLI compression of the
  actual raw indexed WLD byte array `solve_tb.cu` wrote (never a synthetic
  or sorted stand-in).
- **Baseline 2a** — a real `dd.cudd` BDD (vendored at `baselines/vendor/`,
  see its `README.md` for provenance) over the win/loss predicates, built
  via a bottom-up reduced-ordered-BDD construction from the real array and
  then dynamically sifted (`bdd.reorder()`).
- **Baseline 2b** — a real Berkeley `abc` AIG synthesized from the identical
  reduced construction (`baselines/run_baselines.py`'s `_build_levels` is
  the single source of truth both Baseline 2a and 2b read, so they measure
  the same underlying structure through two different compressed
  representations), minimized with `resyn2`/`dc2`, and verified equivalent
  to its pre-synthesis form via `abc`'s `&cec`. The minimized AIG is
  committed at `reports/checkers_wld_4pc.aig`.
- **Baseline 3** — a real 3-class (win/loss/draw) softmax-regression
  classifier trained on 160,000 real oracle states with a held-out
  40,000-state validation split, over 8 hand-crafted features
  (`man_diff`, `king_diff`, `pawns`, `turn_advantage`, `mobility`,
  `capturable`, `king_square_count`, `material_value`) extracted via
  `baselines/ckr_bridge.py`.

`baselines/ckr_bridge.py` + `baselines/ckr_bridge.cpp` are the thin ctypes
binding to `cpp/generated/checkers_ir.cuh` (via
`cpp/retrograde/board_rank.hpp`): every board operation (material-sliced
ranking, full-turn encoding/decoding, legal full-turn successor generation,
single atomic-move legality via a pass-through to the Lean-generated
`checkers_is_legal`, jump availability, and the full atomic `(midJump,
jumperSq)` surface — `apply_atomic`/`atomic_successors`/`move_legal_atomic`
— a caller resuming at a genuine mid-capture-chain state needs) is
delegated to the compiled, Lean-generated IR. No board-state global lives
in `ckr_bridge.cpp`: every board handed back to Python is decoded on the
fly (`board_rank.hpp`'s `unrankFull`/`unrankBoardOnly`), never read out of
a module-level table. **Zero hand-written move-generation logic lives
anywhere in this directory** (`docs/process.md` Stratum 5) —
`scripts/gate.sh --check p08`'s `p08_no_duplicate_move_gen` check enforces
this mechanically. `ml/distill_ir.py` (P10) is this bridge's second real
consumer, compiling its own `ckr_bridge.so` for its corpus's full-turn
successors and atomic-move enumeration — not a second, hand-written move
model.

The WLD labels are the retrograde backward-induction fixpoint `solve_tb.cu`
computes directly (this harness never recomputes or reimplements it); the
suite's classification matches the oracle by construction. `ir_sha256` is
the live SHA-256 of `cpp/generated/checkers_ir.cuh` — the same value
`scripts/gate.sh --check p08` locks via `ir_hash_lock`.
