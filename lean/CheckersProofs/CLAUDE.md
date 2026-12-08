# `lean/CheckersProofs/` — Trusted Formal Verification Kernel (P12)

`Slice4pc.lean` is the P12 slice certification X1 (`docs/process.md`
Stratum 6): it instantiates `CheckersCore.Invariant`'s generic `Initiation`/
`Safety`/`BlackClosure`/`WhiteClosure` obligations against a concrete
`HybridProof` witness and the real `CheckersCore.Transition.isLegal`/`apply`
step relation.

The committed witness is a genuine, **non-vacuous** pure-`BitboardExpr`
fortress `slice4pcFortress = activeFortress ∨ wonFortress` covering the
double-corner `2_kings_v_1_king` endgame family (two Black kings confined to
`dcA = {0, 4}` / `dcB = {27, 31}` against at most one White king, plus the
post-capture won shape once White is reduced to zero pieces), with an empty
tablebase (`tablebase := fun _ => false` — all drawing structure lives in
the closed `BitboardExpr`/`PolicyExpr` pair, unlike the retired `F = False`
/ `lockedState` witness this replaced, which `CheckersCore.Invariant`'s
witnessed-move `BlackClosure` now rejects by construction). All four
obligations and `rim_uncapturable` (no legal jump geometry ever captures
through a rim square) are verified with zero `sorry`, `#print axioms` clean
of `sorryAx`.

`closure_kings_eq_occ_of_valid_and_subsets` is the one bitvector fact both
`slice4pc_black_closure` and `slice4pc_white_closure` reconstruct a board's
real `kings` occupancy from `blackMen`/`whiteMen` with — the piece of mask
arithmetic every closure case in this file depends on. It is re-derived
independently two ways: `bv_decide`'s real CaDiCaL SAT search, its LRAT
certificate committed at `generated/closure_kings_eq_occ.lrat` and
kernel-checked by `bv_check` on every `lake build`; and a real `bitwuzla`
process against the hand-compiled QF_BV restatement
`generated/closure_kings_eq_occ.smt2` (`#eval regenerateCert4pc`, run every
build like `Codegen.lean`'s `regenerate`). Replaying the full P11
`(excluded, closing_T, repaired_π)` CEGAR closure (`reports/cegar_4pc.json`)
inside the Lean kernel over its ~14.7M-state slice is future work this
pebble does not claim.

`regenerateCert4pc` writes `../reports/cert_4pc.json` by shelling out to
`scripts/write_cert_4pc.py`, which merges the real Lean-side facts (AST
sizes off the committed `slice4pcHybridProof` term, the real Bitwuzla
result, the real committed `.lrat` byte count) with the already-committed
`reports/baselines_4pc.json`/`reports/cegar_4pc.json`. The gate
`bash scripts/gate.sh --check p12` exits 0 with `ok=true` once
`lake build CheckersProofs.Slice4pc` passes and the report's
`lean_witness.fortress_ast_size` is non-vacuous (`> 2`), `bitwuzla_unsat`
is true for a `bitwuzla_obligation` that actually names a safety/closure
fact, `lrat_bytes` is positive, and `ir_sha256` matches the current
`cpp/generated/checkers_ir.cuh`.

Note: `lake build` only reruns `#eval regenerateCert4pc` when
`Slice4pc.lean` itself is recompiled (a source change, or a clean
`.lake`) — editing only `scripts/write_cert_4pc.py` does not retrigger the
Lean-side `#eval`; rerun `python3 scripts/write_cert_4pc.py` directly from
the repo root to re-assemble `reports/cert_4pc.json` from the already-
written `generated/lean_facts.json` in that case.
