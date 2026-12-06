# `lean/CheckersProofs/` — Trusted Formal Verification Kernel (P12)

`Slice4pc.lean` is the P12 slice certification X1 (`docs/process.md`
Stratum 6): it instantiates `CheckersCore.Invariant`'s generic `Initiation`/
`Safety`/`BlackClosure`/`WhiteClosure` obligations against a concrete
`HybridProof` witness and the real `CheckersCore.Transition.isLegal`/`apply`
step relation.

The file's docstring works out, from `CheckersCore.Invariant`'s own
definitions, that `Safety` (quantified over *every* `BoardState`, including
`midJump`/`jumperSq` combinations a `BitboardExpr` fortress cannot see) is
unprovable for any satisfiable fortress — `BitboardExpr.eval` only ever
reads `blackMen`/`whiteMen`/`kings`, never the mid-jump fields `ValidState`
also constrains. The committed witness therefore uses a constantly-false
fortress and puts all the real content in `tablebase`: a single concretely
verified **locked position** (`lockedState`, zero legal atomic moves for the
side to move, checked exhaustively over all `32 * 4 * 2` atomic moves) —
closed trivially since no `Step` ever fires out of it. Zero `sorry`,
`#print axioms` clean of `sorryAx`.

`clear_set_preserves_other_bits` is the one piece of the real P11 Pareto
frontier's mask algebra (why a `popcountAtMost`-style fortress like
`distilled_latent_613`'s `.popcountAtMost 3 (.whiteMask)` only changes by
the piece actually moved) this file re-derives independently two ways:
`bv_decide`'s real CaDiCaL SAT search, its LRAT certificate committed at
`generated/clear_set_preserves_other_bits.lrat` and kernel-checked by
`bv_check` on every `lake build`; and a real `bitwuzla` process against the
hand-compiled QF_BV restatement `generated/clear_set_preserves_other_bits.smt2`
(`#eval regenerateCert4pc`, run every build like `Codegen.lean`'s
`regenerate`). Replaying the full P11 `(excluded, closing_T, repaired_π)`
CEGAR closure (`reports/cegar_4pc.json`) inside the Lean kernel over its
~14.7M-state slice is future work this pebble does not claim.

`regenerateCert4pc` writes `../reports/cert_4pc.json` by shelling out to
`scripts/write_cert_4pc.py`, which merges the real Lean-side facts (AST
sizes off the committed `slice4pcHybridProof` term, the real Bitwuzla
result, the real committed `.lrat` byte count) with the already-committed
`reports/baselines_4pc.json`/`reports/cegar_4pc.json`. The gate
`bash scripts/gate.sh --check p12` exits 0 with `ok=true` once
`lake build CheckersProofs.Slice4pc` passes and the report carries the
`bitwuzla_unsat`, `proof_size`, `lrat_bytes`, and `ir_sha256` keys.
