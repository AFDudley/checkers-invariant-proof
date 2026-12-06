# Process

Adapted from `exophial/docs/process.md` and `rust-watcher/docs/process.md` for
`checkers-invariant-proof`.

## The One Rule

**BUILD THE WHOLE VERTICAL SLICE, SHALLOW AND FORMALLY VERIFIED AT 4 PIECES, BEFORE SCALING TO 6 AND 8 PIECES.**

Stage 0 locks the closed domain types, formal Alternating Closure obligations,
atomic English draughts transitions, validity-preservation proofs, and
hash-verified codegen inside Lean 4.35.0 (`lean/CheckersCore/`). Stage 1
delivers the complete 4-piece end-to-end slice (CUDA retrograde oracle, all
three classical baselines, ResNet+SAE training, bitboard IR distillation,
bidirectional hybrid CEGAR, and Bitwuzla + Lean 4 `bv_decide` LRAT
certification). Stage 2 scales to 6 pieces and enforces a hard **Go/No-Go
gate** before Stage 3 (8 pieces) is unparked.

## Layers

1. **Authoritative Formal Core (`lean/CheckersCore/`):** Lean 4.35.0 closed
   types (`State.lean`), transition-independent invariants (`Invariant.lean`
   imports no `Transition.lean`), exact English draughts atomic transitions
   with mid-jump factoring (`Transition.lean`), `bv_decide` validity and
   perft proofs (`Theorems.lean`, zero `sorry`, clean `#print axioms`), and
   deterministic codegen (`Codegen.lean`) to `QF_BV` SMT-LIB2 and
   hash-stamped `cpp/generated/checkers_ir.cuh`.
2. **Untrusted Accelerator & ML Shell (`cpp/`, `ml/`, `cegar/`, `baselines/`):**
   Vectorized CUDA retrograde solver using strictly `cpp/generated/checkers_ir.cuh`
   (zero duplicate hand-written move generators), ResNet + Top-$k$ SAE trainer,
   leakage-ranked bitboard IR distillation, bidirectional hybrid CEGAR, and
   mandatory baselines (`Explicit`/`zstd`, `CUDD` BDD + Berkeley `ABC` AIG +
   CART, `Hand-Crafted`).
3. **Trusted Formal Verification Kernel (`lean/CheckersProofs/`, Bitwuzla):**
   Every reported Tier 2 point $(F, \pi, T)$ must pass Bitwuzla `unsat` and
   Lean 4 `bv_decide` LRAT verification with zero `sorry` and clean
   `#print axioms`. Untrusted oracles and neural networks never enter the TCB.
4. **Fleet Execution (`kelce`, `arcade`, `marks`):** Exophial runs on `kelce`
   with single-integrator merges onto `integrated`. Remote workers on `arcade`
   (`/home`, via `-J barda.ny1.vaasl.io` as `rix`) and `marks` (`10.5.5.1`)
   are provisioned via idempotent Ansible playbooks and execute strictly from
   pinned git commits.

## Strata and Executable Gates

Every gate emits one flat JSON object on stdout via `scripts/gate.sh` and exits
non-zero on failure. No skipped tests, no `xfail`, no ratchets.

- **Stratum 0 (`stratum_0` — Vocabulary):** Static gate checks every public
  type in `lean/CheckersCore/` appears in `glossary.md` (mapped in snake/kebab
  case) and `.exophial/lkb/`.
- **Stratum 1 (`stratum_1` — Closed State Space):** `BoardState`, `Side`,
  `AtomicMove`, `ValidState`, `BitboardExpr`, `PolicyExpr`, and `HybridProof`
  are closed Lean types with zero raw `Nat`/`String` board encodings.
- **Stratum 2 (`stratum_2` — Invariant First):** Static gate checks
  `lean/CheckersCore/Invariant.lean` does not import `Transition.lean`; zero
  literal `sorry` and clean `#print axioms` on all proof modules.
- **Stratum 3 (`stratum_3` — Single Authoritative Core & Hash Lock):** Static
  gate re-runs `CheckersCore.Codegen`, asserts SHA-256 of
  `cpp/generated/checkers_ir.cuh` matches the committed hash, and rejects any
  hand-written duplicate move generator outside `cpp/generated/`.
- **Stratum 4 (`stratum_4` — Reachability):** Every atomic move kind (quiet
  step, single jump, mid-jump continuation, king-row promotion stop) has a
  reachability theorem in `Theorems.lean`.
- **Stratum 5 (`stratum_5` — Totality & Differential Equivalence):** Mutation
  gate adds a variant to the core enum in a temp copy and asserts `lake build`
  fails; $10^6$-board differential check confirms zero discrepancies between
  Lean `#eval` and generated CUDA/C++.
- **Stratum 6 (`stratum_6` — End-to-End Proofs & Baselines):** Verifies
  committed slice proofs in Bitwuzla (`unsat`) + Lean 4 `bv_decide` (LRAT) and
  validates benchmark JSON reports against all three mandatory baselines.

## Stage 2 Go/No-Go Gate (`P16`)

Stage 3 (8-piece pebbles `P17`–`P19`) starts **PARKED** via `exophial pebble park`.
- **GO:** Unpark `P17`–`P19` only if 6-piece NN+SAE hybrid fortresses achieve
  at least $5\times$ smaller `AST(F) + AST(π) + |T|` than both classical
  `CUDD`/`ABC` and hand-crafted baselines on single-root weak solutions with
  Bitwuzla `UNSAT` closing within 30 minutes per instance.
- **PIVOT:** Otherwise keep `P17`–`P19` parked and execute Stage 4 (`P20`–`P22`)
  to publish the quantitative inductive-leakage separation result on 4 and 6 pieces.
