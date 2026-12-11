# tare-sfe

**Weighing symbolic structure extracted from neural networks.**

We are trying to prove whether the learned structure inside a small neural network can be extracted — without domain-specific cheating — into a machine-checked symbolic core (`F`, `π`) that, together with its exact lossless residual (`T`), compresses an exact state space below a generic compressor (`xz -9e`) toward the network's own lossless size.

To *tare* a scale is to zero out the container weight so you measure only the net payload:

> **The network proposes. Lean 4 and Bitwuzla certify. Lossless bytes (`xz -9e`) decide.**

Every lossless representation of an exact decision domain shares one form — a **predictor** plus the **residual** where the predictor is wrong:

- **Compressed tablebase (`xz -9e`, no predictor):** exploits only index locality — the **tare weight**.
- **Trained network + lossless exception list (`int6`/`int8` weights + `xz -9e` residuals):** learned, opaque, unverified — the **reference weight** measuring how much real structure exists in the weights.
- **Certified hybrid proof `F ∨ T` + policy `π`:** explicit symbolic invariant `F` and deterministic move selector `π` certified `unsat` in Bitwuzla and checked in Lean 4, plus the explicit exception set `T` closing the exit boundary.

If symbolic extraction captures what the network computes, certified `F + π + T` lands near the network's lossless size. If it captures nothing, `T` absorbs the domain and the size drifts back to (or above) the generic tablebase.

---

## Reference Measurements (4-Piece English Draughts, 12,817,672 States)

First testbed: the complete 4-piece English draughts endgame (`12,817,672` exact states solved by retrograde analysis). All payloads measured losslessly with `xz -9e` unless noted:

- **Tablebase (`zstd -19`):** `324,549 B` full WLD / `301,436 B` draws only
- **Tablebase (`xz -9e`, the tare baseline):** `276,392 B` full WLD / `248,988 B` draws only
- **Network with rules-engine input features (`int8` / `int6`) + lossless exceptions (`xz -9e`):** **`231,888 B`** full WLD (`int8`, **−16%** vs `xz -9e`) / **`208,608 B`** draws only (`int6`, **−16%** vs `xz -9e`)
- **Rules + retrograde solver source:** `~9,600 B` (minimum description length, but every query costs a full solve)

**Important caveat on the current network numbers:** the `231,888 B` / `208,608 B` reference model receives hand-engineered rules-engine input features (capture hyperedges, legal mobility, jumpers, double-corner/rim/center masks, opposition parity) whose decoder cost is not counted in the weight bytes. Retraining on **raw occupancy only** (`black`, `white`, `kings`, and side to move) on a 180°-twin-disjoint split is required to separate what the network actually learns from what the feature extractor hands it.

**Current status:** Symbolic feature extraction has **not** yet closed the gap from `249 KB` toward `209 KB`, demonstrated lift over null baselines, or produced a certified non-trivial balanced `2v2` witness from `GenericSFE` output.

---

## Architecture

- **[`lean/GenericSFE/`](lean/GenericSFE/)** — Pure functional, domain-agnostic Lean 4 Symbolic Feature & Policy Extractor (`Algebra.lean`, `Grounding.lean`, `Compose.lean`). Enforced by the Lean build graph to have **zero imports** of any game, board, or ML framework (`CheckersCore`, `CheckersProofs`, `CheckersSynth`). Sees only grey-box NN observations (`NnSample`: sparse per-entity transcoder activations, value-head `nnSafe`, action Q-scores) and opaque target-domain algebraic typeclasses. Oracle ground truth (`EvalTruth`) is separated by types and accepted only by post-hoc evaluation routines.
- **[`lean/CheckersCore/`](lean/CheckersCore/)** — Single authoritative Lean 4.35.0 rules engine (`State.lean`, `Invariant.lean`, `Transition.lean`, `Codegen.lean`, `Theorems.lean`) proving `ValidState` preservation and deterministically generating both `QF_BV` SMT-LIB2 obligations and the SHA-256-locked vectorized C++/CUDA engine (`cpp/generated/checkers_ir.cuh`).
- **[`lean/CheckersSynth/`](lean/CheckersSynth/)** — Thin `CheckersDomain` typeclass adapter (`CheckersDomain.lean`) exposing only raw bitboard primitives (`blackMask`, `whiteMask`, `kingsMask`, shifts, diagonal rays, boolean/set combinators) plus the `synth_cli` executable (`Types.lean`, `Relational.lean`, `Strata.lean`, `Viper.lean`, `Emit.lean`, `Main.lean`).
- **[`ml/`](ml/)** — `176.8 KB` weight-tied 10-step recurrent Sparse Piece-Hypergraph network with an in-layer 256-feature Top-24 sparse transcoder (`train_az_sae.py`) and distillation export driver (`distill_ir.py`).
- **[`cegar/`](cegar/) & [`cpp/cegar/`](cpp/cegar/)** — Bidirectional alternating-closure engine (`cegar_close.cpp`) and closed-loop CEGIS driver (`hybrid_cegar.py`).
- **[`lean/CheckersProofs/`](lean/CheckersProofs/)** — `BVBridge` soundness proofs, symmetry theorems, and Lean 4 `bv_decide` verification targets.
- **[`baselines/`](baselines/)** — Explicit, `zstd -19`, `xz -9e`, CUDD BDD, ABC AIG, and hand-crafted reference baselines.

---

## Quickstart & Verification

The repository uses a pinned Nix flake (`flake.nix`) providing Lean 4.35.0, Bitwuzla, CUDD, ABC, CUDA/PyTorch, and verification tooling.

```bash
# Enter the pinned development environment
nix develop

# Build the domain-agnostic extractor, checkers core, and synthesis CLI
cd lean && lake build GenericSFE CheckersCore CheckersSynth synth_cli

# Run Lean AST round-trip self-test and 2v2 expressivity check
lake exe synth_cli --self-test
lake exe synth_cli --check-expressivity

# Run repository verification gates from the repo root
cd ..
bash scripts/gate.sh
bash scripts/gate.sh --check generic-sfe
bash scripts/gate.sh --check smt-cert
bash scripts/gate.sh --check recurrent-sae
```

---

## Governance & Formal Specs

- [`lean/GenericSFE/CLAUDE.md`](lean/GenericSFE/CLAUDE.md) — Build-graph isolation contract for the domain-agnostic SFE core.
- [`docs/process.md`](docs/process.md), [`glossary.md`](glossary.md), and [`.exophial/invariants.ir.json`](.exophial/invariants.ir.json) — Process strata and formal invariants.
