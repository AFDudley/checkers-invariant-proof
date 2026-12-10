# `lean/CheckersSynth/` — Composable Functional Symbolic Extractor

Pure functional Lean 4 symbolic synthesis library (`lake build CheckersSynth`) and
native CLI (`lake exe synth_cli`) layered strictly above `CheckersCore.{State,
Transition, Invariant, Codegen}`.

## Architectural Rules
- **Single authoritative core:** All board legality (`CheckersCore.Transition.isLegal`),
  atomic transitions (`CheckersCore.Transition.apply`), bitboard predicates
  (`CheckersCore.BitboardExpr.eval`), and Skolem policy execution
  (`CheckersCore.PolicyExpr.select`) execute directly in `CheckersCore` with zero
  duplicated checkers rule engines or Python AST mirrors.
- **Stratum 2 independence:** `CheckersSynth` sits *above* `CheckersCore`; never
  modify `CheckersCore/Invariant.lean` or `cpp/generated/checkers_ir.cuh`.
- **Clean compilation:** `autoImplicit := false`, zero `sorry`, zero `native_decide`.

## Modules
- `Types.lean` — typed JSON boundary for GPU tensor exports (`PieceHypergraphAZ` + `TopKSAE`).
- `Strata.lean` — canonical 41 bottom-up material strata (`2/3/4` pieces).
- `Relational.lean` — attention-edge + physical-coordinate SAE relational atom compiler and inductive leakage/safety scorer.
- `Viper.lean` — VIPER advantage-weighted `PolicyExpr.ite` + relational `firstLegalMoveFrom` synthesizer and DAgger rollout generator.
- `Emit.lean` — canonical `(lean, astJson)` encoder and `--eval-check` real-Lean cross-check handler.
- `Main.lean` — `synth_cli` entry point (`--distill`, `--dagger-rollout`, `--eval-check`, `--self-test`).
