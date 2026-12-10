# `lean/GenericSFE/` — Domain-Agnostic Symbolic Feature & Policy Extractor

Pure, polymorphic functional Lean 4 Symbolic Feature & Policy Extractor (`lake build GenericSFE`).

## Architectural Invariant (Enforced by the Build Graph)
- **ZERO domain knowledge:** No file in `lean/GenericSFE/` may import `CheckersCore`, `CheckersProofs`, or `CheckersSynth`. The extractor knows nothing about game boards, squares, pieces, or neural-network architectures.
- **Minimal two-sided interface (`Algebra.lean`):**
  1. From the neural network (grey-box): sparse entity-latent activations `z_k(e)` and action scores `Q(x, a)`.
  2. From any target domain: opaque algebraic primitives (`baseMasks`), combinators (`unaryOps`, `binaryOps`), predicate lifters (`liftMask`), and policy constructors (`baseLeaves`, `maskLeaves`, `mkIte`).
- **Clean compilation:** `autoImplicit := false`, zero `sorry`, zero `native_decide`.

## Modules
- `Algebra.lean` — minimal typeclasses (`SymbolicMaskDomain`, `SymbolicPredDomain`, `SymbolicPolicyDomain`) and grey-box NN sample types (`NnSample`, `EntityLatent`, `ActionScore`).
- `Grounding.lean` — domain-agnostic observational-equivalence enumeration and per-latent F1/IoU concept grounding (`z_k -> e_k`).
- `Compose.lean` — non-tautological invariant synthesis and VIPER advantage-weighted policy composition with disjoint held-out evaluation.
