# Checkers Invariant Proof

Neuro-symbolic hybrid formal proof compression for 4-, 6-, and 8-piece English checkers endgames.

## Thesis

Rather than memorizing exact endgame tablebases or attempting an unverified statistical heuristic, this project synthesizes a **hybrid formal invariant** $I(s) = F(s) \lor (s \in T)$ paired with a deterministic **Skolem move policy** $\pi(s)$:

- **$F(s)$**: compact `BitboardExpr` predicate ("verified fortress") distilled from AlphaZero-style value/policy ResNets + Sparse Autoencoders (SAEs).
- **$\pi(s)$**: deterministic `PolicyExpr` move selector reducing Alternating Closure to pure `QF_BV`.
- **$T$**: explicit finite exception table / proof tree closing only the exit boundary where White forces play outside $F$.

Every candidate proof is independently verified `unsat` by Bitwuzla and LRAT-checked inside Lean 4 (`bv_decide`) against one authoritative Lean 4.35.0 `CheckersCore` that also generates the vectorized CUDA/C++ engine (`cpp/generated/checkers_ir.cuh`) with a SHA-256 IR hash binding.

## Compute Fleet & Orchestration

- **Exophial coordinator & sole integrator:** `kelce` (Ryzen 9 7950X, RTX 5090 + RTX 5070, ~123 GiB usable RAM, 17 TB ZFS) — integration branch `integrated`.
- **Parallel CPU/SAT/baseline workers:** `arcade` (32 vCPU Xeon Gold 5416S, ~123 GiB usable RAM, 2.9 TB `/home`) and `marks` (Apple M4 Pro 14C, 64 GiB unified RAM).
- **Process & Invariants:** See `docs/process.md`, `glossary.md`, and `.exophial/invariants.ir.json`.
