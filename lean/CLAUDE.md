# `lean/` — Authoritative Lean 4.35.0 Core & Proof Certificates

Owns `CheckersCore` (closed types, invariants, atomic English draughts transitions, validity/perft proofs, and deterministic codegen to `QF_BV` SMT-LIB2 and `cpp/generated/checkers_ir.cuh`) and `CheckersProofs` (LRAT-verified 4/6/8-piece slice proofs). Zero `sorry`; `#print axioms` must contain no `sorryAx`.
