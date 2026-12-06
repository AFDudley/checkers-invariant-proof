# `cegar/` — Untrusted Bidirectional Hybrid CEGAR Shell

`docs/process.md` Layer 2 (Untrusted Accelerator & ML Shell). Python reference
port of `lean/CheckersCore/{State,Transition,Invariant}.lean` (`board.py`,
`bitboard_expr.py`) plus a CPU bidirectional-CEGAR driver (`hybrid_cegar.py`)
that distills candidate `BitboardExpr` fortresses (`distill.py`), samples real
6-piece-or-fewer states via self-play (`sampling.py`), and closes each
candidate's exit boundary against a depth-bounded minimax policy
(`policy.py`), writing `reports/cegar_6pc.json`. Nothing here enters the
trusted kernel (`lean/CheckersProofs/`, Bitwuzla) — every candidate this
module reports "closed" is an untrusted CEGAR finding, not a certified proof.
