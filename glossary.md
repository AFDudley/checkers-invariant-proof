# Glossary

Every public type in `lean/CheckersCore/` and every generated binding uses one
canonical term defined here (Stratum 0, `docs/process.md`).

| Term | Definition | Source |
|---|---|---|
| `checkers-core` | Single authoritative Lean 4.35.0 specification (`lean/CheckersCore/`) owning English draughts board types, atomic transitions, `BitboardExpr` IR, and deterministic codegen to SMT-LIB2 and CUDA/C++. | `docs/process.md` |
| `side` | Closed two-value player enum (`black` or `white`) identifying the side to move. | `docs/process.md` |
| `board-state` | Closed bitboard state record `(blackMen, whiteMen, kings : BitVec 32, turn : Side, midJump : Bool, jumperSq : BitVec 5)` over the 32 playable dark squares with atomic mid-jump factoring. | `docs/process.md` |
| `valid-state` | Closed structural validity predicate enforcing disjoint occupancy, at most 12 pieces per side, no unpromoted men on promotion ranks, and active-jumper consistency when `midJump` is true. | `docs/process.md` |
| `atomic-move` | Closed single-step or single-jump move record `(fromSq : BitVec 5, dir : BitVec 2, isJump : Bool)` factoring multi-jump turns into $O(1)$ bitvector transitions. | `docs/process.md` |
| `diagonal` | Closed four-value diagonal-direction enum (`northEast`, `northWest`, `southEast`, `southWest`) used by `MaskExpr.shift` and `BitboardExpr.adjacent`, and compiled to the matching `Transition.lean` 2-bit direction code. | `docs/process.md` |
| `mask-expr` | Typed `BitVec 32` bitmask sub-expression AST (`blackMask`/`whiteMask`/`kingsMask`/`jumperMask` leaves, bitwise combinators, diagonal shift) underlying `bitboard-expr`'s mask half. | `docs/process.md` |
| `step-rel` | Abstract one-ply step relation `BoardState → AtomicMove → BoardState → Prop` the `alternating-closure` obligations are stated against, instantiated by `Transition.lean`'s concrete `isLegal`/`apply` semantics without `Invariant.lean` importing `Transition.lean`. | `docs/process.md` |
| `bitboard-expr` | Strict typed AST over 32-bit bitvector operations (bitwise ops via `mask-expr`, closed-width `BitVec 6` bounded popcount, local neighborhood tests, Boolean combinators) compiled identically to Lean `bv_decide`, SMT-LIB2, and CUDA. | `docs/process.md` |
| `policy-expr` | Deterministic Skolem move selector AST mapping a `BoardState` to an `AtomicMove` (`choose`/`ite` plus the `firstLegalJump`/`firstLegalMoveFrom`/`orElse` symbolic combinators, parameterized by a legality predicate), eliminating $\exists m$ quantifier alternation on Black's turn. | `docs/process.md` |
| `hybrid-proof` | Formally verified drawing witness $(F, \pi, T)$ where $T$ is a finite `List BoardState` (with a matching `List (BoardState × AtomicMove)` Skolem continuation) and $I(s) = F(s) \lor (s \in T)$ satisfies `Initiation`, `Safety`, `BlackClosure`, and `WhiteClosure`. | `docs/process.md` |
| `alternating-closure` | Formal two-player invariance obligation requiring $\pi(s)$ to keep Black turns inside $I$ and every legal White move to remain inside $I$. | `docs/process.md` |
| `exit-boundary` | Set of legal successor states $s' \notin F$ reachable in one ply from $s \in F$ on White's turn or via $\pi(s)$ on Black's turn; must be closed by $T$. | `docs/process.md` |
| `inductive-leakage` | Size of the exit boundary induced by a candidate fortress predicate $F$, used to rank distilled SAE bitboard features instead of raw classification accuracy. | `docs/process.md` |
| `retrograde-oracle` | Exact WLD and distance-to-conversion tablebase generated from the Lean-emitted CUDA kernel (`cpp/generated/checkers_ir.cuh`), used solely as an untrusted training and CEGAR classification oracle outside the formal proof kernel. | `docs/process.md` |
