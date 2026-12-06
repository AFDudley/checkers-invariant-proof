import CheckersCore.State

/-!
# `CheckersCore.Invariant`

Transition-independent `alternating-closure` obligations (`docs/process.md`
Stratum 2): the closed `BitboardExpr`, `PolicyExpr`, and `HybridProof` types
(Stratum 1), and the `Initiation`, `Safety`, `BlackClosure`, `WhiteClosure`,
and `HybridClosure` invariant statements, all parameterized over an abstract
one-ply step relation so this file never imports `CheckersCore.Transition`.

Every public type here maps to a `glossary.md` entry: `bitboard-expr`,
`policy-expr`, `hybrid-proof`, and `alternating-closure`. `Transition.lean`
(a later pebble) instantiates the abstract step relation with its concrete
`isLegal`/`apply` semantics; `Theorems.lean` proves the instantiated
`HybridClosure` for committed witnesses. Nothing in this file depends on
that instantiation existing.
-/

namespace CheckersCore

/-- One of the four diagonal directions a checkers piece moves or jumps
along, used by `MaskExpr.shift` and `BitboardExpr.adjacent`. -/
inductive Diagonal where
  | northEast
  | northWest
  | southEast
  | southWest
deriving DecidableEq, Repr

/--
Structural diagonal bit-shift of a 32-bit mask. The shift amounts here are
a placeholder AST shape shared by Lean, SMT-LIB2, and CUDA codegen; the
row-parity correction that makes a shift land on the actual geometric
diagonal neighbor (rather than wrapping across a board edge) is validated
against `Transition.lean`'s real adjacency in a later pebble's theorems, not
here — `Invariant.lean` states obligations, it does not prove board
geometry.
-/
def Diagonal.shift (d : Diagonal) (b : BitVec 32) : BitVec 32 :=
  match d with
  | .northEast => b <<< 4
  | .northWest => b <<< 3
  | .southEast => b >>> 3
  | .southWest => b >>> 4

/--
Typed bitmask sub-expression (`glossary.md` `bitboard-expr`, mask half):
evaluates to a `BitVec 32` occupancy mask drawn from a `BoardState`, closed
under bitwise combination and diagonal shift. Never a raw `Nat`/`String`
board encoding — every leaf reads one of `BoardState`'s own `BitVec 32`
fields.
-/
inductive MaskExpr where
  | blackMask
  | whiteMask
  | kingsMask
  | const (m : BitVec 32)
  | and (l r : MaskExpr)
  | or (l r : MaskExpr)
  | not (e : MaskExpr)
  | shift (d : Diagonal) (e : MaskExpr)
deriving DecidableEq, Repr

/-- Total evaluation of a `MaskExpr` against a `BoardState`. -/
def MaskExpr.eval : MaskExpr → BoardState → BitVec 32
  | .blackMask, s => s.blackMen
  | .whiteMask, s => s.whiteMen
  | .kingsMask, s => s.kings
  | .const m, _ => m
  | .and l r, s => eval l s &&& eval r s
  | .or l r, s => eval l s ||| eval r s
  | .not e, s => ~~~(eval e s)
  | .shift d e, s => d.shift (eval e s)

/--
`bitboard-expr` (`glossary.md`): strict typed AST of Boolean predicates over
a `BoardState`, built from `MaskExpr` masks via emptiness/subset tests,
bounded popcount thresholds, local diagonal-neighborhood tests, Boolean
combinators, and an optional bounded `d`-ply quiescence wrapper. `quiesce`
carries its own `Nat` fuel so the AST shape is closed regardless of search
depth; compiles identically to Lean `bv_decide`, SMT-LIB2, and CUDA
(`Codegen.lean`, later pebble).
-/
inductive BitboardExpr where
  | isEmpty (e : MaskExpr)
  | isSubset (l r : MaskExpr)
  | popcountAtMost (bound : Nat) (e : MaskExpr)
  | adjacent (d : Diagonal) (from_ to : MaskExpr)
  | andE (l r : BitboardExpr)
  | orE (l r : BitboardExpr)
  | notE (e : BitboardExpr)
  | quiesce (fuel : Nat) (e : BitboardExpr)
deriving DecidableEq, Repr

/--
Total evaluation of a `BitboardExpr` against a `BoardState`. `quiesce`'s
`fuel` is carried but not recursed on here: a faithful multi-ply quiescence
evaluation needs `Transition.lean`'s step relation to generate the
intervening states, which Stratum 2 forbids this file from importing. The
later pebble that instantiates the abstract step relation (`Theorems.lean`
or `Codegen.lean`) gives `quiesce` its real bounded-lookahead semantics;
here it evaluates the wrapped expression directly against the current
state, a sound (if conservative) zero-ply reading that never claims a
multi-ply guarantee it has not been given the means to check.
-/
def BitboardExpr.eval : BitboardExpr → BoardState → Bool
  | .isEmpty e, s => MaskExpr.eval e s == 0#32
  | .isSubset l r, s => (MaskExpr.eval l s &&& ~~~(MaskExpr.eval r s)) == 0#32
  | .popcountAtMost bound e, s => Nat.ble (popcount32 (MaskExpr.eval e s)) bound
  | .adjacent d from_ to, s => (d.shift (MaskExpr.eval from_ s) &&& MaskExpr.eval to s) != 0#32
  | .andE l r, s => eval l s && eval r s
  | .orE l r, s => eval l s || eval r s
  | .notE e, s => !(eval e s)
  | .quiesce _fuel e, s => eval e s

/--
`policy-expr` (`glossary.md`): deterministic Skolem move-selector AST. Each
`ite` node queries a `BitboardExpr` condition against the current
`BoardState` and branches; every leaf is a concrete `AtomicMove`. Evaluating
a `PolicyExpr` is the total function `PolicyExpr.select : BoardState →
AtomicMove`, which is itself the Skolemization: it names one move rather
than asserting `∃ m, legal s m ∧ …`, eliminating that quantifier
alternation on Black's turn.
-/
inductive PolicyExpr where
  | choose (m : AtomicMove)
  | ite (cond : BitboardExpr) (thenBranch elseBranch : PolicyExpr)
deriving DecidableEq, Repr

/-- Total evaluation of a `PolicyExpr`: the concrete `AtomicMove` it
selects for a given `BoardState`. -/
def PolicyExpr.select : PolicyExpr → BoardState → AtomicMove
  | .choose m, _ => m
  | .ite cond t e, s => if cond.eval s then t.select s else e.select s

/--
`hybrid-proof` (`glossary.md`): a formally verified drawing witness
`(fortress, policy, tablebase)`. `tablebase` is a decidable membership
predicate — not a raw `List BoardState` — so the witness stays a closed
functional value no matter how the finite certified set `T` is represented
downstream. `HybridProof.invariant` is the induced `I(s) = F(s) ∨ (s ∈ T)`
from `glossary.md`'s `hybrid-proof` entry.
-/
structure HybridProof where
  fortress  : BitboardExpr
  policy    : PolicyExpr
  tablebase : BoardState → Bool

/-- The induced invariant `I` of a `HybridProof`: `F(s) ∨ (s ∈ T)`. -/
def HybridProof.invariant (h : HybridProof) (s : BoardState) : Bool :=
  h.fortress.eval s || h.tablebase s

/-!
## `alternating-closure` obligations

Stated over an abstract one-ply step relation `Step : BoardState →
AtomicMove → BoardState → Prop` rather than `Transition.lean`'s concrete
`isLegal`/`apply` (Stratum 2 forbids that import): `Step s m s'` reads
"applying atomic move `m` to `s` is legal and yields `s'`".
`Transition.lean` instantiates `Step` with its real move semantics in a
later pebble; every obligation below is stated once, against whatever
relation is plugged in.
-/

/-- A one-ply step relation, abstracted away from any concrete transition
semantics: `Step s m s'` reads "applying `m` to `s` is legal and yields
`s'`". -/
abbrev StepRel := BoardState → AtomicMove → BoardState → Prop

/-- Initiation: the designated start state already satisfies the invariant
induced by `h`. -/
def Initiation (h : HybridProof) (start : BoardState) : Prop :=
  h.invariant start = true

/-- Safety: every state the invariant covers is structurally valid and not
a loss for the side to move — the invariant never certifies an ill-formed
or already-lost position as "still drawing". -/
def Safety (h : HybridProof) : Prop :=
  ∀ s, h.invariant s = true → ValidState s = true ∧ isLoss s = false

/-- `BlackClosure`: on Black's turn, stepping by the policy's own selected
move from an invariant-satisfying state lands back inside the invariant —
`π(s)` never steers Black out of `I`. -/
def BlackClosure (h : HybridProof) (Step : StepRel) : Prop :=
  ∀ s s', h.invariant s = true → s.turn = .black →
    Step s (h.policy.select s) s' → h.invariant s' = true

/-- `WhiteClosure`: on White's turn, every legal step out of an
invariant-satisfying state lands back inside the invariant — White has no
legal move that escapes `I`. -/
def WhiteClosure (h : HybridProof) (Step : StepRel) : Prop :=
  ∀ s m s', h.invariant s = true → s.turn = .white →
    Step s m s' → h.invariant s' = true

/-- `HybridClosure`: the combined `alternating-closure` obligation for a
`HybridProof` against a given abstract `Step` relation — both
`BlackClosure` and `WhiteClosure` hold. -/
def HybridClosure (h : HybridProof) (Step : StepRel) : Prop :=
  BlackClosure h Step ∧ WhiteClosure h Step

end CheckersCore
