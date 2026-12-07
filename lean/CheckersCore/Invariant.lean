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
Row-parity edge-masked diagonal shift parameters over the 32 playable dark
squares. Even rows (`0,2,4,6`, mask `0x0F0F0F0F`) and odd rows (`1,3,5,7`,
mask `0xF0F0F0F0`) use different bit offsets (`3`, `4`, or `5`) and mask out
board edges (`row 0`/`row 7` and `col 0` on odd rows / `col 3` on even rows)
so a diagonal shift never wraps across a board edge. Exact equivalence with
`CheckersCore.Transition.stepTarget` is proved in `CheckersCore.Theorems`
without importing `Transition.lean` here (Stratum 2).
-/
def Diagonal.maskA : Diagonal → BitVec 32
  | .northWest => 0x0F0F0F0F#32
  | .northEast => 0x07070707#32
  | .southWest => 0x0F0F0F00#32
  | .southEast => 0x07070700#32

/-- Primary bit-shift magnitude applied to `b &&& d.maskA`. -/
def Diagonal.shiftAmtA : Diagonal → Nat
  | .northWest => 4
  | .northEast => 5
  | .southWest => 4
  | .southEast => 3

/-- Secondary source-square mask (odd-row playable squares not edge-blocked). -/
def Diagonal.maskB : Diagonal → BitVec 32
  | .northWest => 0x00E0E0E0#32
  | .northEast => 0x00F0F0F0#32
  | .southWest => 0xE0E0E0E0#32
  | .southEast => 0xF0F0F0F0#32

/-- Secondary bit-shift magnitude applied to `b &&& d.maskB`. -/
def Diagonal.shiftAmtB : Diagonal → Nat
  | .northWest => 3
  | .northEast => 4
  | .southWest => 5
  | .southEast => 4

/-- Whether `d` shifts toward higher square indices (`<<<`) or lower (`>>>`). -/
def Diagonal.shiftLeft : Diagonal → Bool
  | .northWest => true
  | .northEast => true
  | .southWest => false
  | .southEast => false

/-- Exact edge-masked diagonal bit-shift of a 32-bit occupancy mask. -/
def Diagonal.shift (d : Diagonal) (b : BitVec 32) : BitVec 32 :=
  if d.shiftLeft then
    ((b &&& d.maskA) <<< d.shiftAmtA) ||| ((b &&& d.maskB) <<< d.shiftAmtB)
  else
    ((b &&& d.maskA) >>> d.shiftAmtA) ||| ((b &&& d.maskB) >>> d.shiftAmtB)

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
  | isMidJump
  | isBlackTurn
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
  | .isMidJump, s => s.midJump
  | .isBlackTurn, s => s.turn == .black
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

/-- Initiation: the designated start state is structurally valid and satisfies
the invariant induced by `h`. -/
def Initiation (h : HybridProof) (start : BoardState) : Prop :=
  ValidState start = true ∧ h.invariant start = true

/-- Safety: every structurally valid Black-turn state covered by the invariant
is not already a loss for Black — the invariant never certifies an already-lost
Black position as "still drawing", while permitting Black to win by capturing
White's last piece (where White has no pieces on White's turn). -/
def Safety (h : HybridProof) : Prop :=
  ∀ s, ValidState s = true → h.invariant s = true → s.turn = .black → isLoss s = false

/-- `BlackClosure`: from every structurally valid Black-turn state inside the
invariant, the Skolem policy `h.policy.select s` is a **witnessed legal move**
whose resulting state `s'` stays inside the invariant. Requiring `∃ s', Step ...`
rules out vacuous closure over blocked/stalemated positions (which are immediate
losses in English draughts). -/
def BlackClosure (h : HybridProof) (Step : StepRel) : Prop :=
  ∀ s, ValidState s = true → h.invariant s = true → s.turn = .black →
    ∃ s', Step s (h.policy.select s) s' ∧ h.invariant s' = true

/-- `WhiteClosure`: from every structurally valid White-turn state inside the
invariant, every legal step out of `s` lands back inside the invariant — White
has no legal move that escapes `I` (and if White has zero legal moves, White
has lost and closure holds vacuously). -/
def WhiteClosure (h : HybridProof) (Step : StepRel) : Prop :=
  ∀ s m s', ValidState s = true → h.invariant s = true → s.turn = .white →
    Step s m s' → h.invariant s' = true

/-- `HybridClosure`: the combined `alternating-closure` obligation for a
`HybridProof` against a given abstract `Step` relation — both
`BlackClosure` and `WhiteClosure` hold. -/
def HybridClosure (h : HybridProof) (Step : StepRel) : Prop :=
  BlackClosure h Step ∧ WhiteClosure h Step

end CheckersCore
