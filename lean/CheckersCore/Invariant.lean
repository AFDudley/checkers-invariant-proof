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

/-- `diagRay`'s 7-step sliding union: `b` shifted by `d` once, twice, ...,
seven times (the longest a board-spanning diagonal ray can be), OR'd
together. Each step reuses the previous step's `let`-bound result (never a
fresh unshared copy of the whole shift chain per step), so the definition
is linear in the number of steps. -/
def Diagonal.rayOr (d : Diagonal) (b : BitVec 32) : BitVec 32 :=
  let s1 := d.shift b
  let s2 := d.shift s1
  let s3 := d.shift s2
  let s4 := d.shift s3
  let s5 := d.shift s4
  let s6 := d.shift s5
  let s7 := d.shift s6
  s1 ||| s2 ||| s3 ||| s4 ||| s5 ||| s6 ||| s7

/--
Typed bitmask sub-expression (`glossary.md` `bitboard-expr`, mask half):
evaluates to a `BitVec 32` occupancy mask drawn from a `BoardState`, closed
under bitwise combination, diagonal shift, and multi-step diagonal ray
union (`diagRay`, `Diagonal.rayOr`'s 7-step OR). Never a raw `Nat`/`String`
board encoding — every leaf reads one of `BoardState`'s own `BitVec 32`
fields (`jumperMask` reads the derived pinned-jumper bit, `0#32` when no
jump is mid-sequence).
-/
inductive MaskExpr where
  | blackMask
  | whiteMask
  | kingsMask
  | jumperMask
  | const (m : BitVec 32)
  | and (l r : MaskExpr)
  | or (l r : MaskExpr)
  | not (e : MaskExpr)
  | shift (d : Diagonal) (e : MaskExpr)
  | diagRay (d : Diagonal) (e : MaskExpr)
deriving DecidableEq, BEq, Repr

/-- Total evaluation of a `MaskExpr` against a `BoardState`. -/
def MaskExpr.eval : MaskExpr → BoardState → BitVec 32
  | .blackMask, s => s.blackMen
  | .whiteMask, s => s.whiteMen
  | .kingsMask, s => s.kings
  | .jumperMask, s => if s.midJump then squareBit s.jumperSq else 0#32
  | .const m, _ => m
  | .and l r, s => eval l s &&& eval r s
  | .or l r, s => eval l s ||| eval r s
  | .not e, s => ~~~(eval e s)
  | .shift d e, s => d.shift (eval e s)
  | .diagRay d e, s => d.rayOr (eval e s)

/--
`bitboard-expr` (`glossary.md`): strict typed AST of Boolean predicates over
a `BoardState`, built from `MaskExpr` masks via emptiness/subset tests,
closed-width (`BitVec 6`) bounded popcount thresholds, parity (`popcountOdd`)
tests, local diagonal-neighborhood tests, and Boolean combinators. Compiles
identically to Lean `bv_decide`, SMT-LIB2, and CUDA (`Codegen.lean`).
-/
inductive BitboardExpr where
  | isEmpty (e : MaskExpr)
  | isSubset (l r : MaskExpr)
  | popcountAtMost (bound : BitVec 6) (e : MaskExpr)
  | adjacent (d : Diagonal) (from_ to : MaskExpr)
  | isMidJump
  | isBlackTurn
  | andE (l r : BitboardExpr)
  | orE (l r : BitboardExpr)
  | notE (e : BitboardExpr)
  | popcountOdd (e : MaskExpr)
deriving DecidableEq, BEq, Repr

/-- Total evaluation of a `BitboardExpr` against a `BoardState`. -/
def BitboardExpr.eval : BitboardExpr → BoardState → Bool
  | .isEmpty e, s => MaskExpr.eval e s == 0#32
  | .isSubset l r, s => (MaskExpr.eval l s &&& ~~~(MaskExpr.eval r s)) == 0#32
  | .popcountAtMost bound e, s => Nat.ble (popcount32 (MaskExpr.eval e s)) bound.toNat
  | .adjacent d from_ to, s => (d.shift (MaskExpr.eval from_ s) &&& MaskExpr.eval to s) != 0#32
  | .isMidJump, s => s.midJump
  | .isBlackTurn, s => s.turn == .black
  | .andE l r, s => eval l s && eval r s
  | .orE l r, s => eval l s || eval r s
  | .notE e, s => !(eval e s)
  | .popcountOdd e, s => (popcount32 (MaskExpr.eval e s)) % 2 == 1

/-!
## `Spec`: ground lemmas for the empty mask (`diagRay_zero`, `popcountOdd_zero`)

Two closed, no-hypothesis sanity lemmas over the two constructors this
pebble adds, each provable purely by unfolding `eval` and computing on the
literal `0#32` mask — zero `sorry`, zero `native_decide`.
-/
namespace Spec

private theorem rayOr_zero (d : Diagonal) : d.rayOr 0#32 = 0#32 := by
  cases d <;> decide

/-- `MaskExpr.diagRay` of the constant-zero mask evaluates to `0#32` on
every board: `diagRay`'s 7-step shift union of an empty mask stays empty,
since no shift of `0#32` can ever set a bit. -/
theorem diagRay_zero (d : Diagonal) (s : BoardState) :
    MaskExpr.eval (MaskExpr.diagRay d (MaskExpr.const 0#32)) s = 0#32 := by
  simp [MaskExpr.eval, rayOr_zero]

private theorem popcount32_zero : popcount32 0#32 = 0 := by decide

/-- `BitboardExpr.popcountOdd` of the constant-zero mask evaluates to
`false` on every board: the empty mask has `popcount32 = 0`, which is
even. -/
theorem popcountOdd_zero (s : BoardState) :
    BitboardExpr.eval (BitboardExpr.popcountOdd (MaskExpr.const 0#32)) s = false := by
  simp [BitboardExpr.eval, MaskExpr.eval, popcount32_zero]

end Spec

/-- `Diagonal` rendered as the matching 2-bit direction code
(`northWest↦0`, `northEast↦1`, `southWest↦2`, `southEast↦3`) —
`Theorems.lean`'s `diagonal_shift_eq_stepTarget` proves this is the exact
geometric correspondence with `Transition.stepTarget`'s own direction
codes; restated here as raw bit patterns (not imported from
`Transition.lean`, Stratum 2 forbids that) so `PolicyExpr.firstLegalMoveFrom`
below can build a concrete `AtomicMove` without this file depending on
`Transition.lean`. -/
def Diagonal.toDir : Diagonal → BitVec 2
  | .northWest => 0#2
  | .northEast => 1#2
  | .southWest => 2#2
  | .southEast => 3#2

/-- All four 2-bit diagonal direction codes, independent of `Diagonal`'s own
enum order — used by `PolicyExpr.firstLegalJump`'s full-board scan. -/
def allDirBits : List (BitVec 2) := [0#2, 1#2, 2#2, 3#2]

/-- Canonical sentinel `AtomicMove`, used purely as a totality fallback by
the `PolicyExpr` move-selection combinators below when no candidate move
satisfies the supplied legality predicate. Never relied upon by any closure
proof: every obligation that invokes `select` carries its own non-vacuity
argument that a real candidate exists for the fortress in question. -/
def defaultMove : AtomicMove := { fromSq := 0#5, dir := 0#2, isJump := false }

/--
`policy-expr` (`glossary.md`): deterministic Skolem move-selector AST.
`choose` names a fixed move; `ite` branches on a `BitboardExpr` condition;
`firstLegalJump` scans every `(square, direction)` pair on the board for the
first jump a supplied legality predicate accepts; `firstLegalMoveFrom`
scans `fromMask`'s occupied squares (ascending) for the first `(square,
dir, isJump)` move the predicate accepts; `orElse` falls back to a second
`PolicyExpr` only when its primary choice is itself illegal. Evaluating a
`PolicyExpr` is the total function `PolicyExpr.select isLegalFn : BoardState
→ AtomicMove`, which is itself the Skolemization: it names one move rather
than asserting `∃ m, legal s m ∧ …`, eliminating that quantifier
alternation on Black's turn. `isLegalFn` is an abstract `BoardState →
AtomicMove → Bool` parameter (`Transition.lean`'s `isLegal` at every real
call site) so this file never imports `Transition.lean`.
-/
inductive PolicyExpr where
  | choose (m : AtomicMove)
  | ite (cond : BitboardExpr) (thenBranch elseBranch : PolicyExpr)
  | firstLegalJump
  | firstLegalMoveFrom (fromMask : MaskExpr) (dir : Diagonal) (isJump : Bool)
  | orElse (primary fallback : PolicyExpr)
deriving DecidableEq, BEq, Repr

/-- Total evaluation of a `PolicyExpr`, parameterized by a legality
predicate `isLegalFn`. Both scanning combinators fall back to `defaultMove`
(a totality sentinel, never relied upon as legal) when no candidate
matches. -/
def PolicyExpr.select (isLegalFn : BoardState → AtomicMove → Bool) :
    PolicyExpr → BoardState → AtomicMove
  | .choose m, _ => m
  | .ite cond t e, s => if cond.eval s then t.select isLegalFn s else e.select isLegalFn s
  | .firstLegalJump, s =>
      (allSquares.flatMap fun sq => allDirBits.map fun d => AtomicMove.mk sq d true)
        |>.find? (isLegalFn s) |>.getD defaultMove
  | .firstLegalMoveFrom fromMask dir isJump, s =>
      ((allSquares.filter (testSquare (fromMask.eval s))).map fun sq =>
          AtomicMove.mk sq dir.toDir isJump)
        |>.find? (isLegalFn s) |>.getD defaultMove
  | .orElse primary fallback, s =>
      let m := primary.select isLegalFn s
      if isLegalFn s m then m else fallback.select isLegalFn s

/--
`hybrid-proof` (`glossary.md`): a formally verified drawing witness
`(fortress, policy, tablebase, tablebasePolicy)`. `tablebase` is a finite,
serializable `List BoardState` (never an opaque `BoardState → Bool`
predicate) and `tablebasePolicy` a finite `List (BoardState × AtomicMove)`
Skolem continuation for each tablebase member, so the witness stays a
closed, inspectable value `Codegen.lean` can emit as concrete finite SMT
assertions rather than an un-compilable arbitrary function.
`HybridProof.invariant` is the induced `I(s) = F(s) ∨ (s ∈ T)` from
`glossary.md`'s `hybrid-proof` entry.
-/
structure HybridProof where
  fortress        : BitboardExpr
  policy          : PolicyExpr
  tablebase       : List BoardState
  tablebasePolicy : List (BoardState × AtomicMove)

/-- Number of boards in the finite tablebase `T`. -/
def HybridProof.tablebaseSize (h : HybridProof) : Nat := h.tablebase.length

/-- Whether `s` belongs to the finite tablebase `T`. -/
def HybridProof.inTablebase (h : HybridProof) (s : BoardState) : Bool :=
  h.tablebase.contains s

/-- The induced invariant `I` of a `HybridProof`: `F(s) ∨ (s ∈ T)`. -/
def HybridProof.invariant (h : HybridProof) (s : BoardState) : Bool :=
  h.fortress.eval s || h.inTablebase s

/-!
## `alternating-closure` obligations

Stated over an abstract one-ply step relation `Step : BoardState →
AtomicMove → BoardState → Prop` rather than `Transition.lean`'s concrete
`isLegal`/`apply` (Stratum 2 forbids that import): `Step s m s'` reads
"applying atomic move `m` to `s` is legal and yields `s'`". Every
obligation below also guards on `s.midJump = true → ∃ m s', Step s m s'`,
excluding phantom `midJump = true` states that satisfy `ValidState`
structurally but admit no real continuation under the concrete `Step`
relation plugged in. `Transition.lean` instantiates `Step` with its real
move semantics in a later pebble; every obligation below is stated once,
against whatever relation is plugged in.
-/

/-- A one-ply step relation, abstracted away from any concrete transition
semantics: `Step s m s'` reads "applying `m` to `s` is legal and yields
`s'`". -/
abbrev StepRel := BoardState → AtomicMove → BoardState → Prop

/-- Initiation: the designated start state is structurally valid and satisfies
the invariant induced by `h`. -/
def Initiation (h : HybridProof) (start : BoardState) : Prop :=
  ValidState start = true ∧ h.invariant start = true

/-- Safety: every structurally valid, non-phantom-`midJump` Black-turn state
covered by the invariant is not already a loss for Black and has a
witnessed legal move available — ruling out both 0-piece loss and
blocked/no-move loss, while permitting Black to win by capturing White's
last piece (where White has no pieces on White's turn, so this obligation
simply does not apply there). -/
def Safety (h : HybridProof) (Step : StepRel) : Prop :=
  ∀ s, ValidState s = true → (s.midJump = true → ∃ m s', Step s m s') →
    h.invariant s = true → s.turn = .black →
    ¬ isLoss s = true ∧ ∃ m s', Step s m s'

/-- `BlackClosure`: from every structurally valid, non-phantom-`midJump`
Black-turn state inside the invariant, the Skolem policy
`h.policy.select isLegalFn s` is a **witnessed legal move** whose resulting
state `s'` stays inside the invariant. Requiring `∃ s', Step ...` rules out
vacuous closure over blocked/stalemated positions (which are immediate
losses in English draughts). -/
def BlackClosure (h : HybridProof) (Step : StepRel)
    (isLegalFn : BoardState → AtomicMove → Bool) : Prop :=
  ∀ s, ValidState s = true → (s.midJump = true → ∃ m s', Step s m s') →
    h.invariant s = true → s.turn = .black →
    ∃ s', Step s (h.policy.select isLegalFn s) s' ∧ h.invariant s' = true

/-- `WhiteClosure`: from every structurally valid, non-phantom-`midJump`
White-turn state inside the invariant, every legal step out of `s` lands
back inside the invariant — White has no legal move that escapes `I` (and
if White has zero legal moves, White has lost and closure holds
vacuously). -/
def WhiteClosure (h : HybridProof) (Step : StepRel) : Prop :=
  ∀ s m s', ValidState s = true → (s.midJump = true → ∃ m s', Step s m s') →
    h.invariant s = true → s.turn = .white →
    Step s m s' → h.invariant s' = true

/-- `HybridClosure`: the combined `alternating-closure` obligation for a
`HybridProof` against a given abstract `Step` relation and legality
predicate `isLegalFn` — both `BlackClosure` and `WhiteClosure` hold. -/
def HybridClosure (h : HybridProof) (Step : StepRel)
    (isLegalFn : BoardState → AtomicMove → Bool) : Prop :=
  BlackClosure h Step isLegalFn ∧ WhiteClosure h Step

end CheckersCore
