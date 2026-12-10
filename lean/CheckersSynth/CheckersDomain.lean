import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant
import GenericSFE.Algebra

/-!
# `CheckersSynth.CheckersDomain`

Thin domain adapter plugging `CheckersCore.{State, Transition, Invariant}` into
the completely domain-agnostic `GenericSFE` typeclasses (`SymbolicMaskDomain`,
`SymbolicPredDomain`, `SymbolicPolicyDomain`).

Contains ONLY raw `CheckersCore` primitives (`blackMask`, `whiteMask`,
`kingsMask`) and raw combinators (`not`, `shift`, `diagRay`, `and`, `or`,
`isEmpty`, `popcountOdd`, `firstLegalMoveFrom`, `orElse`, `ite`) — ZERO
hand-coded checkers tactics (`no safeQuietFrom`, `no dc_shuttle`, `no REGIONS`).
-/

namespace CheckersSynth

open CheckersCore
open GenericSFE

def allDiagonals : List Diagonal :=
  [.northWest, .northEast, .southWest, .southEast]

def diagCode (d : Diagonal) : Nat := d.toDir.toNat

def diagShortName : Diagonal → String
  | .northWest => "nw"
  | .northEast => "ne"
  | .southWest => "sw"
  | .southEast => "se"

/-- Build a complete fallback `PolicyExpr` over all 4 directions (`firstLegalJump`
first, then `firstLegalMoveFrom .blackMask d false` in `dirOrder`). -/
def mkFallbackChain (dirOrder : List Diagonal) : PolicyExpr :=
  let quietChain :=
    match dirOrder.reverse with
    | [] => .firstLegalMoveFrom .blackMask .northWest false
    | last :: rest =>
        rest.foldl (fun acc d => .orElse (.firstLegalMoveFrom .blackMask d false) acc)
          (.firstLegalMoveFrom .blackMask last false)
  .orElse .firstLegalJump quietChain

/-- Prepend a single grounded-mask `firstLegalMoveFrom` selector before a
complete fallback chain. -/
def mkMaskLeaf (fromMask : MaskExpr) (dir : Diagonal) (fallback : PolicyExpr) : PolicyExpr :=
  .orElse .firstLegalJump (.orElse (.firstLegalMoveFrom (.and .blackMask fromMask) dir false) fallback)

/-- Raw `CheckersCore` bitboard algebra (`SymbolicMaskDomain`). -/
instance checkersMaskDomain : SymbolicMaskDomain BoardState MaskExpr where
  baseMasks :=
    [ { name := "blk", expr := .blackMask, cost := 1 }
    , { name := "wht", expr := .whiteMask, cost := 1 }
    , { name := "kng", expr := .kingsMask, cost := 1 } ]
  unaryOps :=
    [ { name := "not", apply := MaskExpr.not, cost := 1 } ] ++
    (allDiagonals.map fun d =>
      { name := s!"sh_{diagShortName d}", apply := MaskExpr.shift d, cost := 2 }) ++
    (allDiagonals.map fun d =>
      { name := s!"ray_{diagShortName d}", apply := MaskExpr.diagRay d, cost := 2 })
  binaryOps :=
    [ { name := "and", apply := MaskExpr.and, cost := 1 }
    , { name := "or",  apply := MaskExpr.or,  cost := 1 } ]
  constMask? := some (fun u => MaskExpr.const (BitVec.ofNat 32 u.toNat))
  evalMask   := fun m s => UInt32.ofNat (m.eval s).toNat
  beqMask    := fun a b => a == b

/-- Raw `CheckersCore` predicate lifter (`SymbolicPredDomain`). -/
instance checkersPredDomain : SymbolicPredDomain BoardState MaskExpr BitboardExpr where
  liftMask :=
    [ ("empty",    fun m => .isEmpty m)
    , ("nonempty", fun m => .notE (.isEmpty m))
    , ("odd",      fun m => .popcountOdd m)
    , ("even",     fun m => .notE (.popcountOdd m)) ]
  combineAnd  := BitboardExpr.andE
  negPred     := BitboardExpr.notE
  defaultPred := .notE (.isEmpty .blackMask)
  evalPred    := fun p s => p.eval s
  beqPred     := fun a b => a == b

/-- Raw `CheckersCore` policy algebra (`SymbolicPolicyDomain`). -/
instance checkersPolicyDomain :
    SymbolicPolicyDomain BoardState AtomicMove MaskExpr BitboardExpr PolicyExpr where
  defaultPolicy := mkFallbackChain allDiagonals
  baseLeaves :=
    allDiagonals.map fun lead =>
      mkFallbackChain (lead :: allDiagonals.filter (· != lead))
  maskLeaves := fun m =>
    let fb := mkFallbackChain allDiagonals
    allDiagonals.map fun d => mkMaskLeaf m d fb
  mkIte         := PolicyExpr.ite
  evalPolicy    := fun pi s => pi.select isLegal s
  isLegalAction := isLegal
  beqAction     := fun a b => a == b
  beqPolicy     := fun a b => a == b

/-- All legal atomic moves from `s`, directly using `CheckersCore.Transition.isLegal`. -/
def legalAtomicMoves (s : BoardState) : List AtomicMove :=
  let jumps := allSquares.flatMap fun sq =>
    allDirBits.filterMap fun d =>
      let m : AtomicMove := { fromSq := sq, dir := d, isJump := true }
      if isLegal s m then some m else none
  if !jumps.isEmpty then jumps
  else
    allSquares.flatMap fun sq =>
      allDirBits.filterMap fun d =>
        let m : AtomicMove := { fromSq := sq, dir := d, isJump := false }
        if isLegal s m then some m else none

/-- Pure fuel-bounded full-turn successor expansion directly over
`CheckersCore.Transition.apply`. -/
def fullTurnSuccessorsAux : Nat → BoardState → List BoardState
  | 0, _ => []
  | fuel + 1, s =>
      (legalAtomicMoves s).flatMap fun m =>
        let nxt := apply s m
        if nxt.midJump then fullTurnSuccessorsAux fuel nxt else [nxt]

def fullTurnSuccessors (s : BoardState) : List BoardState :=
  fullTurnSuccessorsAux 12 s

end CheckersSynth
