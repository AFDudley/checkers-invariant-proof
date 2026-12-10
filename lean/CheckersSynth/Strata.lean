import CheckersCore.State
import CheckersSynth.Types

/-!
# `CheckersSynth.Strata`

Authoritative bottom-up material stratification for `2..4`-piece checkers
(`41` strata total: `4` two-piece, `12` three-piece, `25` four-piece),
ordered identically to `cegar/hybrid_cegar.py` and `reports/distill_4pc.json`.
-/

namespace CheckersSynth

open CheckersCore

structure StratumComp where
  orderIndex : Nat
  pieceCount : Nat
  blackMen   : Nat
  blackKings : Nat
  whiteMen   : Nat
  whiteKings : Nat
deriving DecidableEq, Repr, Inhabited

def StratumComp.sideLabel (kings men : Nat) : String :=
  match kings, men with
  | 0, m => s!"{m}M"
  | k, 0 => s!"{k}K"
  | k, m => s!"{k}K{m}M"

def StratumComp.label (s : StratumComp) : String :=
  s!"{StratumComp.sideLabel s.blackKings s.blackMen}v{StratumComp.sideLabel s.whiteKings s.whiteMen}"

def StratumComp.candidateId (s : StratumComp) : String :=
  let idx := if s.orderIndex < 10 then s!"0{s.orderIndex}" else s!"{s.orderIndex}"
  s!"stratum_{idx}_{s.label}"

/-- Canonical `(bm, bk, wm, wk)` key derived directly from `CheckersCore.popcount32`. -/
def materialKey (b : BoardState) : Nat × Nat × Nat × Nat :=
  let bk := popcount32 (b.blackMen &&& b.kings)
  let bm := popcount32 (b.blackMen &&& ~~~b.kings)
  let wk := popcount32 (b.whiteMen &&& b.kings)
  let wm := popcount32 (b.whiteMen &&& ~~~b.kings)
  (bm, bk, wm, wk)

def StratumComp.key (s : StratumComp) : Nat × Nat × Nat × Nat :=
  (s.blackMen, s.blackKings, s.whiteMen, s.whiteKings)

def StratumComp.matchesBoard (s : StratumComp) (b : BoardState) : Bool :=
  materialKey b == s.key

/-- Generate all `41` bottom-up material strata (`2`, `3`, `4` pieces) in the
exact canonical `(totalPieces, blackTotal, blackKings, whiteKings)` order. -/
def allMaterialStrata4pc : List StratumComp :=
  let raw : List (Nat × Nat × Nat × Nat × Nat) :=
    ([2, 3, 4]).flatMap fun total =>
      (List.range (total - 1)).flatMap fun bIdx =>
        let bt := bIdx + 1
        let wt := total - bt
        (List.range (bt + 1)).flatMap fun bk =>
          let bm := bt - bk
          (List.range (wt + 1)).map fun wk =>
            let wm := wt - wk
            (total, bm, bk, wm, wk)
  let indexed := raw.zip (List.range raw.length)
  indexed.map fun ((total, bm, bk, wm, wk), idx) =>
    { orderIndex := idx
    , pieceCount := total
    , blackMen   := bm
    , blackKings := bk
    , whiteMen   := wm
    , whiteKings := wk }

def findStratumForBoard (b : BoardState) : Option StratumComp :=
  let k := materialKey b
  allMaterialStrata4pc.find? (fun s => s.key == k)

end CheckersSynth
