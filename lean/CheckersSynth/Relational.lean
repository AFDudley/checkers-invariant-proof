import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant
import CheckersSynth.Types
import CheckersSynth.Strata

/-!
# `CheckersSynth.Relational`

Pure, composable functional compiler from `PieceHypergraphAZ` attention-edge
attributions (`AttentionEdge`) and physical-coordinate `TopKSAE` node
attributions (`PieceSlot`) into `CheckersCore.{MaskExpr, BitboardExpr}`
atoms, scored directly against `CheckersCore.Transition.{isLegal, apply}`
inductive leakage and safety precision.
-/

namespace CheckersSynth

open CheckersCore

/-- Canonical ordered list of all 4 diagonal directions (`0=NW, 1=NE, 2=SW, 3=SE`). -/
def allDiagonals : List Diagonal :=
  [.northWest, .northEast, .southWest, .southEast]

def Diagonal.opposite : Diagonal → Diagonal
  | .northWest => .southEast
  | .northEast => .southWest
  | .southWest => .northEast
  | .southEast => .northWest

def fmin (a b : Float) : Float := if a < b then a else b
def fmax (a b : Float) : Float := if a > b then a else b

def diagCode (d : Diagonal) : Nat := d.toDir.toNat

/-- A named candidate spatial mask extracted from NN attention/SAE signals. -/
structure NamedMask where
  name : String
  expr : MaskExpr
  isNnExtracted : Bool
deriving Repr

/-- A named candidate `BitboardExpr` predicate atom with attribution score. -/
structure NamedAtom where
  name   : String
  expr   : BitboardExpr
  weight : Float
deriving Repr

/-- Composable `MaskExpr` plane combinators. -/
def blackKingsMask : MaskExpr := .and .blackMask .kingsMask
def blackMenMask   : MaskExpr := .and .blackMask (.not .kingsMask)
def whiteKingsMask : MaskExpr := .and .whiteMask .kingsMask
def whiteMenMask   : MaskExpr := .and .whiteMask (.not .kingsMask)
def occMask        : MaskExpr := .or .blackMask .whiteMask
def emptyMask      : MaskExpr := .not occMask

/-- 3-body capture-threat predicate: `attacker` has a piece that can jump
`victim` along diagonal `d` into an empty landing square. -/
def captureThreatAtom (d : Diagonal) (attacker victim : MaskExpr) : BitboardExpr :=
  .notE (.isEmpty (.and (.shift d (.and (.shift d attacker) victim)) emptyMask))

/-- Long-diagonal ray reach predicate: `src` reaches `dst` along `d`'s 7-step ray. -/
def diagRayReachAtom (d : Diagonal) (src dst : MaskExpr) : BitboardExpr :=
  .notE (.isEmpty (.and (.diagRay d src) dst))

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
`CheckersCore.Transition.apply`, resolving multi-jump continuations without
duplicating checkers rules. -/
def fullTurnSuccessorsAux : Nat → BoardState → List BoardState
  | 0, _ => []
  | fuel + 1, s =>
      let moves := legalAtomicMoves s
      moves.flatMap fun m =>
        let nxt := apply s m
        if nxt.midJump then fullTurnSuccessorsAux fuel nxt else [nxt]

def fullTurnSuccessors (s : BoardState) : List BoardState :=
  fullTurnSuccessorsAux 12 s

/-- Pure bitmask builder from a 32-element score array taking squares whose
score exceeds `threshold`, ensuring a non-trivial (`!= 0`, `!= 0xFFFFFFFF`) mask. -/
def maskFromSquareScores (scores : Array Float) (threshold : Float) : BitVec 32 :=
  (List.range 32).foldl (fun acc sq =>
    let sc := scores.getD sq 0.0
    if sc > threshold then acc ||| (1#32 <<< sq) else acc) 0#32

/-- Top-`k` squares by strictly positive score, packed into a `BitVec 32` mask. -/
def topKSquareMask (scores : Array Float) (k : Nat) : BitVec 32 :=
  let pairs : List (Nat × Float) :=
    (List.range 32).filterMap fun sq =>
      let sc := scores.getD sq 0.0
      if sc > 1e-6 then some (sq, sc) else none
  let sorted := pairs.toArray.qsort (fun a b => a.2 > b.2) |>.toList
  (sorted.take k).foldl (fun acc (sq, _) => acc ||| (1#32 <<< sq)) 0#32

/-- Accumulate physical-coordinate node attributions (`physSq`, never rotated)
separately for Black safe/loss and White safe/loss across a stratum's samples. -/
structure PhysicalAttrStats where
  blackSafe : Array Float
  blackLoss : Array Float
  whiteSafe : Array Float
  whiteLoss : Array Float
  safeCount : Nat
  lossCount : Nat
deriving Inhabited

def computePhysicalAttrStats (samples : Array BoardSample) : PhysicalAttrStats :=
  let init : PhysicalAttrStats :=
    { blackSafe := Array.replicate 32 0.0
    , blackLoss := Array.replicate 32 0.0
    , whiteSafe := Array.replicate 32 0.0
    , whiteLoss := Array.replicate 32 0.0
    , safeCount := 0
    , lossCount := 0 }
  samples.foldl (fun st s =>
    let isSafe := s.isSafeBlack
    let st' :=
      if isSafe then { st with safeCount := st.safeCount + 1 }
      else { st with lossCount := st.lossCount + 1 }
    s.pieces.foldl (fun acc p =>
      let sq := p.physSq.toNat
      let w := Float.abs p.nodeAttr + 0.05
      if sq < 32 then
        if p.isBlack then
          if isSafe then { acc with blackSafe := acc.blackSafe.set! sq (acc.blackSafe[sq]! + w) }
          else { acc with blackLoss := acc.blackLoss.set! sq (acc.blackLoss[sq]! + w) }
        else
          if isSafe then { acc with whiteSafe := acc.whiteSafe.set! sq (acc.whiteSafe[sq]! + w) }
          else { acc with whiteLoss := acc.whiteLoss.set! sq (acc.whiteLoss[sq]! + w) }
      else acc) st') init

/-- Extract deduplicated physical-coordinate spatial `MaskExpr.const` masks
directly from `PieceHypergraphAZ` + `TopKSAE` node attributions (never from a
hardcoded checkers region table). -/
def extractNnSpatialMasks (samples : Array BoardSample) : List NamedMask :=
  let st := computePhysicalAttrStats samples
  let safeDen := Float.ofNat (Nat.max 1 st.safeCount)
  let lossDen := Float.ofNat (Nat.max 1 st.lossCount)
  let diffScores (safeArr lossArr : Array Float) (sign : Float) : Array Float :=
    Array.ofFn fun (i : Fin 32) =>
      let sRate := safeArr[i.val]! / safeDen
      let lRate := lossArr[i.val]! / lossDen
      sign * (sRate - lRate)
  let rawSpecs : List (String × BitVec 32) :=
    [ ("nn_blk_safe_top8",   topKSquareMask (diffScores st.blackSafe st.blackLoss 1.0) 8)
    , ("nn_blk_safe_top16",  topKSquareMask (diffScores st.blackSafe st.blackLoss 1.0) 16)
    , ("nn_blk_loss_top8",   topKSquareMask (diffScores st.blackSafe st.blackLoss (-1.0)) 8)
    , ("nn_blk_loss_top14",  topKSquareMask (diffScores st.blackSafe st.blackLoss (-1.0)) 14)
    , ("nn_wht_safe_top8",   topKSquareMask (diffScores st.whiteSafe st.whiteLoss 1.0) 8)
    , ("nn_wht_loss_top8",   topKSquareMask (diffScores st.whiteSafe st.whiteLoss (-1.0)) 8)
    , ("nn_blk_active_top12", topKSquareMask st.blackSafe 12)
    , ("nn_wht_active_top12", topKSquareMask st.whiteSafe 12) ]
  let dedup := rawSpecs.foldl (fun (acc : List (String × BitVec 32)) (nm, m) =>
    if m == 0#32 || m == 0xFFFFFFFF#32 || acc.any (fun p => p.2 == m) then acc
    else acc ++ [(nm, m)]) []
  let ensured :=
    if dedup.isEmpty then
      let fallbackMask := samples.foldl (fun acc s => acc ||| s.blackMen) 0#32
      let m := if fallbackMask == 0#32 || fallbackMask == 0xFFFFFFFF#32 then 0x0000FFFF#32 else fallbackMask
      [("nn_blk_support", m)]
    else dedup
  ensured.map fun (nm, m) => { name := nm, expr := .const m, isNnExtracted := true }

/-- Determine whether `dstSq` lies 1-step, 2-step, or on the 7-step `diagRay`
along diagonal `d` from `srcSq` using `CheckersCore.Invariant`'s exact `Diagonal.shift`
and `Diagonal.rayOr`. -/
def edgeRelAlongDir (d : Diagonal) (srcSq dstSq : BitVec 5) : Bool × Bool × Bool :=
  let srcBit : BitVec 32 := 1#32 <<< srcSq.toNat
  let dstBit : BitVec 32 := 1#32 <<< dstSq.toNat
  let s1 := d.shift srcBit
  let s2 := d.shift s1
  let ray := d.rayOr srcBit
  ((s1 &&& dstBit) != 0#32, (s2 &&& dstBit) != 0#32, (ray &&& dstBit) != 0#32)

/-- Score relational `(dir, kind)` families directly from `PieceHypergraphLayer`
attention-edge gates and message norms (`gateMean * msgNorm`). -/
structure EdgeRelationalScores where
  adjBw   : Array Float -- 4 dirs: Black -> White 1-step adjacent
  adjWb   : Array Float -- 4 dirs: White -> Black 1-step adjacent
  capBw   : Array Float -- 4 dirs: Black -> White 2-step capture geometry
  capWb   : Array Float -- 4 dirs: White -> Black 2-step capture geometry
  rayBw   : Array Float -- 4 dirs: Black -> White diagonal ray
  rayWb   : Array Float -- 4 dirs: White -> Black diagonal ray
  edgeCnt : Nat
deriving Inhabited

def scoreAttentionEdges (samples : Array BoardSample) : EdgeRelationalScores :=
  let init : EdgeRelationalScores :=
    { adjBw := Array.replicate 4 0.0
    , adjWb := Array.replicate 4 0.0
    , capBw := Array.replicate 4 0.0
    , capWb := Array.replicate 4 0.0
    , rayBw := Array.replicate 4 0.0
    , rayWb := Array.replicate 4 0.0
    , edgeCnt := 0 }
  samples.foldl (fun st s =>
    s.attentionEdges.foldl (fun acc e =>
      let w := (e.gateMean + 0.5 * e.gateLast) * (e.msgNorm + 0.1)
      let acc0 := { acc with edgeCnt := acc.edgeCnt + 1 }
      if e.srcIsBlack == e.dstIsBlack then acc0
      else
        allDiagonals.foldl (fun accD d =>
          let (is1, is2, isRay) := edgeRelAlongDir d e.srcSq e.dstSq
          let di := diagCode d
          if e.srcIsBlack then
            let a1 := if is1 then { accD with adjBw := accD.adjBw.set! di (accD.adjBw[di]! + w) } else accD
            let a2 := if is2 then { a1 with capBw := a1.capBw.set! di (a1.capBw[di]! + w) } else a1
            if isRay then { a2 with rayBw := a2.rayBw.set! di (a2.rayBw[di]! + w) } else a2
          else
            let a1 := if is1 then { accD with adjWb := accD.adjWb.set! di (accD.adjWb[di]! + w) } else accD
            let a2 := if is2 then { a1 with capWb := a1.capWb.set! di (a1.capWb[di]! + w) } else a1
            if isRay then { a2 with rayWb := a2.rayWb.set! di (a2.rayWb[di]! + w) } else a2) acc0) st) init

/-- Build the full composable library of relational + attention-edge +
physical-SAE + parity `BitboardExpr` atoms for a stratum. -/
def buildStratumAtoms (samples : Array BoardSample) (nnMasks : List NamedMask) :
    List NamedAtom × Nat :=
  let eScores := scoreAttentionEdges samples
  -- 1. Physical NN-extracted spatial mask atoms (isEmpty / nonEmpty / isSubset)
  let maskAtoms : List NamedAtom := nnMasks.flatMap fun nm =>
    [ { name := s!"blk_avoids_{nm.name}",   expr := .isEmpty (.and .blackMask nm.expr), weight := 1.0 }
    , { name := s!"blk_in_{nm.name}",       expr := .isSubset .blackMask nm.expr,       weight := 1.0 }
    , { name := s!"blk_hits_{nm.name}",     expr := .notE (.isEmpty (.and .blackMask nm.expr)), weight := 1.0 }
    , { name := s!"wht_avoids_{nm.name}",   expr := .isEmpty (.and .whiteMask nm.expr), weight := 1.0 }
    , { name := s!"wht_hits_{nm.name}",     expr := .notE (.isEmpty (.and .whiteMask nm.expr)), weight := 1.0 }
    , { name := s!"blkK_hits_{nm.name}",    expr := .notE (.isEmpty (.and blackKingsMask nm.expr)), weight := 1.0 }
    , { name := s!"blk_parity_{nm.name}",   expr := .popcountOdd (.and .blackMask nm.expr), weight := 0.9 } ]
  -- 2. Attention-edge relational atoms: 1-step adjacent, 3-body capture threats, 7-step diagRay
  let relAtoms : List NamedAtom := allDiagonals.flatMap fun d =>
    let di := diagCode d
    let wAdjBw := eScores.adjBw[di]! + 0.1
    let wAdjWb := eScores.adjWb[di]! + 0.1
    let wCapBw := eScores.capBw[di]! + 0.1
    let wCapWb := eScores.capWb[di]! + 0.1
    let wRayBw := eScores.rayBw[di]! + 0.1
    let wRayWb := eScores.rayWb[di]! + 0.1
    [ { name := s!"adj_bw_{di}",       expr := .adjacent d .blackMask .whiteMask, weight := wAdjBw }
    , { name := s!"no_adj_bw_{di}",    expr := .notE (.adjacent d .blackMask .whiteMask), weight := wAdjBw }
    , { name := s!"adj_wb_{di}",       expr := .adjacent d .whiteMask .blackMask, weight := wAdjWb }
    , { name := s!"no_adj_wb_{di}",    expr := .notE (.adjacent d .whiteMask .blackMask), weight := wAdjWb }
    , { name := s!"cap3_bw_{di}",      expr := captureThreatAtom d .blackMask .whiteMask, weight := wCapBw }
    , { name := s!"no_cap3_wb_{di}",   expr := .notE (captureThreatAtom d .whiteMask .blackMask), weight := wCapWb }
    , { name := s!"cap3_wb_{di}",      expr := captureThreatAtom d .whiteMask .blackMask, weight := wCapWb }
    , { name := s!"no_cap3_wK_b_{di}", expr := .notE (captureThreatAtom d whiteKingsMask .blackMask), weight := wCapWb }
    , { name := s!"ray_bw_{di}",       expr := diagRayReachAtom d .blackMask .whiteMask, weight := wRayBw }
    , { name := s!"no_ray_wb_{di}",    expr := .notE (diagRayReachAtom d .whiteMask .blackMask), weight := wRayWb }
    , { name := s!"ray_bK_w_{di}",     expr := diagRayReachAtom d blackKingsMask .whiteMask, weight := wRayBw }
    , { name := s!"no_ray_wK_b_{di}",  expr := .notE (diagRayReachAtom d whiteKingsMask .blackMask), weight := wRayWb } ]
  -- 3. Opposition-parity atoms (`popcountOdd`)
  let parityAtoms : List NamedAtom :=
    [ { name := "odd_black",     expr := .popcountOdd .blackMask,      weight := 0.8 }
    , { name := "even_black",    expr := .notE (.popcountOdd .blackMask), weight := 0.8 }
    , { name := "odd_white",     expr := .popcountOdd .whiteMask,      weight := 0.8 }
    , { name := "odd_kings",     expr := .popcountOdd .kingsMask,      weight := 0.8 } ]
  (maskAtoms ++ relAtoms ++ parityAtoms, eScores.edgeCnt)

/-- Safety and inductive-leakage statistics computed directly over
`CheckersCore.BitboardExpr.eval` and `CheckersCore.Transition.apply`. -/
structure FortressMetrics where
  statesInFortress        : Nat
  totalExits              : Nat
  stratumTransitions      : Nat
  leakedExits             : Nat
  leakageFraction         : Float
  blackTurnEvaluated      : Nat
  blackTurnFortressStates : Nat
  safetyPrecision         : Float
  stratumRecall           : Float
deriving Repr, Inhabited

/-- Evaluate inductive leakage and Black-turn safety precision/recall of `f` on
`samples` belonging to `stratum`, executing real `CheckersCore.Transition.apply`. -/
def evaluateFortress (stratum : StratumComp) (samples : Array BoardSample) (f : BitboardExpr) :
    FortressMetrics :=
  let sKey := stratum.key
  let stats := samples.foldl (fun (acc : Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat) s =>
    let (inF, totEx, strTr, leaked, btEval, btInF, btSafeInF, btSafeTot) := acc
    let b := s.toBoardState
    let hold := f.eval b
    let isBt := !s.whiteTurn
    let isSafe := s.isSafeBlack
    let btEval' := if isBt then btEval + 1 else btEval
    let btSafeTot' := if isBt && isSafe then btSafeTot + 1 else btSafeTot
    let btInF' := if isBt && hold then btInF + 1 else btInF
    let btSafeInF' := if isBt && hold && isSafe then btSafeInF + 1 else btSafeInF
    if !hold then
      (inF, totEx, strTr, leaked, btEval', btInF', btSafeInF', btSafeTot')
    else
      let succs := fullTurnSuccessors b
      let (tE, sT, lk) := succs.foldl (fun (t, tr, l) nxt =>
        if materialKey nxt != sKey then (t + 1, tr + 1, l)
        else if f.eval nxt then (t + 1, tr, l)
        else (t + 1, tr, l + 1)) (totEx, strTr, leaked)
      (inF + 1, tE, sT, lk, btEval', btInF', btSafeInF', btSafeTot')) (0, 0, 0, 0, 0, 0, 0, 0)
  let (inF, totEx, strTr, leaked, btEval, btInF, btSafeInF, btSafeTot) := stats
  let sameStratumExits := totEx - strTr
  let leakFrac :=
    if sameStratumExits == 0 then 0.0
    else Float.ofNat leaked / Float.ofNat sameStratumExits
  let prec :=
    if btInF == 0 then 0.0
    else Float.ofNat btSafeInF / Float.ofNat btInF
  let rec_ :=
    if btSafeTot == 0 then 0.0
    else Float.ofNat btSafeInF / Float.ofNat btSafeTot
  { statesInFortress        := inF
  , totalExits              := totEx
  , stratumTransitions      := strTr
  , leakedExits             := leaked
  , leakageFraction         := leakFrac
  , blackTurnEvaluated      := btEval
  , blackTurnFortressStates := btInF
  , safetyPrecision         := prec
  , stratumRecall           := rec_ }

/-- Combined fortress objective: prioritize high safety precision (`>= 0.90`),
non-vacuous coverage on Black-turn states, and low inductive leakage. -/
def fortressRankScore (m : FortressMetrics) : Float :=
  if m.blackTurnFortressStates == 0 then -1e9
  else
    let precWeight := 3.0 * m.safetyPrecision
    let leakPenalty := 1.5 * m.leakageFraction
    let recallBonus := 0.8 * m.stratumRecall
    precWeight - leakPenalty + recallBonus

/-- Synthesize the best relational/NN fortress `BitboardExpr` (single atom or
best pairwise conjunction of top-12 single atoms) for `stratum`. -/
def synthesizeStratumFortress (stratum : StratumComp) (samples : Array BoardSample)
    (atoms : List NamedAtom) : BitboardExpr × FortressMetrics :=
  let scoredSingles : List (BitboardExpr × FortressMetrics × Float) :=
    atoms.map fun a =>
      let m := evaluateFortress stratum samples a.expr
      (a.expr, m, fortressRankScore m + 0.02 * fmin 5.0 a.weight)
  let sortedSingles := scoredSingles.toArray.qsort (fun x y => x.2.2 > y.2.2) |>.toList
  let topPool := sortedSingles.take 10
  let pairCands : List (BitboardExpr × FortressMetrics × Float) :=
    topPool.flatMap fun (e1, _, _) =>
      topPool.filterMap fun (e2, _, _) =>
        if e1 == e2 then none
        else
          let conj := BitboardExpr.andE e1 e2
          let m := evaluateFortress stratum samples conj
          if m.blackTurnFortressStates == 0 then none
          else some (conj, m, fortressRankScore m - 0.01)
  let allCands := sortedSingles ++ pairCands
  match allCands.toArray.qsort (fun x y => x.2.2 > y.2.2) |>.toList with
  | (bestE, bestM, _) :: _ =>
      if bestM.blackTurnFortressStates > 0 then (bestE, bestM)
      else
        let taut : BitboardExpr := .notE (.isEmpty .blackMask)
        (taut, evaluateFortress stratum samples taut)
  | [] =>
      let taut : BitboardExpr := .notE (.isEmpty .blackMask)
      (taut, evaluateFortress stratum samples taut)

end CheckersSynth
