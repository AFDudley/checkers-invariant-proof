import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant
import CheckersSynth.Types
import CheckersSynth.Strata
import CheckersSynth.Relational

/-!
# `CheckersSynth.Viper`

Pure functional **VIPER (value/advantage-weighted policy distillation) +
DAgger rollout** synthesizer directly over `CheckersCore.PolicyExpr`,
`CheckersCore.Transition.isLegal`, and `CheckersCore.Transition.apply`.

Instead of fitting an unweighted greedy tree over static square masks, every
Black-to-move board `s` is weighted by its NN 1-ply value-head advantage gap
`w(s) = max_a Q(s, a) - min_a Q(s, a)` (from `PieceHypergraphAZ`'s 98.1%-
accurate value head), and candidate leaf policies combine relational
`firstLegalMoveFrom` selectors (attention-edge diagonal rays, adjacent piece
evasion/engagement, kings vs. men, and physical NN masks) followed by a
complete direction fallback so `legal_move_rate` is always `1.0`.
-/

namespace CheckersSynth

open CheckersCore

/-- Lookup `Q(s, m)` for a move `m` in `s.actionsQ`, falling back to the minimum
`Q` on `s` if `m` is missing/illegal. -/
def actionQForMove (s : BoardSample) (m : AtomicMove) : Float :=
  match s.actionsQ.find? (fun aq => aq.move == m) with
  | some aq => aq.qVal
  | none =>
      s.actionsQ.foldl (fun acc aq => fmin acc aq.qVal) (-1.0)

/-- Best `Q_max(s)` across all legal actions on `s`. -/
def bestQOnSample (s : BoardSample) : Float :=
  if s.actionsQ.isEmpty then 0.0
  else s.actionsQ.foldl (fun acc aq => fmax acc aq.qVal) (-2.0)

/-- Effective VIPER weight for sample `s`: uses `advantageWeight` (`max Q - min Q`)
with a small tie-breaker floor `0.02` so even pure-draw strata still prefer the
NN's top move while tactical blunder states (`w ~ 1.0..2.0`) dominate splitting
50×–100× over arbitrary ties. -/
def viperWeight (s : BoardSample) : Float :=
  fmax 0.0 s.advantageWeight + 0.02

/-- Build a complete fallback chain over all 4 directions (`firstLegalJump`
first, then `firstLegalMoveFrom .blackMask d false` in `dirOrder`), ensuring
every Black-to-move board with a legal move selects a legal move. -/
def mkFallbackChain (dirOrder : List Diagonal) : PolicyExpr :=
  let quietChain :=
    match dirOrder.reverse with
    | [] => .firstLegalMoveFrom .blackMask .northWest false
    | last :: rest =>
        rest.foldl (fun acc d => .orElse (.firstLegalMoveFrom .blackMask d false) acc)
          (.firstLegalMoveFrom .blackMask last false)
  .orElse .firstLegalJump quietChain

/-- Prepend a relational `firstLegalMoveFrom` selector before a complete
fallback chain (always keeping `firstLegalJump` at top priority so mandatory
captures and `midJump = true` continuations are always satisfied). -/
def mkRelationalLeaf (fromMask : MaskExpr) (dir : Diagonal) (dirOrder : List Diagonal) :
    PolicyExpr :=
  let quietFallback :=
    match dirOrder.reverse with
    | [] => .firstLegalMoveFrom .blackMask .northWest false
    | last :: rest =>
        rest.foldl (fun acc d => .orElse (.firstLegalMoveFrom .blackMask d false) acc)
          (.firstLegalMoveFrom .blackMask last false)
  .orElse .firstLegalJump (.orElse (.firstLegalMoveFrom fromMask dir false) quietFallback)

/-- Compute the VIPER advantage-weighted direction priority order over `samples`
by summing `viperWeight(s) * (Q(s, a) - Q_min + 0.25 * policyProb)` per direction. -/
def viperDirectionOrder (samples : Array BoardSample) : List Diagonal :=
  let scores := samples.foldl (fun (acc : Array Float) s =>
    let w := viperWeight s
    let qMin := s.actionsQ.foldl (fun mn aq => fmin mn aq.qVal) 1.0
    s.actionsQ.foldl (fun a aq =>
      let di := aq.move.dir.toNat
      if di < 4 then
        let gain := fmax 0.0 (aq.qVal - qMin) + 0.35 * aq.policyProb
        a.set! di (a[di]! + w * gain)
      else a) acc) (Array.replicate 4 0.0)
  let pairs := allDiagonals.map fun d => (d, scores[diagCode d]!)
  (pairs.toArray.qsort (fun a b => a.2 > b.2) |>.toList).map Prod.fst

/-- Candidate relational `PolicyExpr` leaves for VIPER tree synthesis:
- Pure VIPER-ordered direction fallbacks (all 4 leading directions)
- Kings-first / men-first selectors in each direction
- Attention-edge relational selectors: Black pieces aligned on a diagonal ray
  with White (`blackMask ∩ diagRay d whiteMask`), Black pieces 1-step adjacent
  to White (`blackMask ∩ shift d whiteMask`), and Black pieces on top physical
  NN-attributed masks (`blackMask ∩ nnMask`). -/
def candidateLeafPolicies (samples : Array BoardSample) (nnMasks : List NamedMask) :
    List PolicyExpr :=
  let baseOrder := viperDirectionOrder samples
  let rotatedOrders : List (List Diagonal) :=
    allDiagonals.map fun lead =>
      lead :: (baseOrder.filter (· != lead))
  let baseLeaves := rotatedOrders.map mkFallbackChain
  let roleMasks : List MaskExpr :=
    [ blackKingsMask, blackMenMask ] ++
    (allDiagonals.map fun d => .and .blackMask (.diagRay d .whiteMask)) ++
    (allDiagonals.map fun d => .and .blackMask (.shift d .whiteMask)) ++
    ((nnMasks.take 4).map fun nm => .and .blackMask nm.expr)
  let relLeaves := roleMasks.flatMap fun fm =>
    allDiagonals.map fun d => mkRelationalLeaf fm d baseOrder
  baseLeaves ++ relLeaves

/-- Evaluate VIPER weighted Q-loss + NN top-move disagreement penalty of a
concrete `PolicyExpr` over `samples`, executing directly via
`CheckersCore.PolicyExpr.select CheckersCore.Transition.isLegal`. -/
def viperPolicyLoss (samples : Array BoardSample) (pi : PolicyExpr) : Float :=
  samples.foldl (fun acc s =>
    let b := s.toBoardState
    let chosen := pi.select isLegal b
    let w := viperWeight s
    let legal := isLegal b chosen
    if !legal then acc + w * 4.0
    else
      let qGap := fmax 0.0 (bestQOnSample s - actionQForMove s chosen)
      let agreePen :=
        match s.nnTopLegalMove with
        | some topM => if chosen == topM then 0.0 else 0.15
        | none => 0.0
      acc + w * (qGap + agreePen)) 0.0

/-- Pick the minimum-VIPER-loss leaf policy from `leaves` on `samples`. -/
def bestLeafPolicy (samples : Array BoardSample) (leaves : List PolicyExpr) :
    PolicyExpr × Float :=
  match leaves with
  | [] => (mkFallbackChain allDiagonals, 0.0)
  | first :: rest =>
      let initLoss := viperPolicyLoss samples first
      rest.foldl (fun (bestP, bestL) cand =>
        let l := viperPolicyLoss samples cand
        if l < bestL then (cand, l) else (bestP, bestL)) (first, initLoss)

/-- Recursive VIPER advantage-weighted `PolicyExpr.ite` synthesizer (pure,
fuel-bounded by `depth`), splitting on the relational/NN `BitboardExpr` atom
that maximizes weighted Q-loss reduction. -/
def buildViperTreeAux (leaves : List PolicyExpr) (splitAtoms : List BitboardExpr) :
    Nat → Array BoardSample → PolicyExpr
  | 0, samples => (bestLeafPolicy samples leaves).1
  | depth + 1, samples =>
      let (leafPi, leafLoss) := bestLeafPolicy samples leaves
      if samples.size < 8 || leafLoss <= 1e-6 then leafPi
      else
        let bestSplit := splitAtoms.foldl (fun (best : Option (BitboardExpr × Array BoardSample × Array BoardSample × Float)) atom =>
          let (tArr, fArr) := samples.foldl (fun (ts, fs) s =>
            if atom.eval s.toBoardState then (ts.push s, fs) else (ts, fs.push s)) (#[], #[])
          if tArr.size < 3 || fArr.size < 3 then best
          else
            let (_, lT) := bestLeafPolicy tArr leaves
            let (_, lF) := bestLeafPolicy fArr leaves
            let splitLoss := lT + lF
            let threshold :=
              match best with
              | some (_, _, _, bl) => bl
              | none => leafLoss - 0.02
            if splitLoss < threshold then some (atom, tArr, fArr, splitLoss)
            else best) none
        match bestSplit with
        | none => leafPi
        | some (bestAtom, tArr, fArr, _) =>
            let thenPi := buildViperTreeAux leaves splitAtoms depth tArr
            let elsePi := buildViperTreeAux leaves splitAtoms depth fArr
            if thenPi == elsePi then thenPi
            else .ite bestAtom thenPi elsePi

/-- Top-level VIPER policy synthesis for a stratum over its Black-to-move
samples (`depth = 3`, up to 8 relational leaves). -/
def synthesizeViperPolicy (samples : Array BoardSample) (atoms : List NamedAtom)
    (nnMasks : List NamedMask) : PolicyExpr :=
  let btSamples := samples.filter (fun s => !s.whiteTurn)
  if btSamples.isEmpty then
    mkFallbackChain allDiagonals
  else
    let leaves := candidateLeafPolicies btSamples nnMasks
    -- Keep top 28 distinct informative split atoms sorted by attribution weight
    let sortedAtoms := (atoms.toArray.qsort (fun a b => a.weight > b.weight)).toList
    let splitAtoms := (sortedAtoms.map (·.expr)).take 28
    buildViperTreeAux leaves splitAtoms 3 btSamples

/-- Policy evaluation metrics on Black-turn fortress states, directly executing
`CheckersCore.BitboardExpr.eval`, `CheckersCore.PolicyExpr.select`, and
`CheckersCore.Transition.isLegal`. -/
structure PolicyMetrics where
  blackTurnFortressStates : Nat
  legalMoves              : Nat
  legalMoveRate           : Float
  nnPolicyAgreement       : Float
  viperWeightedQAgreement : Float
deriving Repr, Inhabited

def evaluatePolicy (samples : Array BoardSample) (fortress : BitboardExpr) (pi : PolicyExpr) :
    PolicyMetrics :=
  let btSamples := samples.filter (fun s => !s.whiteTurn)
  let inF := btSamples.filter (fun s => fortress.eval s.toBoardState)
  let evalSet := if inF.isEmpty then btSamples else inF
  let stats := evalSet.foldl (fun (acc : Nat × Nat × Nat × Nat × Float × Float) s =>
    let (tot, leg, agTot, agHit, wTot, wOk) := acc
    let b := s.toBoardState
    let m := pi.select isLegal b
    let isLeg := isLegal b m
    let leg' := if isLeg then leg + 1 else leg
    let (agTot', agHit') :=
      match s.nnTopLegalMove with
      | some topM => (agTot + 1, if m == topM then agHit + 1 else agHit)
      | none => (agTot, agHit)
    let w := viperWeight s
    let qGap := fmax 0.0 (bestQOnSample s - actionQForMove s m)
    let okQ := if isLeg && qGap <= 0.15 then w else 0.0
    (tot + 1, leg', agTot', agHit', wTot + w, wOk + okQ)) (0, 0, 0, 0, 0.0, 0.0)
  let (tot, leg, agTot, agHit, wTot, wOk) := stats
  let legRate := if tot == 0 then 1.0 else Float.ofNat leg / Float.ofNat tot
  let agree := if agTot == 0 then 0.0 else Float.ofNat agHit / Float.ofNat agTot
  let qAgree := if wTot <= 1e-9 then 1.0 else wOk / wTot
  { blackTurnFortressStates := inF.size
  , legalMoves              := if inF.isEmpty then 0 else leg
  , legalMoveRate           := legRate
  , nnPolicyAgreement       := agree
  , viperWeightedQAgreement := qAgree }

/-- Pure functional DAgger student rollout from canonical root boards directly
through `CheckersCore.Transition.apply` and `PolicyExpr.select`. On Black turns
the synthesized student policy selects the move; on White turns up to 3 legal
opponent responses are branched to expose tactical counterplay states. -/
def daggerRolloutFromRoot (lookupPolicy : BoardState → PolicyExpr) (maxPlies : Nat)
    (root : BoardState) : List BoardState :=
  let rec loop : Nat → List BoardState → List BoardState → List BoardState
    | 0, _, visited => visited
    | _, [], visited => visited
    | fuel + 1, frontier, visited =>
        let nexts := frontier.flatMap fun b =>
          if b.turn == .black then
            let pi := lookupPolicy b
            let m := pi.select isLegal b
            if isLegal b m then
              let s1 := apply b m
              if s1.midJump then fullTurnSuccessors s1 else [s1]
            else []
          else
            (fullTurnSuccessors b).take 3
        let fresh := nexts.foldl (fun (acc : List BoardState) nxt =>
          if visited.contains nxt || acc.contains nxt then acc else nxt :: acc) []
        loop fuel (fresh.take 24) (visited ++ fresh)
  loop maxPlies [root] [root]

def runDaggerRollouts (req : DaggerRolloutRequest) : Array BoardState :=
  let defaultPi := mkFallbackChain allDiagonals
  let lookup (b : BoardState) : PolicyExpr :=
    match findStratumForBoard b with
    | none => defaultPi
    | some st =>
        let lbl := st.label
        match req.policies.find? (fun p => p.1 == lbl) with
        | some (_, pi) => pi
        | none => defaultPi
  let allBoards := req.roots.foldl (fun (acc : List BoardState) r =>
    let rolled := daggerRolloutFromRoot lookup req.maxPlies r
    rolled.foldl (fun a b => if a.contains b then a else b :: a) acc) []
  allBoards.toArray

end CheckersSynth
