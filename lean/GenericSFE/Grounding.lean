import Std.Data.HashMap
import GenericSFE.Algebra

/-!
# `GenericSFE.Grounding`

Domain-agnostic **per-latent concept grounding** via latent-guided
observational-equivalence bottom-up beam enumeration:

1. Ranks the NN's sparse latents `k` purely by NN-only task importance
   (advantage weight `w(x)` and NN value-head `nnSafe` contrast), strictly on
   decision-turn states (`isDecisionState == true`) so side-to-move coordinate
   rotations do not confound latent polarity.
2. Enumerates compositions of opaque `baseMasks`, `unaryOps`, and `binaryOps`
   up to configurable depth (default 7) using observational-equivalence
   deduplication + a dual beam (minimum-cost structural building blocks plus
   top latent-aligned intermediates at each depth).
3. Grounds each top sparse latent `z_k` to the highest bitwise-F1 expression
   `e_k` in the bank, and computes **Baseline A (`trivialBaselineF1`)**: the
   maximum bitwise F1 achieved by any depth-0 `baseMask` or pairwise union of
   `baseMasks`, reporting `f1LiftVsTrivial := heldOutF1 - trivialBaselineF1`
   alongside both decision-turn and mixed-turn held-out F1.
-/

namespace GenericSFE

/-- A grounded symbolic concept `e_k` aligned to sparse NN latent `latentIdx`,
carrying Baseline A trivial-occupancy lift and both decision-turn and mixed-turn
held-out F1. -/
structure GroundedConcept (MaskExpr : Type) where
  latentIdx         : Nat
  name              : String
  expr              : MaskExpr
  cost              : Nat
  trainF1           : Float
  heldOutF1         : Float
  mixedTurnF1       : Float
  trivialBaselineF1 : Float
  f1LiftVsTrivial   : Float
  taskScore         : Float
  isConst           : Bool

/-- Pure 32-bit popcount on `UInt32` (domain-agnostic SWAR). -/
def popcountU32 (x : UInt32) : Nat :=
  let x1 := x - ((x >>> (1 : UInt32)) &&& (0x55555555 : UInt32))
  let x2 := (x1 &&& (0x33333333 : UInt32)) + ((x1 >>> (2 : UInt32)) &&& (0x33333333 : UInt32))
  let x3 := (x2 + (x2 >>> (4 : UInt32))) &&& (0x0F0F0F0F : UInt32)
  let x4 := (x3 * (0x01010101 : UInt32)) >>> (24 : UInt32)
  x4.toNat

/-- FNV-1a 64-bit hash of a mask's evaluations across a probe slice. -/
def obsSignature (evals : Array UInt32) : UInt64 :=
  evals.foldl (fun h v => (h ^^^ v.toUInt64) * 1099511628211) 14695981039346656037

/-- Entry in the observational-equivalence expression bank. -/
structure ObsTerm (MaskExpr : Type) where
  name   : String
  expr   : MaskExpr
  cost   : Nat
  depth  : Nat
  probe  : Array UInt32
  sig    : UInt64

/-- Insert `term` into the observational-equivalence map if its signature is
unseen or `term.cost` strictly improves on the existing representative. -/
def insertObs {MaskExpr : Type} (m : Std.HashMap UInt64 (ObsTerm MaskExpr))
    (t : ObsTerm MaskExpr) : Std.HashMap UInt64 (ObsTerm MaskExpr) :=
  match m.get? t.sig with
  | none => m.insert t.sig t
  | some prev => if t.cost < prev.cost then m.insert t.sig t else m

/-- Bitwise F1 alignment between two precomputed 32-bit mask arrays. -/
def bitwiseF1Arrays (preds targets : Array UInt32) : Float :=
  let (tp, fp, fn) := (preds.toList.zip targets.toList).foldl (fun (tp, fp, fn) (pred, tgt) =>
    ( tp + popcountU32 (pred &&& tgt)
    , fp + popcountU32 (pred &&& (~~~tgt))
    , fn + popcountU32 ((~~~pred) &&& tgt) )) (0, 0, 0)
  let denom := 2 * tp + fp + fn
  if denom == 0 then 0.0
  else (2.0 * Float.ofNat tp) / Float.ofNat denom

/-- Bitwise F1 alignment between a candidate mask's evaluations and a sparse
latent's target entity-mask array across `samples`. -/
def bitwiseF1 {State Action MaskExpr : Type} [D : SymbolicMaskDomain State MaskExpr]
    (samples : Array (NnSample State Action)) (targets : Array UInt32) (m : MaskExpr) : Float :=
  bitwiseF1Arrays (samples.map (fun s => D.evalMask m s.state)) targets

/-- Maximum bitwise alignment of `probe` against any target mask array in
`targetProbes` (used purely to guide the domain-agnostic beam). -/
def maxTargetAlign (probe : Array UInt32) (targetProbes : Array (Array UInt32)) : Float :=
  targetProbes.foldl (fun acc tgt => fmax acc (bitwiseF1Arrays probe tgt)) 0.0

/-- Build a domain-agnostic observational-equivalence bank up to `maxDepth`
(default 7) using a dual beam at each depth:
- low-cost structural building blocks (ensuring complements, unions, shifts,
  and intersections are never starved), AND
- top expressions aligned with `targetProbes` (latent-guided beam search). -/
def buildObsEquivBankGuided {State MaskExpr : Type} [D : SymbolicMaskDomain State MaskExpr]
    (probeStates : Array State)
    (targetProbes : Array (Array UInt32) := #[])
    (maxDepth : Nat := 7)
    (maxBank : Nat := 512) : Array (ObsTerm MaskExpr) :=
  let mkTerm (name : String) (e : MaskExpr) (cost depth : Nat) : ObsTerm MaskExpr :=
    let p := probeStates.map (D.evalMask e)
    { name := name, expr := e, cost := cost, depth := depth, probe := p, sig := obsSignature p }
  let bank0 : Std.HashMap UInt64 (ObsTerm MaskExpr) :=
    D.baseMasks.foldl (fun acc b => insertObs acc (mkTerm b.name b.expr b.cost 0)) {}
  let lvl0 := bank0.toList.map Prod.snd
  let rec expand : Nat → Nat → Std.HashMap UInt64 (ObsTerm MaskExpr) → List (ObsTerm MaskExpr) →
      Std.HashMap UInt64 (ObsTerm MaskExpr)
    | 0, _, bank, _ => bank
    | fuel + 1, curDepth, bank, frontier =>
        if frontier.isEmpty then bank
        else
          let nextDepth := curDepth + 1
          let allCur := (bank.toList.map Prod.snd).toArray
          let cheapPool := (allCur.qsort (fun a b => a.cost < b.cost)).toList.take 40
          -- Select dual beam from frontier: lowest-cost + highest latent-aligned
          let frontArr := frontier.toArray
          let byCost := (frontArr.qsort (fun a b => a.cost < b.cost)).toList.take 24
          let byAlign :=
            if targetProbes.isEmpty then []
            else
              let scored := frontArr.map (fun t => (t, maxTargetAlign t.probe targetProbes))
              ((scored.qsort (fun a b => a.2 > b.2)).toList.take 20).map Prod.fst
          let beam := (byCost ++ byAlign).foldl (fun (acc : List (ObsTerm MaskExpr)) t =>
            if acc.any (fun prev => prev.sig == t.sig) then acc else acc ++ [t]) []
          let bankU := beam.foldl (fun acc t =>
            D.unaryOps.foldl (fun a op =>
              insertObs a (mkTerm s!"{op.name}({t.name})" (op.apply t.expr) (t.cost + op.cost) nextDepth)) acc) bank
          let binLeft := beam.take 24
          let binRight := (lvl0 ++ cheapPool).foldl (fun (acc : List (ObsTerm MaskExpr)) t =>
            if acc.any (fun prev => prev.sig == t.sig) then acc else acc ++ [t]) [] |>.take 40
          let bankB := binLeft.foldl (fun acc t1 =>
            binRight.foldl (fun a t2 =>
              D.binaryOps.foldl (fun a2 op =>
                insertObs a2 (mkTerm s!"{op.name}({t1.name},{t2.name})" (op.apply t1.expr t2.expr) (t1.cost + t2.cost + op.cost) nextDepth)) a) acc) bankU
          -- Next frontier = newly discovered terms at `nextDepth`
          let nextFront := (bankB.toList.map Prod.snd).filter (fun t => t.depth == nextDepth)
          expand fuel nextDepth bankB nextFront
  let finalBank := expand maxDepth 0 bank0 lvl0
  let allArr := finalBank.toList.map Prod.snd |>.toArray
  let byCostAll := (allArr.qsort (fun a b => a.cost < b.cost)).toList
  if targetProbes.isEmpty || allArr.size <= maxBank then
    (byCostAll.take maxBank).toArray
  else
    let half := maxBank / 2
    let topCost := byCostAll.take half
    let scored := allArr.map (fun t => (t, maxTargetAlign t.probe targetProbes))
    let topAlign := ((scored.qsort (fun a b => a.2 > b.2)).toList.take maxBank).map Prod.fst
    let merged := (topCost ++ topAlign).foldl (fun (acc : List (ObsTerm MaskExpr)) t =>
      if acc.any (fun prev => prev.sig == t.sig) then acc else acc ++ [t]) []
    (merged.take maxBank).toArray

/-- Convenience unguided bank builder (used by expressivity checks). -/
def buildObsEquivBank {State MaskExpr : Type} [D : SymbolicMaskDomain State MaskExpr]
    (probeStates : Array State) (maxDepth : Nat := 7) (maxBank : Nat := 512) :
    Array (ObsTerm MaskExpr) :=
  buildObsEquivBankGuided (State := State) (MaskExpr := MaskExpr) probeStates #[] maxDepth maxBank

/-- Build the 32-bit target entity mask for latent `k` on sample `s`: bit `e`
is set iff entity `e` had positive activation on latent `k`. -/
def latentTargetMask {State Action : Type} (k : Nat) (s : NnSample State Action) : UInt32 :=
  s.entityLatents.foldl (fun acc el =>
    if el.latentIdx == k && el.activation > 0.0 && el.entityIdx < 32 then
      acc ||| ((1 : UInt32) <<< el.entityIdx.toUInt32)
    else acc) 0

/-- Rank sparse NN latents strictly by NN-only task importance across
`trainSamples` (NN advantage weight + NN value-head `nnSafe` contrast, zero
tablebase labels and zero domain assumptions). -/
def rankTaskImportantLatents {State Action : Type}
    (trainSamples : Array (NnSample State Action)) (topN : Nat := 16) : List (Nat × Float) :=
  let stats := trainSamples.foldl (fun (acc : Std.HashMap Nat (Float × Float × Float)) s =>
    let w := fmax 0.0 s.importanceWeight + 0.05
    s.entityLatents.foldl (fun m el =>
      if el.activation <= 0.0 then m
      else
        let (sumW, sumSafe, sumUnsafe) := m.getD el.latentIdx (0.0, 0.0, 0.0)
        let dS := if s.nnSafe then el.activation else 0.0
        let dU := if !s.nnSafe then el.activation else 0.0
        m.insert el.latentIdx (sumW + w * el.activation, sumSafe + dS, sumUnsafe + dU)) acc) {}
  let scored := stats.toList.map fun (k, (sumW, sumS, sumU)) =>
    let contrast := Float.abs (sumS - sumU) / (sumS + sumU + 1.0)
    (k, sumW * (0.5 + contrast))
  let sorted := scored.toArray.qsort (fun a b => a.2 > b.2) |>.toList
  sorted.take topN

/-- Optional data-driven entity-support constant masks derived solely from
which `entityIdx` bits fire for a latent `k` on `trainSamples`. -/
def latentSupportMasks {State Action MaskExpr : Type} [D : SymbolicMaskDomain State MaskExpr]
    (trainSamples : Array (NnSample State Action)) (k : Nat) : List (String × MaskExpr × Nat) :=
  match D.constMask? with
  | none => []
  | some mkConst =>
      let counts := trainSamples.foldl (fun (acc : Array Float) s =>
        s.entityLatents.foldl (fun a el =>
          if el.latentIdx == k && el.activation > 0.0 && el.entityIdx < 32 then
            a.set! el.entityIdx (a[el.entityIdx]! + el.activation)
          else a) acc) (Array.replicate 32 0.0)
      let pairs := (List.range 32).filterMap fun idx =>
        let v := counts[idx]!
        if v > 1e-6 then some (idx, v) else none
      let sorted := pairs.toArray.qsort (fun a b => a.2 > b.2) |>.toList
      let topM (n : Nat) : UInt32 :=
        (sorted.take n).foldl (fun acc (idx, _) => acc ||| ((1 : UInt32) <<< idx.toUInt32)) 0
      let raw : List (String × UInt32) :=
        [(s!"lat{k}_supp8", topM 8), (s!"lat{k}_supp16", topM 16)]
      raw.filterMap fun (nm, m) =>
        if m == 0 || m == 0xFFFFFFFF then none
        else some (nm, mkConst m, 2)

/-- Deterministically stride-subsample up to `maxCount` elements from `arr`
without requiring an `Inhabited` instance. -/
def strideSubsample {α : Type} (arr : Array α) (maxCount : Nat) : Array α :=
  if arr.size <= maxCount || maxCount == 0 then arr
  else
    let step := Nat.max 1 (arr.size / maxCount)
    let picked := (arr.toList.zip (List.range arr.size)).filterMap fun (x, i) =>
      if i % step == 0 then some x else none
    (picked.take maxCount).toArray

/-- Baseline A: maximum bitwise F1 over every depth-0 `baseMask` and every
pairwise union (`b1 ||| b2`) of `baseMasks` on `evalSamples` (purely domain-agnostic
trivial occupancy baseline). -/
def trivialBaselineF1 {State Action MaskExpr : Type} [D : SymbolicMaskDomain State MaskExpr]
    (evalSamples : Array (NnSample State Action)) (targets : Array UInt32) : Float :=
  let baseEvals : List (Array UInt32) :=
    D.baseMasks.map fun b => evalSamples.map (fun s => D.evalMask b.expr s.state)
  let unionEvals : List (Array UInt32) :=
    baseEvals.flatMap fun e1 =>
      baseEvals.map fun e2 =>
        (e1.toList.zip e2.toList).map (fun (a, b) => a ||| b) |>.toArray
  (baseEvals ++ unionEvals).foldl (fun best preds => fmax best (bitwiseF1Arrays preds targets)) 0.0

/-- Domain-agnostic per-latent concept grounding:
- Grounds on decision-turn (`isDecisionState == true`) training samples to avoid
  side-to-move coordinate-rotation polarity flips.
- Uses latent-guided observational-equivalence beam enumeration up to depth 7.
- Computes Baseline A (`trivialBaselineF1`) and net lift (`f1LiftVsTrivial`) on
  disjoint decision-turn held-out samples, plus `mixedTurnF1` across all held-out
  samples for direct comparison. -/
def groundTopLatents {State Action MaskExpr : Type} [D : SymbolicMaskDomain State MaskExpr]
    (trainSamples heldOutSamples : Array (NnSample State Action))
    (topN : Nat := 16) : List (GroundedConcept MaskExpr) :=
  let decTrain := trainSamples.filter (·.isDecisionState)
  let effTrain := if decTrain.isEmpty then trainSamples else decTrain
  let decHeld  := heldOutSamples.filter (·.isDecisionState)
  let effHeld  := if decHeld.isEmpty then heldOutSamples else decHeld
  if effTrain.isEmpty then []
  else
    let probeSamples := strideSubsample effTrain 48
    let probeStates : Array State := probeSamples.map (·.state)
    let topLatents := rankTaskImportantLatents effTrain topN
    let targetProbes : Array (Array UInt32) :=
      (topLatents.take 8).toArray.map fun (k, _) => probeSamples.map (latentTargetMask k)
    let bank := buildObsEquivBankGuided (State := State) (MaskExpr := MaskExpr)
      probeStates targetProbes 7 448
    let fitSamples : Array (NnSample State Action) := strideSubsample effTrain 160
    let bankFit : Array (ObsTerm MaskExpr × Array UInt32) :=
      bank.map fun t => (t, fitSamples.map (fun s => D.evalMask t.expr s.state))
    let grounded := topLatents.filterMap fun (k, tScore) =>
      let trainTgts := fitSamples.map (latentTargetMask k)
      let hasAnyBit := trainTgts.any (· != 0)
      if !hasAnyBit then none
      else
        let supp := latentSupportMasks (State := State) (Action := Action) (MaskExpr := MaskExpr) fitSamples k
        let bestBank := bankFit.foldl (fun (best : Option (String × MaskExpr × Nat × Float × Bool)) (t, preds) =>
          let f1 := bitwiseF1Arrays preds trainTgts
          let adj := f1 - 0.004 * Float.ofNat t.cost
          match best with
          | none => some (t.name, t.expr, t.cost, adj, false)
          | some (_, _, _, bAdj, _) =>
              if adj > bAdj then some (t.name, t.expr, t.cost, adj, false) else best) none
        let bestAll := supp.foldl (fun best (nm, me, cst) =>
          let f1 := bitwiseF1 fitSamples trainTgts me
          let adj := f1 - 0.004 * Float.ofNat cst
          match best with
          | none => some (nm, me, cst, adj, true)
          | some (_, _, _, bAdj, _) =>
              if adj > bAdj then some (nm, me, cst, adj, true) else best) bestBank
        match bestAll with
        | none => none
        | some (nm, me, cst, _, isC) =>
            let trF1 := bitwiseF1 fitSamples trainTgts me
            let hoEval := if effHeld.isEmpty then fitSamples else effHeld
            let hoTgts := hoEval.map (latentTargetMask k)
            let hoF1 := bitwiseF1 hoEval hoTgts me
            let trivF1 := trivialBaselineF1 (MaskExpr := MaskExpr) hoEval hoTgts
            let liftF1 := hoF1 - trivF1
            let mxEval := if heldOutSamples.isEmpty then hoEval else heldOutSamples
            let mxTgts := mxEval.map (latentTargetMask k)
            let mxF1 := bitwiseF1 mxEval mxTgts me
            some
              { latentIdx         := k
              , name              := nm
              , expr              := me
              , cost              := cst
              , trainF1           := trF1
              , heldOutF1         := hoF1
              , mixedTurnF1       := mxF1
              , trivialBaselineF1 := trivF1
              , f1LiftVsTrivial   := liftF1
              , taskScore         := tScore
              , isConst           := isC }
    grounded.foldl (fun acc g =>
      if acc.any (fun prev => D.beqMask prev.expr g.expr) then acc
      else acc ++ [g]) []

end GenericSFE
