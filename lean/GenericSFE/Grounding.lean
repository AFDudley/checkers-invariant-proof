import Std.Data.HashMap
import GenericSFE.Algebra

/-!
# `GenericSFE.Grounding`

Domain-agnostic **per-latent concept grounding** via observational-equivalence
bottom-up enumeration:

1. Ranks the NN's sparse latents `k` purely by task importance (correlation
   with safe/unsafe labels and advantage weight `w(x)`), with zero domain
   knowledge.
2. Enumerates short depth `0..2` compositions of the opaque `baseMasks`,
   `unaryOps`, and `binaryOps` from `SymbolicMaskDomain`, deduplicating by
   exact observational signature over a deterministic probe subset (keeping
   only the minimum-cost expression per equivalence class).
3. Grounds each top sparse latent `z_k` to the highest bitwise-F1 expression
   `e_k` in the observational-equivalence bank, measuring grounding F1 on BOTH
   the training split and the disjoint held-out split.
-/

namespace GenericSFE

/-- A grounded symbolic concept `e_k` aligned to sparse NN latent `latentIdx`. -/
structure GroundedConcept (MaskExpr : Type) where
  latentIdx  : Nat
  name       : String
  expr       : MaskExpr
  cost       : Nat
  trainF1    : Float
  heldOutF1  : Float
  taskScore  : Float
  isConst    : Bool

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
  probe  : Array UInt32
  sig    : UInt64

/-- Insert `term` into the observational-equivalence map if its signature is
unseen or `term.cost` strictly improves on the existing representative. -/
def insertObs {MaskExpr : Type} (m : Std.HashMap UInt64 (ObsTerm MaskExpr))
    (t : ObsTerm MaskExpr) : Std.HashMap UInt64 (ObsTerm MaskExpr) :=
  match m.get? t.sig with
  | none => m.insert t.sig t
  | some prev => if t.cost < prev.cost then m.insert t.sig t else m

/-- Build a compact, deduplicated observational-equivalence bank of depth `0..2`
expressions over `SymbolicMaskDomain`'s opaque `baseMasks`, `unaryOps`, and
`binaryOps`, evaluated on `probeStates` (e.g. up to 64 evenly spaced training
states). Keeps the bank bounded (`maxBank`) and strictly domain-agnostic. -/
def buildObsEquivBank {State MaskExpr : Type} [D : SymbolicMaskDomain State MaskExpr]
    (probeStates : Array State) (maxBank : Nat := 320) : Array (ObsTerm MaskExpr) :=
  let mkTerm (name : String) (e : MaskExpr) (cost : Nat) : ObsTerm MaskExpr :=
    let p := probeStates.map (D.evalMask e)
    { name := name, expr := e, cost := cost, probe := p, sig := obsSignature p }
  -- Depth 0: opaque base masks
  let bank0 : Std.HashMap UInt64 (ObsTerm MaskExpr) :=
    D.baseMasks.foldl (fun acc b => insertObs acc (mkTerm b.name b.expr b.cost)) {}
  let lvl0 := bank0.toList.map Prod.snd
  -- Depth 1: unary(depth 0) + binary(depth 0, depth 0)
  let bank1u := lvl0.foldl (fun acc t =>
    D.unaryOps.foldl (fun a op =>
      insertObs a (mkTerm s!"{op.name}({t.name})" (op.apply t.expr) (t.cost + op.cost))) acc) bank0
  let bank1 := lvl0.foldl (fun acc t1 =>
    lvl0.foldl (fun a t2 =>
      D.binaryOps.foldl (fun a2 op =>
        insertObs a2 (mkTerm s!"{op.name}({t1.name},{t2.name})" (op.apply t1.expr t2.expr) (t1.cost + t2.cost + op.cost))) a) acc) bank1u
  let lvl1Sorted :=
    ((bank1.toList.map Prod.snd).toArray.qsort (fun a b => a.cost < b.cost)).toList
  let lvl1Cap := lvl1Sorted.take 48
  -- Depth 2: unary(depth 1) + binary(depth 1, depth 0) — enables 2-hop /
  -- shift-and-complement / ray-intersection concepts purely from opaque ops!
  let bank2u := lvl1Cap.foldl (fun acc t =>
    D.unaryOps.foldl (fun a op =>
      insertObs a (mkTerm s!"{op.name}({t.name})" (op.apply t.expr) (t.cost + op.cost))) acc) bank1
  let bank2 := (lvl1Cap.take 32).foldl (fun acc t1 =>
    (lvl1Cap.take 16).foldl (fun a t2 =>
      D.binaryOps.foldl (fun a2 op =>
        insertObs a2 (mkTerm s!"{op.name}({t1.name},{t2.name})" (op.apply t1.expr t2.expr) (t1.cost + t2.cost + op.cost))) a) acc) bank2u
  let lvl2Sorted :=
    ((bank2.toList.map Prod.snd).toArray.qsort (fun a b => a.cost < b.cost)).toList
  let lvl2Cap := lvl2Sorted.take 40
  -- Depth 3 (compact): unary(top depth 2) + binary(top depth 2, depth 0).
  -- Purely from opaque ops, this reaches 3-step algebraic compositions such as
  -- `and(base_a, not(op(base_b)))` and `op(not(or(base_a, base_b)))`.
  let bank3u := (lvl2Cap.take 24).foldl (fun acc t =>
    D.unaryOps.foldl (fun a op =>
      insertObs a (mkTerm s!"{op.name}({t.name})" (op.apply t.expr) (t.cost + op.cost))) acc) bank2
  let bank3 := lvl2Cap.foldl (fun acc t1 =>
    lvl0.foldl (fun a t2 =>
      D.binaryOps.foldl (fun a2 op =>
        insertObs a2 (mkTerm s!"{op.name}({t1.name},{t2.name})" (op.apply t1.expr t2.expr) (t1.cost + t2.cost + op.cost))) a) acc) bank3u
  -- Sort by cost and keep up to `maxBank` distinct observational classes
  let allTerms := (bank3.toList.map Prod.snd).toArray.qsort (fun a b => a.cost < b.cost)
  allTerms.extract 0 (Nat.min maxBank allTerms.size)

/-- Build the 32-bit target entity mask for latent `k` on sample `s`: bit `e`
is set iff entity `e` had positive activation on latent `k`. -/
def latentTargetMask {State Action : Type} (k : Nat) (s : NnSample State Action) : UInt32 :=
  s.entityLatents.foldl (fun acc el =>
    if el.latentIdx == k && el.activation > 0.0 && el.entityIdx < 32 then
      acc ||| ((1 : UInt32) <<< el.entityIdx.toUInt32)
    else acc) 0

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

/-- Rank sparse NN latents strictly by task importance across `trainSamples`:
weighted sum of activations on high-advantage decision states plus safe/unsafe
separation, with zero domain assumptions. -/
def rankTaskImportantLatents {State Action : Type}
    (trainSamples : Array (NnSample State Action)) (topN : Nat := 16) : List (Nat × Float) :=
  let stats := trainSamples.foldl (fun (acc : Std.HashMap Nat (Float × Float × Float)) s =>
    let w := fmax 0.0 s.importanceWeight + 0.05
    s.entityLatents.foldl (fun m el =>
      if el.activation <= 0.0 then m
      else
        let (sumW, sumSafe, sumUnsafe) := m.getD el.latentIdx (0.0, 0.0, 0.0)
        let dS := if s.targetSafe then el.activation else 0.0
        let dU := if !s.targetSafe then el.activation else 0.0
        m.insert el.latentIdx (sumW + w * el.activation, sumSafe + dS, sumUnsafe + dU)) acc) {}
  let scored := stats.toList.map fun (k, (sumW, sumS, sumU)) =>
    let contrast := Float.abs (sumS - sumU) / (sumS + sumU + 1.0)
    (k, sumW * (0.5 + contrast))
  let sorted := scored.toArray.qsort (fun a b => a.2 > b.2) |>.toList
  sorted.take topN

/-- Optional data-driven entity-support constant masks derived solely from
which `entityIdx` bits fire for a latent `k` on `trainSamples` (only used when
the domain supplies `constMask?`). -/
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

/-- Domain-agnostic per-latent concept grounding: decodes the top `topN`
task-important sparse NN latents into the highest-F1 symbolic `MaskExpr`s from
the observational-equivalence bank (plus optional domain support masks), and
measures exact grounding F1 on BOTH `trainSamples` and disjoint `heldOutSamples`. -/
def groundTopLatents {State Action MaskExpr : Type} [D : SymbolicMaskDomain State MaskExpr]
    (trainSamples heldOutSamples : Array (NnSample State Action))
    (topN : Nat := 14) : List (GroundedConcept MaskExpr) :=
  if trainSamples.isEmpty then []
  else
    let probeStates : Array State := (strideSubsample trainSamples 64).map (·.state)
    let bank := buildObsEquivBank (State := State) (MaskExpr := MaskExpr) probeStates 384
    let fitSamples : Array (NnSample State Action) := strideSubsample trainSamples 160
    let bankFit : Array (ObsTerm MaskExpr × Array UInt32) :=
      bank.map fun t => (t, fitSamples.map (fun s => D.evalMask t.expr s.state))
    let topLatents := rankTaskImportantLatents trainSamples topN
    let grounded := topLatents.filterMap fun (k, tScore) =>
      let trainTgts := fitSamples.map (latentTargetMask k)
      let hasAnyBit := trainTgts.any (· != 0)
      if !hasAnyBit then none
      else
        let supp := latentSupportMasks (State := State) (Action := Action) (MaskExpr := MaskExpr) fitSamples k
        let bestBank := bankFit.foldl (fun (best : Option (String × MaskExpr × Nat × Float × Bool)) (t, preds) =>
          let f1 := bitwiseF1Arrays preds trainTgts
          let adj := f1 - 0.005 * Float.ofNat t.cost
          match best with
          | none => some (t.name, t.expr, t.cost, adj, false)
          | some (_, _, _, bAdj, _) =>
              if adj > bAdj then some (t.name, t.expr, t.cost, adj, false) else best) none
        let bestAll := supp.foldl (fun best (nm, me, cst) =>
          let f1 := bitwiseF1 fitSamples trainTgts me
          let adj := f1 - 0.005 * Float.ofNat cst
          match best with
          | none => some (nm, me, cst, adj, true)
          | some (_, _, _, bAdj, _) =>
              if adj > bAdj then some (nm, me, cst, adj, true) else best) bestBank
        match bestAll with
        | none => none
        | some (nm, me, cst, _, isC) =>
            let trF1 := bitwiseF1 fitSamples trainTgts me
            let hoTgts := heldOutSamples.map (latentTargetMask k)
            let hoF1 :=
              if heldOutSamples.isEmpty then trF1
              else bitwiseF1 heldOutSamples hoTgts me
            some
              { latentIdx := k
              , name      := nm
              , expr      := me
              , cost      := cst
              , trainF1   := trF1
              , heldOutF1 := hoF1
              , taskScore := tScore
              , isConst   := isC }
    -- Deduplicate grounded expressions keeping highest taskScore
    grounded.foldl (fun acc g =>
      if acc.any (fun prev => D.beqMask prev.expr g.expr) then acc
      else acc ++ [g]) []

end GenericSFE
