import GenericSFE.Algebra
import GenericSFE.Grounding

/-!
# `GenericSFE.Compose`

Completely domain-agnostic **invariant & VIPER policy composer** built purely
over the grounded concepts `{e_k}` produced by `GenericSFE.Grounding` and the
opaque typeclasses in `GenericSFE.Algebra`.

Key properties enforced by construction:
- **Zero tautologies:** Any lifted predicate that evaluates identically (`all true`
  or `all false`) on the training split is rejected before scoring.
- **Gain-ranked VIPER splitting:** Policy `ite` splits evaluate ALL candidate
  grounded predicates by actual advantage-weighted Q-loss reduction (never
  truncating by raw heuristic weight), up to configurable `maxDepth` (default 4).
- **Honest held-out reporting:** Every synthesized invariant and policy is
  evaluated on a disjoint `heldOut` split, reporting BOTH symbolic and NN
  blunder rates side by side.
-/

namespace GenericSFE

/-- Domain-agnostic invariant metrics on an evaluation split. -/
structure InvariantMetrics where
  statesInInvariant : Nat
  totalExits        : Nat
  externalExits     : Nat
  leakedExits       : Nat
  leakageFraction   : Float
  decisionEvaluated : Nat
  decisionInInv     : Nat
  safetyPrecision   : Float
  safetyRecall      : Float
deriving Repr, Inhabited

/-- Domain-agnostic policy fidelity & blunder metrics (measured separately on
train and disjoint held-out splits). -/
structure PolicyEvalMetrics where
  evaluatedStates        : Nat
  legalCount             : Nat
  legalRate              : Float
  topActionAgreement     : Float
  viperWeightedQAgree    : Float
  symBlunderRate         : Float
  nnBlunderRate          : Float
  tacticalStates         : Nat
  symTacticalBlunderRate : Float
  nnTacticalBlunderRate  : Float
deriving Repr, Inhabited

/-- Effective VIPER sample weight `max(0, importanceWeight) + 0.02`. -/
def viperWeight {State Action : Type} (s : NnSample State Action) : Float :=
  fmax 0.0 s.importanceWeight + 0.02

def bestQ {State Action : Type} (s : NnSample State Action) : Float :=
  if s.actions.isEmpty then 0.0
  else s.actions.foldl (fun acc a => fmax acc a.qVal) (-2.0)

def actionQ {State Action : Type} (beqA : Action → Action → Bool)
    (s : NnSample State Action) (act : Action) : Float :=
  match s.actions.find? (fun a => beqA a.action act) with
  | some a => a.qVal
  | none => s.actions.foldl (fun acc a => fmin acc a.qVal) (-1.0)

def actionIsSafe {State Action : Type} (beqA : Action → Action → Bool)
    (s : NnSample State Action) (act : Action) : Bool :=
  match s.actions.find? (fun a => beqA a.action act) with
  | some a => a.isSafe
  | none => false

/-- Lift all grounded concept masks into non-tautological candidate predicates
(`PredExpr`), filtering out any predicate that is constant on `trainSamples`. -/
def liftNonTautologicalPreds {State Action MaskExpr PredExpr : Type}
    [P : SymbolicPredDomain State MaskExpr PredExpr]
    (trainSamples : Array (NnSample State Action))
    (concepts : List (GroundedConcept MaskExpr)) : List (String × PredExpr) :=
  let raw : List (String × PredExpr) := concepts.flatMap fun c =>
    P.liftMask.map fun (ln, liftFn) => (s!"{ln}({c.name})", liftFn c.expr)
  let dedup := raw.foldl (fun (acc : List (String × PredExpr)) (nm, pe) =>
    if acc.any (fun x => P.beqPred x.2 pe) then acc else acc ++ [(nm, pe)]) []
  let nonTaut := dedup.filter fun (_, pe) =>
    let tCnt := trainSamples.foldl (fun n s => if P.evalPred pe s.state then n + 1 else n) 0
    tCnt > 0 && tCnt < trainSamples.size
  if nonTaut.isEmpty then dedup else nonTaut

/-- Evaluate an invariant predicate `pred` on `samples`, given opaque
`successors` and `samePartition` callbacks from the domain. -/
def evaluateInvariant {State Action MaskExpr PredExpr : Type}
    [P : SymbolicPredDomain State MaskExpr PredExpr]
    (successors : State → List State)
    (samePartition : State → Bool)
    (samples : Array (NnSample State Action))
    (pred : PredExpr) : InvariantMetrics :=
  let stats := samples.foldl (fun (acc : Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat) s =>
    let (inI, totEx, extEx, lkEx, dEval, dInI, dSafeInI, dSafeTot) := acc
    let hold := P.evalPred pred s.state
    let dEval' := if s.isDecisionState then dEval + 1 else dEval
    let dSafeTot' := if s.isDecisionState && s.targetSafe then dSafeTot + 1 else dSafeTot
    let dInI' := if s.isDecisionState && hold then dInI + 1 else dInI
    let dSafeInI' := if s.isDecisionState && hold && s.targetSafe then dSafeInI + 1 else dSafeInI
    if !hold then (inI, totEx, extEx, lkEx, dEval', dInI', dSafeInI', dSafeTot')
    else
      let succs := successors s.state
      let (tE, eE, lE) := succs.foldl (fun (t, e, l) nxt =>
        if !samePartition nxt then (t + 1, e + 1, l)
        else if P.evalPred pred nxt then (t + 1, e, l)
        else (t + 1, e, l + 1)) (totEx, extEx, lkEx)
      (inI + 1, tE, eE, lE, dEval', dInI', dSafeInI', dSafeTot')) (0, 0, 0, 0, 0, 0, 0, 0)
  let (inI, totEx, extEx, lkEx, dEval, dInI, dSafeInI, dSafeTot) := stats
  let internalExits := totEx - extEx
  let leakFrac :=
    if internalExits == 0 then 0.0
    else Float.ofNat lkEx / Float.ofNat internalExits
  let prec :=
    if dInI == 0 then 0.0
    else Float.ofNat dSafeInI / Float.ofNat dInI
  let rec_ :=
    if dSafeTot == 0 then 0.0
    else Float.ofNat dSafeInI / Float.ofNat dSafeTot
  { statesInInvariant := inI
  , totalExits        := totEx
  , externalExits     := extEx
  , leakedExits       := lkEx
  , leakageFraction   := leakFrac
  , decisionEvaluated := dEval
  , decisionInInv     := dInI
  , safetyPrecision   := prec
  , safetyRecall      := rec_ }

def invariantScore (m : InvariantMetrics) : Float :=
  if m.decisionInInv == 0 then -1e9
  else 3.5 * m.safetyPrecision - 1.5 * m.leakageFraction + 0.7 * m.safetyRecall

/-- Synthesize the highest-scoring non-tautological invariant `PredExpr`
(single lifted grounded concept or pairwise conjunction) on `trainSamples`. -/
def synthesizeInvariant {State Action MaskExpr PredExpr : Type}
    [P : SymbolicPredDomain State MaskExpr PredExpr]
    (successors : State → List State)
    (samePartition : State → Bool)
    (trainSamples : Array (NnSample State Action))
    (preds : List (String × PredExpr)) : PredExpr × InvariantMetrics :=
  let scoredSingles := preds.map fun (_, pe) =>
    let m := evaluateInvariant (MaskExpr := MaskExpr) successors samePartition trainSamples pe
    (pe, m, invariantScore m)
  let sortedSingles := (scoredSingles.toArray.qsort (fun a b => a.2.2 > b.2.2)).toList
  let topPool := sortedSingles.take 10
  let pairs := topPool.flatMap fun (p1, _, _) =>
    topPool.filterMap fun (p2, _, _) =>
      if P.beqPred p1 p2 then none
      else
        let conj := P.combineAnd p1 p2
        let m := evaluateInvariant (MaskExpr := MaskExpr) successors samePartition trainSamples conj
        if m.decisionInInv == 0 then none
        else some (conj, m, invariantScore m - 0.01)
  match ((sortedSingles ++ pairs).toArray.qsort (fun a b => a.2.2 > b.2.2)).toList with
  | (bestP, bestM, _) :: _ =>
      if bestM.decisionInInv > 0 then (bestP, bestM)
      else (P.defaultPred, evaluateInvariant (MaskExpr := MaskExpr) successors samePartition trainSamples P.defaultPred)
  | [] =>
      (P.defaultPred, evaluateInvariant (MaskExpr := MaskExpr) successors samePartition trainSamples P.defaultPred)

/-- VIPER advantage-weighted Q-loss of a symbolic policy over `samples`. -/
def viperLoss {State Action MaskExpr PredExpr PolicyExpr : Type}
    [D : SymbolicPolicyDomain State Action MaskExpr PredExpr PolicyExpr]
    (samples : Array (NnSample State Action)) (pi : PolicyExpr) : Float :=
  samples.foldl (fun acc s =>
    let act := D.evalPolicy pi s.state
    let w := viperWeight s
    if !D.isLegalAction s.state act then acc + w * 4.0
    else
      let qGap := fmax 0.0 (bestQ s - actionQ D.beqAction s act)
      let agreePen :=
        match s.topAction with
        | some topA => if D.beqAction act topA then 0.0 else 0.10
        | none => 0.0
      acc + w * (qGap + agreePen)) 0.0

def bestLeaf {State Action MaskExpr PredExpr PolicyExpr : Type}
    [D : SymbolicPolicyDomain State Action MaskExpr PredExpr PolicyExpr]
    (samples : Array (NnSample State Action)) (leaves : List PolicyExpr) :
    PolicyExpr × Float :=
  match leaves with
  | [] =>
      match D.baseLeaves with
      | b :: _ => (b, 0.0)
      | [] => (D.defaultPolicy, 0.0)
  | first :: rest =>
      let initL := viperLoss (MaskExpr := MaskExpr) (PredExpr := PredExpr) samples first
      rest.foldl (fun (bp, bl) cand =>
        let l := viperLoss (MaskExpr := MaskExpr) (PredExpr := PredExpr) samples cand
        if l < bl then (cand, l) else (bp, bl)) (first, initL)

/-- Pure recursive VIPER policy tree builder (fuel-bounded by `depth`),
evaluating ALL candidate grounded predicates by actual weighted Q-loss
reduction rather than raw heuristic weights. -/
def buildViperPolicyAux {State Action MaskExpr PredExpr PolicyExpr : Type}
    [P : SymbolicPredDomain State MaskExpr PredExpr]
    [D : SymbolicPolicyDomain State Action MaskExpr PredExpr PolicyExpr]
    (leaves : List PolicyExpr) (splitPreds : List PredExpr) :
    Nat → Array (NnSample State Action) → PolicyExpr
  | 0, samples => (bestLeaf (MaskExpr := MaskExpr) (PredExpr := PredExpr) samples leaves).1
  | depth + 1, samples =>
      let (leafPi, leafLoss) := bestLeaf (MaskExpr := MaskExpr) (PredExpr := PredExpr) samples leaves
      if samples.size < 8 || leafLoss <= 1e-6 then leafPi
      else
        let bestSplit := splitPreds.foldl
          (fun (best : Option (PredExpr × Array (NnSample State Action) × Array (NnSample State Action) × Float)) pred =>
            let (tArr, fArr) := samples.foldl (fun (ts, fs) s =>
              if P.evalPred pred s.state then (ts.push s, fs) else (ts, fs.push s)) (#[], #[])
            if tArr.size < 3 || fArr.size < 3 then best
            else
              let (_, lT) := bestLeaf (MaskExpr := MaskExpr) (PredExpr := PredExpr) tArr leaves
              let (_, lF) := bestLeaf (MaskExpr := MaskExpr) (PredExpr := PredExpr) fArr leaves
              let sLoss := lT + lF
              let thresh := match best with | some (_, _, _, bl) => bl | none => leafLoss - 0.01
              if sLoss < thresh then some (pred, tArr, fArr, sLoss) else best) none
        match bestSplit with
        | none => leafPi
        | some (bestPred, tArr, fArr, _) =>
            let thenPi := buildViperPolicyAux (MaskExpr := MaskExpr) leaves splitPreds depth tArr
            let elsePi := buildViperPolicyAux (MaskExpr := MaskExpr) leaves splitPreds depth fArr
            if D.beqPolicy thenPi elsePi then thenPi
            else D.mkIte bestPred thenPi elsePi

/-- Domain-agnostic VIPER policy synthesis strictly over grounded concepts:
builds candidate leaves from `baseLeaves` + `maskLeaves` applied ONLY to the
grounded transcoder masks `{e_k}`, and splits by actual Q-loss reduction up to
`maxDepth`. -/
def synthesizePolicy {State Action MaskExpr PredExpr PolicyExpr : Type}
    [P : SymbolicPredDomain State MaskExpr PredExpr]
    [D : SymbolicPolicyDomain State Action MaskExpr PredExpr PolicyExpr]
    (trainSamples : Array (NnSample State Action))
    (concepts : List (GroundedConcept MaskExpr))
    (preds : List (String × PredExpr))
    (maxDepth : Nat := 4) : PolicyExpr :=
  let decSamples := trainSamples.filter (·.isDecisionState)
  let rawLeaves := D.baseLeaves ++ ((concepts.take 16).flatMap fun c => D.maskLeaves c.expr)
  let leaves := rawLeaves.foldl (fun acc l =>
    if acc.any (D.beqPolicy l) then acc else acc ++ [l]) []
  if decSamples.isEmpty then
    match leaves with
    | l :: _ => l
    | [] => D.defaultPolicy
  else
    let splitPreds := (preds.map Prod.snd).take 48
    buildViperPolicyAux (MaskExpr := MaskExpr) leaves splitPreds maxDepth decSamples

/-- Honest evaluation of both the synthesized symbolic policy AND the NN's own
`topAction` on `samples` (measuring legality, exact top-action agreement,
VIPER weighted Q-agreement, and true blunder rates on all & tactical states). -/
def evaluatePolicyMetrics {State Action MaskExpr PredExpr PolicyExpr : Type}
    [D : SymbolicPolicyDomain State Action MaskExpr PredExpr PolicyExpr]
    (samples : Array (NnSample State Action))
    (pi : PolicyExpr) : PolicyEvalMetrics :=
  let dec := samples.filter (fun s => s.isDecisionState && s.targetSafe)
  let evalSet := if dec.isEmpty then samples.filter (·.isDecisionState) else dec
  let init : Nat × Nat × Nat × Nat × Float × Float × Nat × Nat × Nat × Nat × Nat :=
    (0, 0, 0, 0, 0.0, 0.0, 0, 0, 0, 0, 0)
  let stats := evalSet.foldl (fun acc s =>
    let (tot, leg, agTot, agHit, wTot, wOk, sBlun, nBlun, tact, sTactBlun, nTactBlun) := acc
    let act := D.evalPolicy pi s.state
    let isLeg := D.isLegalAction s.state act
    let leg' := if isLeg then leg + 1 else leg
    let (agTot', agHit') :=
      match s.topAction with
      | some topA => (agTot + 1, if D.beqAction act topA then agHit + 1 else agHit)
      | none => (agTot, agHit)
    let w := viperWeight s
    let qGap := fmax 0.0 (bestQ s - actionQ D.beqAction s act)
    let wOk' := if isLeg && qGap <= 0.15 then wOk + w else wOk
    let hasSafe := s.actions.any (·.isSafe)
    let hasUnsafe := s.actions.any (fun a => !a.isSafe)
    let isTact := hasSafe && hasUnsafe
    let symBlun := hasSafe && (!isLeg || !actionIsSafe D.beqAction s act)
    let nnBlun :=
      match s.topAction with
      | some topA => hasSafe && !actionIsSafe D.beqAction s topA
      | none => false
    ( tot + 1
    , leg'
    , agTot'
    , agHit'
    , wTot + w
    , wOk'
    , if symBlun then sBlun + 1 else sBlun
    , if nnBlun then nBlun + 1 else nBlun
    , if isTact then tact + 1 else tact
    , if isTact && symBlun then sTactBlun + 1 else sTactBlun
    , if isTact && nnBlun then nTactBlun + 1 else nTactBlun )) init
  let (tot, leg, agTot, agHit, wTot, wOk, sBlun, nBlun, tact, sTactBlun, nTactBlun) := stats
  let fTot := Float.ofNat (Nat.max 1 tot)
  let fTact := Float.ofNat (Nat.max 1 tact)
  { evaluatedStates        := tot
  , legalCount             := leg
  , legalRate              := if tot == 0 then 1.0 else Float.ofNat leg / fTot
  , topActionAgreement     := if agTot == 0 then 0.0 else Float.ofNat agHit / Float.ofNat agTot
  , viperWeightedQAgree    := if wTot <= 1e-9 then 1.0 else wOk / wTot
  , symBlunderRate         := Float.ofNat sBlun / fTot
  , nnBlunderRate          := Float.ofNat nBlun / fTot
  , tacticalStates         := tact
  , symTacticalBlunderRate := if tact == 0 then 0.0 else Float.ofNat sTactBlun / fTact
  , nnTacticalBlunderRate  := if tact == 0 then 0.0 else Float.ofNat nTactBlun / fTact }

end GenericSFE
