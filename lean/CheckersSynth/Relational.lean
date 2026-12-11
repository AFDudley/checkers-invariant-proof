import CheckersCore.State
import CheckersSynth.Types
import CheckersSynth.CheckersDomain
import GenericSFE.Algebra

/-!
# `CheckersSynth.Relational`

Thin conversion layer splitting each `BoardSample` cleanly into:
1. `toGenericSample : NnSample BoardState AtomicMove` — carries **ONLY NN
   outputs** (`nnSafe` from `V_NN`, `qVal`, `policyProb`, `entityLatents`),
   never tablebase `wld` or `ActionQ.isSafe`.
2. `toEvalTruth : EvalTruth AtomicMove` — carries exact retrograde-oracle
   ground truth (`wld`, `ActionQ.isSafe`), used strictly for post-hoc evaluation.
-/

namespace CheckersSynth

open CheckersCore
open GenericSFE

/-- Convert a `BoardSample` to a tablebase-blind `GenericSFE.NnSample`. -/
def BoardSample.toGenericSample (s : BoardSample) : NnSample BoardState AtomicMove :=
  let elats : Array EntityLatent :=
    if !s.entityLatents.isEmpty then s.entityLatents
    else
      let topK := Nat.min s.saeTopIdx.size s.saeTopVal.size
      s.pieces.foldl (fun acc p =>
        let pW := Float.abs p.nodeAttr
        if pW <= 1e-6 then acc
        else
          (List.range (Nat.min 8 topK)).foldl (fun a i =>
            let act := s.saeTopVal[i]! * pW
            if act > 1e-6 then
              a.push { entityIdx := p.physSq.toNat, latentIdx := s.saeTopIdx[i]!, activation := act }
            else a) acc) #[]
  { state            := s.toBoardState
  , isDecisionState  := !s.whiteTurn
  , nnSafe           := s.nnSafe
  , importanceWeight := s.advantageWeight
  , actions          := s.actionsQ.map fun aq =>
      { action := aq.move, qVal := aq.qVal, policyProb := aq.policyProb }
  , topAction        := s.nnTopLegalMove
  , entityLatents    := elats
  , isHeldOut        := s.isHeldOut }

/-- Extract exact post-hoc oracle truth (`EvalTruth`), never passed to
`GenericSFE` synthesis. -/
def BoardSample.toEvalTruth (s : BoardSample) : EvalTruth AtomicMove :=
  { oracleSafe       := s.isSafeBlack
  , actionOracleSafe := s.actionsQ.map fun aq => (aq.move, aq.isSafe) }

end CheckersSynth
