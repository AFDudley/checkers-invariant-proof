import CheckersCore.State
import CheckersSynth.Types
import CheckersSynth.CheckersDomain
import GenericSFE.Algebra

/-!
# `CheckersSynth.Relational`

Thin conversion layer mapping `BoardSample` into the domain-agnostic
`GenericSFE.NnSample BoardState AtomicMove`. All checkers-hardcoded atom
builders (`captureThreatAtom`, `diagRayReachAtom`, `buildStratumAtoms`,
`scoreAttentionEdges`, `extractNnSpatialMasks`, `synthesizeStratumFortress`)
have been deleted and replaced by `GenericSFE.Grounding` and
`GenericSFE.Compose`.
-/

namespace CheckersSynth

open CheckersCore
open GenericSFE

/-- Convert a `BoardSample` to a domain-agnostic `GenericSFE.NnSample`.
When `entityLatents` is populated by the GPU transcoder export, passes it
directly; otherwise projects `(pieces, saeTopIdx/saeTopVal)` into entity-latent
entries without any board-geometry assumptions. -/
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
  , targetSafe       := s.isSafeBlack
  , importanceWeight := s.advantageWeight
  , actions          := s.actionsQ.map fun aq =>
      { action := aq.move, qVal := aq.qVal, policyProb := aq.policyProb, isSafe := aq.isSafe }
  , topAction        := s.nnTopLegalMove
  , entityLatents    := elats
  , isHeldOut        := s.isHeldOut }

end CheckersSynth
