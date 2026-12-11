import CheckersCore.State
import CheckersSynth.Types
import CheckersSynth.CheckersDomain
import GenericSFE.Algebra

/-!
# `CheckersSynth.Relational`

Thin conversion layer splitting each `BoardSample` cleanly into:
1. `toGenericSample : NnSample BoardState AtomicMove` — carries **ONLY NN
   outputs** (`nnSafe` from `V_NN`, `qVal`, `policyProb`, and genuine per-piece
   `entityLatents`), never tablebase `wld` or `ActionQ.isSafe`, and never
   fabricates synthetic latents.
2. `toEvalTruth : EvalTruth AtomicMove` — carries exact retrograde-oracle
   ground truth (`wld`, `ActionQ.isSafe`), used strictly for post-hoc evaluation.
-/

namespace CheckersSynth

open CheckersCore
open GenericSFE

/-- Convert a `BoardSample` to a tablebase-blind `GenericSFE.NnSample`. -/
def BoardSample.toGenericSample (s : BoardSample) : NnSample BoardState AtomicMove :=
  { state            := s.toBoardState
  , isDecisionState  := !s.whiteTurn
  , nnSafe           := s.nnSafe
  , importanceWeight := s.advantageWeight
  , actions          := s.actionsQ.map fun aq =>
      { action := aq.move, qVal := aq.qVal, policyProb := aq.policyProb }
  , topAction        := s.nnTopLegalMove
  , entityLatents    := s.entityLatents
  , isHeldOut        := s.isHeldOut }

/-- Extract exact post-hoc oracle truth (`EvalTruth`), never passed to
`GenericSFE` synthesis. -/
def BoardSample.toEvalTruth (s : BoardSample) : EvalTruth AtomicMove :=
  { oracleSafe       := s.isSafeBlack
  , actionOracleSafe := s.actionsQ.map fun aq => (aq.move, aq.isSafe) }

end CheckersSynth
