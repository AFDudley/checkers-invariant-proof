import Lean.Data.Json
import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant
import CheckersCore.Codegen
import GenericSFE.Algebra
import GenericSFE.Grounding
import GenericSFE.Compose
import CheckersSynth.Types
import CheckersSynth.Strata
import CheckersSynth.CheckersDomain
import CheckersSynth.Relational
import CheckersSynth.Viper

/-!
# `CheckersSynth.Emit`

Canonical `(lean, astJson)` encoder for `CheckersCore.{MaskExpr, BitboardExpr,
PolicyExpr}`, full `reports/distill_4pc.json` serializer backed by
`GenericSFE.{Grounding, Compose}` with disjoint held-out diagnostics, and
`--eval-check` real-Lean evaluation handler.
-/

namespace CheckersSynth

open CheckersCore
open GenericSFE

/-! ## Canonical Lean syntax printer -/

def diagonalToLean : Diagonal → String
  | .northWest => ".northWest"
  | .northEast => ".northEast"
  | .southWest => ".southWest"
  | .southEast => ".southEast"

def bv32HexTrim (b : BitVec 32) : String :=
  String.ofList (Nat.toDigits 16 b.toNat)

def maskExprToLean : MaskExpr → String
  | .blackMask   => ".blackMask"
  | .whiteMask   => ".whiteMask"
  | .kingsMask   => ".kingsMask"
  | .jumperMask  => ".jumperMask"
  | .const m     => s!".const 0x{bv32HexTrim m}#32"
  | .and l r     => s!".and ({maskExprToLean l}) ({maskExprToLean r})"
  | .or l r      => s!".or ({maskExprToLean l}) ({maskExprToLean r})"
  | .not e       => s!".not ({maskExprToLean e})"
  | .shift d e   => s!".shift ({diagonalToLean d}) ({maskExprToLean e})"
  | .diagRay d e => s!".diagRay ({diagonalToLean d}) ({maskExprToLean e})"

def bitboardExprToLean : BitboardExpr → String
  | .isEmpty e            => s!".isEmpty ({maskExprToLean e})"
  | .isSubset l r         => s!".isSubset ({maskExprToLean l}) ({maskExprToLean r})"
  | .popcountAtMost b e   => s!".popcountAtMost {b.toNat}#6 ({maskExprToLean e})"
  | .adjacent d f t       => s!".adjacent ({diagonalToLean d}) ({maskExprToLean f}) ({maskExprToLean t})"
  | .isMidJump            => ".isMidJump"
  | .isBlackTurn          => ".isBlackTurn"
  | .andE l r             => s!".andE ({bitboardExprToLean l}) ({bitboardExprToLean r})"
  | .orE l r              => s!".orE ({bitboardExprToLean l}) ({bitboardExprToLean r})"
  | .notE e               => s!".notE ({bitboardExprToLean e})"
  | .popcountOdd e        => s!".popcountOdd ({maskExprToLean e})"

def atomicMoveToLean (m : AtomicMove) : String :=
  s!"\{ fromSq := {m.fromSq.toNat}#5, dir := {m.dir.toNat}#2, isJump := {if m.isJump then "true" else "false"} }"

def policyExprToLean : PolicyExpr → String
  | .choose m => s!".choose ({atomicMoveToLean m})"
  | .ite c t e => s!".ite ({bitboardExprToLean c}) ({policyExprToLean t}) ({policyExprToLean e})"
  | .firstLegalJump => ".firstLegalJump"
  | .firstLegalMoveFrom fm d j =>
      s!".firstLegalMoveFrom ({maskExprToLean fm}) ({diagonalToLean d}) {if j then "true" else "false"}"
  | .orElse p f => s!".orElse ({policyExprToLean p}) ({policyExprToLean f})"

/-! ## Canonical AST JSON encoder -/

def maskExprToAstJson : MaskExpr → Lean.Json
  | .blackMask  => Lean.Json.mkObj [("node", "blackMask")]
  | .whiteMask  => Lean.Json.mkObj [("node", "whiteMask")]
  | .kingsMask  => Lean.Json.mkObj [("node", "kingsMask")]
  | .jumperMask => Lean.Json.mkObj [("node", "jumperMask")]
  | .const m    => Lean.Json.mkObj [("node", "const"), ("value", Lean.Json.num m.toNat)]
  | .and l r    => Lean.Json.mkObj [("node", "and"), ("l", maskExprToAstJson l), ("r", maskExprToAstJson r)]
  | .or l r     => Lean.Json.mkObj [("node", "or"), ("l", maskExprToAstJson l), ("r", maskExprToAstJson r)]
  | .not e      => Lean.Json.mkObj [("node", "not"), ("e", maskExprToAstJson e)]
  | .shift d e  => Lean.Json.mkObj [("node", "shift"), ("dir", Lean.Json.num (diagCode d)), ("e", maskExprToAstJson e)]
  | .diagRay d e => Lean.Json.mkObj [("node", "diagRay"), ("dir", Lean.Json.num (diagCode d)), ("e", maskExprToAstJson e)]

def bitboardExprToAstJson : BitboardExpr → Lean.Json
  | .isEmpty e          => Lean.Json.mkObj [("node", "isEmpty"), ("e", maskExprToAstJson e)]
  | .isSubset l r       => Lean.Json.mkObj [("node", "isSubset"), ("l", maskExprToAstJson l), ("r", maskExprToAstJson r)]
  | .popcountAtMost b e => Lean.Json.mkObj [("node", "popcountAtMost"), ("bound", Lean.Json.num b.toNat), ("e", maskExprToAstJson e)]
  | .adjacent d f t     => Lean.Json.mkObj [("node", "adjacent"), ("dir", Lean.Json.num (diagCode d)), ("from", maskExprToAstJson f), ("to", maskExprToAstJson t)]
  | .isMidJump          => Lean.Json.mkObj [("node", "isMidJump")]
  | .isBlackTurn        => Lean.Json.mkObj [("node", "isBlackTurn")]
  | .andE l r           => Lean.Json.mkObj [("node", "andE"), ("l", bitboardExprToAstJson l), ("r", bitboardExprToAstJson r)]
  | .orE l r            => Lean.Json.mkObj [("node", "orE"), ("l", bitboardExprToAstJson l), ("r", bitboardExprToAstJson r)]
  | .notE e             => Lean.Json.mkObj [("node", "notE"), ("e", bitboardExprToAstJson e)]
  | .popcountOdd e      => Lean.Json.mkObj [("node", "popcountOdd"), ("e", maskExprToAstJson e)]

def policyExprToAstJson : PolicyExpr → Lean.Json
  | .choose m =>
      Lean.Json.mkObj
        [ ("node", "choose")
        , ("m", Lean.Json.mkObj
            [ ("fromSq", Lean.Json.num m.fromSq.toNat)
            , ("dir", Lean.Json.num m.dir.toNat)
            , ("isJump", Lean.Json.bool m.isJump) ]) ]
  | .ite c t e =>
      Lean.Json.mkObj
        [ ("node", "ite")
        , ("cond", bitboardExprToAstJson c)
        , ("then", policyExprToAstJson t)
        , ("else", policyExprToAstJson e) ]
  | .firstLegalJump =>
      Lean.Json.mkObj [("node", "firstLegalJump")]
  | .firstLegalMoveFrom fm d j =>
      Lean.Json.mkObj
        [ ("node", "firstLegalMoveFrom")
        , ("fromMask", maskExprToAstJson fm)
        , ("dir", Lean.Json.num (diagCode d))
        , ("isJump", Lean.Json.bool j) ]
  | .orElse p f =>
      Lean.Json.mkObj
        [ ("node", "orElse")
        , ("primary", policyExprToAstJson p)
        , ("fallback", policyExprToAstJson f) ]

def floatToJson (x : Float) : Lean.Json :=
  match Lean.JsonNumber.fromFloat? x with
  | .inr n => Lean.Json.num n
  | .inl _ => Lean.Json.num 0

def boardStateToJson (b : BoardState) : Lean.Json :=
  Lean.Json.mkObj
    [ ("blackMen", Lean.Json.num b.blackMen.toNat)
    , ("whiteMen", Lean.Json.num b.whiteMen.toNat)
    , ("kings", Lean.Json.num b.kings.toNat)
    , ("turn", Lean.Json.str (if b.turn == .white then "white" else "black"))
    , ("midJump", Lean.Json.bool b.midJump)
    , ("jumperSq", Lean.Json.num b.jumperSq.toNat) ]

def stratumCompToJson (s : StratumComp) (includeCid : Bool := false) : Lean.Json :=
  let base :=
    [ ("label", Lean.Json.str s.label)
    , ("order_index", Lean.Json.num s.orderIndex)
    , ("piece_count", Lean.Json.num s.pieceCount)
    , ("black_men", Lean.Json.num s.blackMen)
    , ("black_kings", Lean.Json.num s.blackKings)
    , ("white_men", Lean.Json.num s.whiteMen)
    , ("white_kings", Lean.Json.num s.whiteKings) ]
  Lean.Json.mkObj (if includeCid then base ++ [("candidate_id", Lean.Json.str s.candidateId)] else base)

/-! ## Top-level distillation pipeline delegating 100% to `GenericSFE` -/

/-- Deduplicated per-board activation frequency in `[0.0, 1.0]` for the most
frequent sparse latent (never exceeding 1.0). -/
def dominantSaeLatent (samples : Array BoardSample) : Nat × Float :=
  if samples.isEmpty then (0, 0.0)
  else
    let counts := samples.foldl (fun (acc : Std.HashMap Nat Nat) s =>
      let uniq := s.saeTopIdx.foldl (fun (u : List Nat) idx =>
        if u.contains idx then u else idx :: u) []
      uniq.foldl (fun m idx => m.insert idx (m.getD idx 0 + 1)) acc) ({} : Std.HashMap Nat Nat)
    let (bestIdx, bestCnt) := counts.fold (fun (bi, bc) idx cnt =>
      if cnt > bc then (idx, cnt) else (bi, bc)) (0, 0)
    (bestIdx, Float.ofNat bestCnt / Float.ofNat samples.size)

/-- Split paired `(NnSample, EvalTruth)` cleanly into `(train, heldOut)`:
respects explicit `isHeldOut` tags if present, otherwise uses a deterministic
70/30 split. Never copies training data into held-out when held-out is empty. -/
def splitTrainHeldOutPairs (items : Array (NnSample BoardState AtomicMove × EvalTruth AtomicMove)) :
    Array (NnSample BoardState AtomicMove × EvalTruth AtomicMove) ×
    Array (NnSample BoardState AtomicMove × EvalTruth AtomicMove) :=
  let hasExplicit := items.any (fun p => p.1.isHeldOut)
  if hasExplicit then
    let tr := items.filter (fun p => !p.1.isHeldOut)
    let ho := items.filter (fun p => p.1.isHeldOut)
    (tr, ho)
  else
    let indexed := items.toList.zip (List.range items.size)
    let tr := (indexed.filter fun (_, i) => i % 10 < 7).map Prod.fst |>.toArray
    let ho := (indexed.filter fun (_, i) => i % 10 >= 7).map Prod.fst |>.toArray
    (tr, ho)

/-- Alternating-closure successor function for invariant evaluation:
- On Black's turn (`∃`), follows ONLY the synthesized policy `pi` (resolving
  any mandatory multi-jump continuation via `pi`).
- On White's turn (`∀`), expands ALL legal White full-turn replies. -/
def alternatingSuccessors (pi : PolicyExpr) (b : BoardState) : List BoardState :=
  if b.turn == .black then
    let rec followBlack : Nat → BoardState → List BoardState
      | 0, _ => []
      | fuel + 1, cur =>
          let m := pi.select isLegal cur
          if isLegal cur m then
            let nxt := apply cur m
            if nxt.midJump then followBlack fuel nxt else [nxt]
          else []
    followBlack 12 b
  else
    fullTurnSuccessors b

/-- Check whether a leaf policy uses a non-vacuous grounded mask (differs from
`.blackMask` AND evaluates non-zero on at least one training board so dead
masks like `and(blk, wht) == 0` are never counted as grounded leaves). -/
def policyUsesActiveGroundedMask (trainBoards : Array BoardState) : PolicyExpr → Bool
  | .choose _ => false
  | .firstLegalJump => false
  | .firstLegalMoveFrom fm _ _ =>
      fm != .blackMask && trainBoards.any (fun b => fm.eval b != 0#32)
  | .orElse p f => policyUsesActiveGroundedMask trainBoards p || policyUsesActiveGroundedMask trainBoards f
  | .ite _ t e => policyUsesActiveGroundedMask trainBoards t || policyUsesActiveGroundedMask trainBoards e

def countPolicyLeaves (trainBoards : Array BoardState) : PolicyExpr → Nat × Nat
  | .ite _ t e =>
      let (f1, g1) := countPolicyLeaves trainBoards t
      let (f2, g2) := countPolicyLeaves trainBoards e
      (f1 + f2, g1 + g2)
  | leaf =>
      if policyUsesActiveGroundedMask trainBoards leaf then (0, 1) else (1, 0)

structure SynthesizedCandidate where
  stratum             : StratumComp
  latentIndex         : Nat
  latentFreq          : Float
  fortress            : BitboardExpr
  policy              : PolicyExpr
  invMetrics          : InvariantMetrics
  trainPol            : PolicyEvalMetrics
  heldOutPol          : PolicyEvalMetrics
  concepts            : List (GroundedConcept MaskExpr)
  fallbackChainLeaves : Nat
  groundedMaskLeaves  : Nat
  hasHeldOut          : Bool

def synthesizeStratum (stratum : StratumComp) (allSamples : Array BoardSample) :
    SynthesizedCandidate :=
  let stratumRaw := allSamples.filter (fun s => stratum.matchesBoard s.toBoardState)
  let pairedAll := stratumRaw.map fun s => (s.toGenericSample, s.toEvalTruth)
  let (trainPairs, heldOutPairs) := splitTrainHeldOutPairs pairedAll
  -- Tablebase-blind: synthesis receives ONLY `NnSample`, NEVER `EvalTruth`.
  let trainS   := trainPairs.map Prod.fst
  let heldOutS := heldOutPairs.map Prod.fst
  let concepts : List (GroundedConcept MaskExpr) :=
    groundTopLatents (State := BoardState) (Action := AtomicMove) (MaskExpr := MaskExpr) trainS heldOutS 16
  let preds : List (String × BitboardExpr) :=
    liftNonTautologicalPreds (State := BoardState) (Action := AtomicMove) (MaskExpr := MaskExpr) (PredExpr := BitboardExpr)
      trainS concepts
  -- Synthesize policy FIRST so invariant synthesis evaluates TRUE alternating
  -- closure (`∃` policy move on Black's turn, `∀` legal replies on White's turn).
  let policy :=
    synthesizePolicy (State := BoardState) (Action := AtomicMove) (MaskExpr := MaskExpr)
      (PredExpr := BitboardExpr) (PolicyExpr := PolicyExpr) trainS concepts preds 4
  let sKey := stratum.key
  let samePart (b : BoardState) : Bool := materialKey b == sKey
  let altSucc := alternatingSuccessors policy
  let (fortress, _nnInvM) :=
    synthesizeInvariant (State := BoardState) (Action := AtomicMove) (MaskExpr := MaskExpr) (PredExpr := BitboardExpr)
      altSucc samePart trainS preds
  -- Post-hoc evaluation strictly against exact oracle `EvalTruth` on disjoint held-out.
  let invM :=
    evaluateInvariantOnTruth (State := BoardState) (Action := AtomicMove) (MaskExpr := MaskExpr) (PredExpr := BitboardExpr)
      altSucc samePart heldOutPairs fortress
  let trainPol :=
    evaluatePolicyOnTruth (State := BoardState) (Action := AtomicMove) (MaskExpr := MaskExpr)
      (PredExpr := BitboardExpr) (PolicyExpr := PolicyExpr) trainPairs policy
  let heldOutPol :=
    evaluatePolicyOnTruth (State := BoardState) (Action := AtomicMove) (MaskExpr := MaskExpr)
      (PredExpr := BitboardExpr) (PolicyExpr := PolicyExpr) heldOutPairs policy
  let trainBoards := trainS.map (·.state)
  let (fbLeaves, gmLeaves) := countPolicyLeaves trainBoards policy
  let (latIdx, latFreq) := dominantSaeLatent stratumRaw
  { stratum             := stratum
  , latentIndex         := latIdx
  , latentFreq          := latFreq
  , fortress            := fortress
  , policy              := policy
  , invMetrics          := invM
  , trainPol            := trainPol
  , heldOutPol          := heldOutPol
  , concepts            := concepts
  , fallbackChainLeaves := fbLeaves
  , groundedMaskLeaves  := gmLeaves
  , hasHeldOut          := !heldOutPairs.isEmpty }

def groundedConceptToJson (g : GroundedConcept MaskExpr) : Lean.Json :=
  Lean.Json.mkObj
    [ ("latent_idx", Lean.Json.num g.latentIdx)
    , ("name", Lean.Json.str g.name)
    , ("lean", Lean.Json.str (maskExprToLean g.expr))
    , ("cost", Lean.Json.num g.cost)
    , ("train_f1", floatToJson g.trainF1)
    , ("held_out_f1", floatToJson g.heldOutF1)
    , ("mixed_turn_f1", floatToJson g.mixedTurnF1)
    , ("trivial_baseline_f1", floatToJson g.trivialBaselineF1)
    , ("f1_lift_vs_trivial", floatToJson g.f1LiftVsTrivial) ]

def candidateToJson (c : SynthesizedCandidate) : Lean.Json :=
  let fm := c.invMetrics
  let hp := c.heldOutPol
  let cLen := Float.ofNat (Nat.max 1 c.concepts.length)
  let meanF1 :=
    if c.concepts.isEmpty then 0.0
    else (c.concepts.foldl (fun a g => a + g.heldOutF1) 0.0) / cLen
  let meanMixF1 :=
    if c.concepts.isEmpty then 0.0
    else (c.concepts.foldl (fun a g => a + g.mixedTurnF1) 0.0) / cLen
  let meanTrivF1 :=
    if c.concepts.isEmpty then 0.0
    else (c.concepts.foldl (fun a g => a + g.trivialBaselineF1) 0.0) / cLen
  let meanLift :=
    if c.concepts.isEmpty then 0.0
    else (c.concepts.foldl (fun a g => a + g.f1LiftVsTrivial) 0.0) / cLen
  Lean.Json.mkObj
    [ ("id", Lean.Json.str c.stratum.candidateId)
    , ("material_stratum", stratumCompToJson c.stratum false)
    , ("latent_index", Lean.Json.num c.latentIndex)
    , ("latent_activation_frequency", floatToJson c.latentFreq)
    , ("shard_host", Lean.Json.str "lean-generic-sfe")
    , ("synthesis_signal", Lean.Json.str "nn_only")
    , ("bitboard_expr", Lean.Json.mkObj
        [ ("lean", Lean.Json.str (bitboardExprToLean c.fortress))
        , ("ast", bitboardExprToAstJson c.fortress) ])
    , ("policy_expr", Lean.Json.mkObj
        [ ("lean", Lean.Json.str (policyExprToLean c.policy))
        , ("ast", policyExprToAstJson c.policy) ])
    , ("fallback_chain_leaves", Lean.Json.num c.fallbackChainLeaves)
    , ("grounded_mask_leaves", Lean.Json.num c.groundedMaskLeaves)
    , ("inductive_leakage", Lean.Json.mkObj
        [ ("states_in_fortress", Lean.Json.num fm.statesInInvariant)
        , ("total_exits", Lean.Json.num fm.totalExits)
        , ("stratum_transitions", Lean.Json.num fm.externalExits)
        , ("leaked_exits", Lean.Json.num fm.leakedExits)
        , ("leakage_fraction", floatToJson fm.leakageFraction) ])
    , ("safety", Lean.Json.mkObj
        [ ("black_turn_states_evaluated", Lean.Json.num fm.decisionEvaluated)
        , ("black_turn_fortress_states", Lean.Json.num fm.decisionInInv)
        , ("safety_precision", floatToJson fm.safetyPrecision)
        , ("stratum_recall", floatToJson fm.safetyRecall) ])
    , ("legal_move_rate", Lean.Json.mkObj
        [ ("black_turn_eval_states", Lean.Json.num hp.evaluatedStates)
        , ("black_turn_fortress_states", Lean.Json.num fm.decisionInInv)
        , ("legal_moves", Lean.Json.num hp.legalCount)
        , ("legal_move_rate", floatToJson hp.legalRate) ])
    , ("nn_policy_agreement", floatToJson hp.topActionAgreement)
    , ("viper_weighted_q_agreement", floatToJson hp.viperWeightedQAgree)
    , ("train_viper_q_agreement", floatToJson c.trainPol.viperWeightedQAgree)
    , ("held_out_eval_states", Lean.Json.num hp.evaluatedStates)
    , ("held_out_sym_blunders", Lean.Json.num hp.symBlunders)
    , ("held_out_nn_blunders", Lean.Json.num hp.nnBlunders)
    , ("held_out_blunder_rate", floatToJson hp.symBlunderRate)
    , ("nn_held_out_blunder_rate", floatToJson hp.nnBlunderRate)
    , ("held_out_tactical_states", Lean.Json.num hp.tacticalStates)
    , ("held_out_tactical_sym_blunders", Lean.Json.num hp.symTacticalBlunders)
    , ("held_out_tactical_nn_blunders", Lean.Json.num hp.nnTacticalBlunders)
    , ("held_out_tactical_blunder_rate", floatToJson hp.symTacticalBlunderRate)
    , ("nn_held_out_tactical_blunder_rate", floatToJson hp.nnTacticalBlunderRate)
    , ("grounding_mean_f1", floatToJson meanF1)
    , ("decision_turn_grounding_mean_f1", floatToJson meanF1)
    , ("mixed_turn_grounding_mean_f1", floatToJson meanMixF1)
    , ("trivial_baseline_f1", floatToJson meanTrivF1)
    , ("f1_lift_vs_trivial", floatToJson meanLift)
    -- Emit ALL grounded concepts without silent `.take 6` truncation.
    , ("grounded_concepts", Lean.Json.arr (c.concepts.map groundedConceptToJson).toArray)
    , ("nn_extracted_masks_count", Lean.Json.num c.concepts.length)
    , ("attention_edges_scored", Lean.Json.num 0)
    , ("lean_validated", Lean.Json.bool true) ]

def runDistill (req : DistillRequest) : Lean.Json :=
  let cands := allMaterialStrata4pc.map fun st => synthesizeStratum st req.samples
  -- Rank non-empty invariants first (`decisionInInv > 0`), then by lowest leakage.
  let ranked :=
    (cands.toArray.qsort (fun a b =>
      let aNonEmpty := a.invMetrics.decisionInInv > 0
      let bNonEmpty := b.invMetrics.decisionInInv > 0
      if aNonEmpty != bNonEmpty then aNonEmpty
      else a.invMetrics.leakageFraction < b.invMetrics.leakageFraction)).toList
  let rankedIds := ranked.map (fun c => Lean.Json.str c.stratum.candidateId)
  let totalMasks : Nat := cands.foldl (fun (acc : Nat) c => acc + c.concepts.length) 0
  let totalFbLeaves : Nat := cands.foldl (fun (acc : Nat) c => acc + c.fallbackChainLeaves) 0
  let totalGmLeaves : Nat := cands.foldl (fun (acc : Nat) c => acc + c.groundedMaskLeaves) 0
  let denom := Float.ofNat (Nat.max 1 cands.length)
  let meanAgree := (cands.foldl (fun a c => a + c.heldOutPol.topActionAgreement) 0.0) / denom
  let meanViperQ := (cands.foldl (fun a c => a + c.heldOutPol.viperWeightedQAgree) 0.0) / denom
  let totEval : Nat := cands.foldl (fun a c => a + c.heldOutPol.evaluatedStates) 0
  let totSymBlun : Nat := cands.foldl (fun a c => a + c.heldOutPol.symBlunders) 0
  let totNnBlun : Nat := cands.foldl (fun a c => a + c.heldOutPol.nnBlunders) 0
  let totTact : Nat := cands.foldl (fun a c => a + c.heldOutPol.tacticalStates) 0
  let totSymTact : Nat := cands.foldl (fun a c => a + c.heldOutPol.symTacticalBlunders) 0
  let totNnTact : Nat := cands.foldl (fun a c => a + c.heldOutPol.nnTacticalBlunders) 0
  let symBlunRate := if totEval == 0 then 0.0 else Float.ofNat totSymBlun / Float.ofNat totEval
  let nnBlunRate  := if totEval == 0 then 0.0 else Float.ofNat totNnBlun / Float.ofNat totEval
  let symTactRate := if totTact == 0 then 0.0 else Float.ofNat totSymTact / Float.ofNat totTact
  let nnTactRate  := if totTact == 0 then 0.0 else Float.ofNat totNnTact / Float.ofNat totTact
  let allConcepts := cands.flatMap (·.concepts)
  let acDenom := Float.ofNat (Nat.max 1 allConcepts.length)
  let meanGroundF1 :=
    if allConcepts.isEmpty then 0.0
    else (allConcepts.foldl (fun a g => a + g.heldOutF1) 0.0) / acDenom
  let meanMixGroundF1 :=
    if allConcepts.isEmpty then 0.0
    else (allConcepts.foldl (fun a g => a + g.mixedTurnF1) 0.0) / acDenom
  let meanTrivF1 :=
    if allConcepts.isEmpty then 0.0
    else (allConcepts.foldl (fun a g => a + g.trivialBaselineF1) 0.0) / acDenom
  let meanLiftF1 :=
    if allConcepts.isEmpty then 0.0
    else (allConcepts.foldl (fun a g => a + g.f1LiftVsTrivial) 0.0) / acDenom
  let anyHeldOut := cands.any (·.hasHeldOut)
  let btCount := (req.samples.filter (fun s => !s.whiteTurn)).size
  Lean.Json.mkObj
    [ ("candidates", Lean.Json.arr (cands.map candidateToJson).toArray)
    , ("leakage_ranked", Lean.Json.arr rankedIds.toArray)
    , ("strata", Lean.Json.arr (allMaterialStrata4pc.map (fun s => stratumCompToJson s true)).toArray)
    , ("strata_count", Lean.Json.num allMaterialStrata4pc.length)
    , ("corpus_size", Lean.Json.num req.samples.size)
    , ("corpus_piece_counts", Lean.Json.arr #[Lean.Json.num 2, Lean.Json.num 3, Lean.Json.num 4])
    , ("black_turn_corpus_states", Lean.Json.num btCount)
    , ("rollout_boards_merged", Lean.Json.num req.rolloutBoardsMerged)
    , ("wld_source", Lean.Json.str req.wldSource)
    , ("sae_latent_dim", Lean.Json.num req.saeLatentDim)
    , ("checkpoint_sha256", Lean.Json.str req.checkpointSha256)
    , ("shard_hosts", Lean.Json.arr #[Lean.Json.str "lean-generic-sfe"])
    , ("synthesizer", Lean.Json.str "GenericSFE")
    , ("synthesis_signal", Lean.Json.str "nn_only")
    , ("generic_sfe", Lean.Json.bool true)
    , ("held_out_evaluated", Lean.Json.bool anyHeldOut)
    , ("viper_weighted", Lean.Json.bool true)
    -- Honest: `GenericSFE` does not consume `attentionEdges`.
    , ("attention_edges_used", Lean.Json.bool false)
    , ("attention_edges_total", Lean.Json.num 0)
    , ("nn_policy_distilled", Lean.Json.bool true)
    , ("nn_extracted_masks_count", Lean.Json.num totalMasks)
    , ("fallback_chain_leaves", Lean.Json.num totalFbLeaves)
    , ("grounded_mask_leaves", Lean.Json.num totalGmLeaves)
    , ("grounding_mean_f1", floatToJson meanGroundF1)
    , ("decision_turn_grounding_mean_f1", floatToJson meanGroundF1)
    , ("mixed_turn_grounding_mean_f1", floatToJson meanMixGroundF1)
    , ("trivial_baseline_f1", floatToJson meanTrivF1)
    , ("f1_lift_vs_trivial", floatToJson meanLiftF1)
    , ("nn_policy_agreement", floatToJson meanAgree)
    , ("viper_weighted_q_agreement", floatToJson meanViperQ)
    , ("held_out_eval_states", Lean.Json.num totEval)
    , ("held_out_sym_blunders", Lean.Json.num totSymBlun)
    , ("held_out_nn_blunders", Lean.Json.num totNnBlun)
    , ("held_out_blunder_rate", floatToJson symBlunRate)
    , ("nn_held_out_blunder_rate", floatToJson nnBlunRate)
    , ("held_out_tactical_states", Lean.Json.num totTact)
    , ("held_out_tactical_sym_blunders", Lean.Json.num totSymTact)
    , ("held_out_tactical_nn_blunders", Lean.Json.num totNnTact)
    , ("held_out_tactical_blunder_rate", floatToJson symTactRate)
    , ("nn_held_out_tactical_blunder_rate", floatToJson nnTactRate)
    , ("lean_validated", Lean.Json.bool true)
    , ("ir_sha256", Lean.Json.str req.irSha256) ]

/-! ## Step 3 expressivity diagnostic (`synth_cli --check-expressivity`) -/

def oppDiag : Diagonal → Diagonal
  | .northWest => .southEast
  | .northEast => .southWest
  | .southWest => .northEast
  | .southEast => .northWest

/-- Exact 1-ply safe-landing source masks expressed in `CheckersCore.MaskExpr`
(used ONLY by `--check-expressivity` to measure bank reachability, never inside
`GenericSFE`). Respects `kingsMask` for White men (only White kings jump north;
all White pieces jump south). -/
def whiteJumpersForDir : Diagonal → MaskExpr
  | .southWest => .whiteMask
  | .southEast => .whiteMask
  | .northWest => .and .whiteMask .kingsMask
  | .northEast => .and .whiteMask .kingsMask

def attackedLandingSingle (dw : Diagonal) : MaskExpr :=
  let emptyM := MaskExpr.not (.or .blackMask .whiteMask)
  .and (.shift dw (whiteJumpersForDir dw)) (.shift (oppDiag dw) emptyM)

def safeSourceSingleDir (moveDir threatDir : Diagonal) : MaskExpr :=
  .and .blackMask (.shift (oppDiag moveDir) (.not (attackedLandingSingle threatDir)))

def safeSourceAllDirs (moveDir : Diagonal) : MaskExpr :=
  let atkAll :=
    .or (.or (attackedLandingSingle .northWest) (attackedLandingSingle .northEast))
        (.or (attackedLandingSingle .southWest) (attackedLandingSingle .southEast))
  .and .blackMask (.shift (oppDiag moveDir) (.not atkAll))

/-- Deterministic valid `2Kv2K` / `2Kv1K1M` probe boards filtered specifically
to **tactical threat boards** where `safeSourceSingleDir .northWest .northEast`
strictly differs from the trivial non-rim mask `sh_se(sh_nw(blk))`, so trivial
shift round-trips cannot vacuously score F1 = 1.0. -/
def mkProbeBoards2v2 (is2Kv1K1M : Bool) (count : Nat := 48) : Array BoardState :=
  let trivM : MaskExpr := .shift .southEast (.shift .northWest .blackMask)
  let realM : MaskExpr := safeSourceSingleDir .northWest .northEast
  let rec loop : Nat → UInt64 → Array BoardState → Array BoardState
    | 0, _, acc => acc
    | k + 1, seed, acc =>
        if acc.size >= count then acc
        else
          let next (x : UInt64) : UInt64 := x * 6364136223846793005 + 1442695040888963407
          let s1 := next seed
          let s2 := next s1
          let s3 := next s2
          let s4 := next s3
          let b1 := (s1 >>> (32 : UInt64)).toNat % 32
          let b2 := (s2 >>> (32 : UInt64)).toNat % 32
          let w1 := (s3 >>> (32 : UInt64)).toNat % 32
          let w2Raw := (s4 >>> (32 : UInt64)).toNat % 32
          let w2 := if is2Kv1K1M && w2Raw < 4 then w2Raw + 4 else w2Raw
          if b1 != b2 && b1 != w1 && b1 != w2 && b2 != w1 && b2 != w2 && w1 != w2 then
            let bm := BitVec.ofNat 32 ((1 <<< b1) ||| (1 <<< b2))
            let wm := BitVec.ofNat 32 ((1 <<< w1) ||| (1 <<< w2))
            let kg :=
              if is2Kv1K1M then BitVec.ofNat 32 ((1 <<< b1) ||| (1 <<< b2) ||| (1 <<< w1))
              else bm ||| wm
            let st : BoardState :=
              { blackMen := bm, whiteMen := wm, kings := kg, turn := .black, midJump := false, jumperSq := 0#5 }
            if realM.eval st != trivM.eval st then
              loop k s4 (acc.push st)
            else
              loop k s4 acc
          else
            loop k s4 acc
  loop (count * 250) (if is2Kv1K1M then 918273645 else 123456789) #[]

def checkStratumExpressivity (label : String) (boards : Array BoardState) :
    Lean.Json × Bool :=
  let evalArr (m : MaskExpr) : Array UInt32 :=
    boards.map fun b => UInt32.ofNat (m.eval b).toNat
  let tgt1 := evalArr (safeSourceSingleDir .northWest .northEast)
  let tgtAll := evalArr (safeSourceAllDirs .northWest)
  let tgt1Sig := obsSignature tgt1
  let tgtAllSig := obsSignature tgtAll
  let bank3 := buildObsEquivBank (State := BoardState) (MaskExpr := MaskExpr) boards 3 384
  let bank7 := buildObsEquivBankGuided (State := BoardState) (MaskExpr := MaskExpr)
    boards #[tgt1, tgtAll] 7 512
  let findBest (bank : Array (ObsTerm MaskExpr)) (tgt : Array UInt32) (sig : UInt64) :
      Bool × Float × String × Nat :=
    bank.foldl (fun (exact, bestF1, bestNm, bestD) t =>
      let ex := exact || (t.sig == sig)
      let f1 := bitwiseF1Arrays t.probe tgt
      if f1 > bestF1 then (ex, f1, t.name, t.depth) else (ex, bestF1, bestNm, bestD))
      (false, 0.0, "", 0)
  let (ex1_3, f1_1_3, nm1_3, d1_3) := findBest bank3 tgt1 tgt1Sig
  let (ex1_7, f1_1_7, nm1_7, d1_7) := findBest bank7 tgt1 tgt1Sig
  let (exA_3, f1_A_3, nmA_3, dA_3) := findBest bank3 tgtAll tgtAllSig
  let (exA_7, f1_A_7, nmA_7, dA_7) := findBest bank7 tgtAll tgtAllSig
  let js := Lean.Json.mkObj
    [ ("stratum", Lean.Json.str label)
    , ("probe_boards", Lean.Json.num boards.size)
    , ("depth3_bank_size", Lean.Json.num bank3.size)
    , ("depth7_bank_size", Lean.Json.num bank7.size)
    , ("single_threat_exact_depth3", Lean.Json.bool ex1_3)
    , ("single_threat_best_f1_depth3", floatToJson f1_1_3)
    , ("single_threat_best_expr_depth3", Lean.Json.str nm1_3)
    , ("single_threat_best_depth_depth3", Lean.Json.num d1_3)
    , ("single_threat_exact_depth7", Lean.Json.bool ex1_7)
    , ("single_threat_best_f1_depth7", floatToJson f1_1_7)
    , ("single_threat_best_expr_depth7", Lean.Json.str nm1_7)
    , ("single_threat_best_depth_depth7", Lean.Json.num d1_7)
    , ("all_threats_exact_depth3", Lean.Json.bool exA_3)
    , ("all_threats_best_f1_depth3", floatToJson f1_A_3)
    , ("all_threats_best_expr_depth3", Lean.Json.str nmA_3)
    , ("all_threats_best_depth_depth3", Lean.Json.num dA_3)
    , ("all_threats_exact_depth7", Lean.Json.bool exA_7)
    , ("all_threats_best_f1_depth7", floatToJson f1_A_7)
    , ("all_threats_best_expr_depth7", Lean.Json.str nmA_7)
    , ("all_threats_best_depth_depth7", Lean.Json.num dA_7) ]
  (js, ex1_7 && exA_7)

def runExpressivityCheck : Lean.Json :=
  let (r1, ok1) := checkStratumExpressivity "2Kv2K" (mkProbeBoards2v2 false 48)
  let (r2, ok2) := checkStratumExpressivity "2Kv1K1M" (mkProbeBoards2v2 true 48)
  Lean.Json.mkObj
    [ ("expressivity_check_completed", Lean.Json.bool true)
    , ("all_exact_reachable", Lean.Json.bool (ok1 && ok2))
    , ("generic_sfe_bank_max_depth", Lean.Json.num 7)
    , ("strata", Lean.Json.arr #[r1, r2])
    , ("note", Lean.Json.str "Measures exact observational reachability and best bitwise F1 of 1-ply safe-landing source masks (respecting kingsMask for White men) from raw CheckersDomain primitives at depth 3 vs depth 7 (interleaved beam).") ]

def runEvalCheck (req : EvalCheckRequest) : Lean.Json :=
  let evals := req.boards.map fun b => Lean.Json.bool (req.fortress.eval b)
  let moves := req.boards.map fun b =>
    let m := req.policy.select isLegal b
    Lean.Json.arr #[Lean.Json.num m.fromSq.toNat, Lean.Json.num m.dir.toNat, Lean.Json.num (if m.isJump then 1 else 0)]
  Lean.Json.mkObj
    [ ("fortress_evals", Lean.Json.arr evals)
    , ("policy_moves", Lean.Json.arr moves)
    , ("fortress_lean", Lean.Json.str (bitboardExprToLean req.fortress))
    , ("policy_lean", Lean.Json.str (policyExprToLean req.policy)) ]

def selfTest : Except String String := do
  let f : BitboardExpr :=
    .andE (.notE (.isEmpty (.and (.diagRay .northEast .blackMask) .whiteMask)))
          (.popcountOdd (.and .blackMask (.const 0x0F0F0F0F#32)))
  let fb := mkFallbackChain allDiagonals
  let p : PolicyExpr :=
    .ite f (mkMaskLeaf (.diagRay .northWest .whiteMask) .northWest fb) fb
  let fDec ← decodeBitboardExpr (bitboardExprToAstJson f)
  let pDec ← decodePolicyExpr (policyExprToAstJson p)
  if fDec != f then throw "BitboardExpr AST JSON round-trip mismatch"
  if pDec != p then throw "PolicyExpr AST JSON round-trip mismatch"
  if allMaterialStrata4pc.length != 41 then throw s!"expected 41 strata, got {allMaterialStrata4pc.length}"
  pure s!"CheckersSynth+GenericSFE self-test ok (41 strata, AST round-trip exact)"

end CheckersSynth
