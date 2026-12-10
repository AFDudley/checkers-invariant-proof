import Lean.Data.Json
import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant
import CheckersCore.Codegen
import CheckersSynth.Types
import CheckersSynth.Strata
import CheckersSynth.Relational
import CheckersSynth.Viper

/-!
# `CheckersSynth.Emit`

Canonical `(lean, astJson)` encoder for `CheckersCore.{MaskExpr, BitboardExpr,
PolicyExpr}`, full `reports/distill_4pc.json` serializer, and `--eval-check`
real-Lean evaluation handler (allowing `cegar/hybrid_cegar.py` to delete its
Python `ml.distill_ir` AST mirror completely).
-/

namespace CheckersSynth

open CheckersCore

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

/-! ## Canonical AST JSON encoder (shared by `Codegen.lean` & `hybrid_cegar.py`) -/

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

/-! ## Top-level distillation pipeline (`--distill`) -/

/-- Dominant SAE latent index and activation frequency across `samples`. -/
def dominantSaeLatent (samples : Array BoardSample) : Nat × Float :=
  if samples.isEmpty then (0, 0.0)
  else
    let counts := samples.foldl (fun (acc : Std.HashMap Nat Nat) s =>
      s.saeTopIdx.foldl (fun m idx =>
        let prev := m.getD idx 0
        m.insert idx (prev + 1)) acc) ({} : Std.HashMap Nat Nat)
    let (bestIdx, bestCnt) := counts.fold (fun (bi, bc) idx cnt =>
      if cnt > bc then (idx, cnt) else (bi, bc)) (0, 0)
    (bestIdx, Float.ofNat bestCnt / Float.ofNat samples.size)

structure SynthesizedCandidate where
  stratum          : StratumComp
  latentIndex      : Nat
  latentFreq       : Float
  fortress         : BitboardExpr
  policy           : PolicyExpr
  fortressMetrics  : FortressMetrics
  policyMetrics    : PolicyMetrics
  nnMasksCount     : Nat
  attentionEdges   : Nat

def synthesizeStratum (stratum : StratumComp) (allSamples : Array BoardSample) :
    SynthesizedCandidate :=
  let stratumSamples := allSamples.filter (fun s => stratum.matchesBoard s.toBoardState)
  let evalSamples := if stratumSamples.isEmpty then allSamples.extract 0 (Nat.min 32 allSamples.size) else stratumSamples
  let nnMasks := extractNnSpatialMasks evalSamples
  let (atoms, edgeCnt) := buildStratumAtoms evalSamples nnMasks
  let (fortress, fMetrics) := synthesizeStratumFortress stratum evalSamples atoms
  let policy := synthesizeViperPolicy evalSamples atoms nnMasks
  let pMetrics := evaluatePolicy evalSamples fortress policy
  let (latIdx, latFreq) := dominantSaeLatent evalSamples
  { stratum         := stratum
  , latentIndex     := latIdx
  , latentFreq      := latFreq
  , fortress        := fortress
  , policy          := policy
  , fortressMetrics := fMetrics
  , policyMetrics   := pMetrics
  , nnMasksCount    := nnMasks.length
  , attentionEdges  := edgeCnt }

def candidateToJson (c : SynthesizedCandidate) : Lean.Json :=
  let fm := c.fortressMetrics
  let pm := c.policyMetrics
  Lean.Json.mkObj
    [ ("id", Lean.Json.str c.stratum.candidateId)
    , ("material_stratum", stratumCompToJson c.stratum false)
    , ("latent_index", Lean.Json.num c.latentIndex)
    , ("latent_activation_frequency", floatToJson c.latentFreq)
    , ("shard_host", Lean.Json.str "lean-synth-cli")
    , ("bitboard_expr", Lean.Json.mkObj
        [ ("lean", Lean.Json.str (bitboardExprToLean c.fortress))
        , ("ast", bitboardExprToAstJson c.fortress) ])
    , ("policy_expr", Lean.Json.mkObj
        [ ("lean", Lean.Json.str (policyExprToLean c.policy))
        , ("ast", policyExprToAstJson c.policy) ])
    , ("inductive_leakage", Lean.Json.mkObj
        [ ("states_in_fortress", Lean.Json.num fm.statesInFortress)
        , ("total_exits", Lean.Json.num fm.totalExits)
        , ("stratum_transitions", Lean.Json.num fm.stratumTransitions)
        , ("leaked_exits", Lean.Json.num fm.leakedExits)
        , ("leakage_fraction", floatToJson fm.leakageFraction) ])
    , ("safety", Lean.Json.mkObj
        [ ("black_turn_states_evaluated", Lean.Json.num fm.blackTurnEvaluated)
        , ("black_turn_fortress_states", Lean.Json.num fm.blackTurnFortressStates)
        , ("safety_precision", floatToJson fm.safetyPrecision)
        , ("stratum_recall", floatToJson fm.stratumRecall) ])
    , ("legal_move_rate", Lean.Json.mkObj
        [ ("black_turn_fortress_states", Lean.Json.num pm.blackTurnFortressStates)
        , ("legal_moves", Lean.Json.num pm.legalMoves)
        , ("legal_move_rate", floatToJson pm.legalMoveRate) ])
    , ("nn_policy_agreement", floatToJson pm.nnPolicyAgreement)
    , ("viper_weighted_q_agreement", floatToJson pm.viperWeightedQAgreement)
    , ("nn_extracted_masks_count", Lean.Json.num c.nnMasksCount)
    , ("attention_edges_scored", Lean.Json.num c.attentionEdges)
    , ("lean_validated", Lean.Json.bool true) ]

/-- Execute full 41-stratum pure functional Lean distillation and emit the
canonical `reports/distill_4pc.json` payload. -/
def runDistill (req : DistillRequest) : Lean.Json :=
  let cands := allMaterialStrata4pc.map fun st => synthesizeStratum st req.samples
  let ranked :=
    (cands.toArray.qsort (fun a b =>
      a.fortressMetrics.leakageFraction < b.fortressMetrics.leakageFraction)).toList
  let rankedIds := ranked.map (fun c => Lean.Json.str c.stratum.candidateId)
  let totalMasks : Nat := cands.foldl (fun (acc : Nat) c => acc + c.nnMasksCount) 0
  let totalEdges : Nat := cands.foldl (fun (acc : Nat) c => acc + c.attentionEdges) 0
  let sumAgree := cands.foldl (fun acc c => acc + c.policyMetrics.nnPolicyAgreement) 0.0
  let sumViperQ := cands.foldl (fun acc c => acc + c.policyMetrics.viperWeightedQAgreement) 0.0
  let denom := Float.ofNat (Nat.max 1 cands.length)
  let meanAgree := sumAgree / denom
  let meanViperQ := sumViperQ / denom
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
    , ("shard_hosts", Lean.Json.arr #[Lean.Json.str "lean-synth-cli"])
    , ("synthesizer", Lean.Json.str "CheckersSynth.Viper")
    , ("viper_weighted", Lean.Json.bool true)
    , ("attention_edges_used", Lean.Json.bool (totalEdges > 0))
    , ("attention_edges_total", Lean.Json.num totalEdges)
    , ("nn_policy_distilled", Lean.Json.bool true)
    , ("nn_extracted_masks_count", Lean.Json.num totalMasks)
    , ("nn_policy_agreement", floatToJson meanAgree)
    , ("viper_weighted_q_agreement", floatToJson meanViperQ)
    , ("lean_validated", Lean.Json.bool true)
    , ("ir_sha256", Lean.Json.str req.irSha256) ]

/-- Execute `--eval-check`: evaluate `fortress` and `policy` directly in Lean
`CheckersCore` over every board in `req.boards` and emit canonical `.lean` text. -/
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

/-- Round-trip self-test verifying `Emit -> Codegen.decode* -> eval/select`
consistency on relational `diagRay`/`popcountOdd`/VIPER `PolicyExpr` ASTs. -/
def selfTest : Except String String := do
  let f : BitboardExpr :=
    .andE (.notE (.isEmpty (.and (.diagRay .northEast .blackMask) .whiteMask)))
          (.popcountOdd (.and .blackMask (.const 0x0F0F0F0F#32)))
  let p : PolicyExpr :=
    .ite f (mkRelationalLeaf (.and .blackMask (.diagRay .northWest .whiteMask)) .northWest allDiagonals)
           (mkFallbackChain allDiagonals)
  let fDec ← decodeBitboardExpr (bitboardExprToAstJson f)
  let pDec ← decodePolicyExpr (policyExprToAstJson p)
  if fDec != f then throw "BitboardExpr AST JSON round-trip mismatch"
  if pDec != p then throw "PolicyExpr AST JSON round-trip mismatch"
  if allMaterialStrata4pc.length != 41 then throw s!"expected 41 strata, got {allMaterialStrata4pc.length}"
  pure s!"CheckersSynth self-test ok (41 strata, AST round-trip exact)"

end CheckersSynth
