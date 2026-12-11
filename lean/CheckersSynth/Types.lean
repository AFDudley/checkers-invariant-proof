import Lean.Data.Json
import CheckersCore.State
import CheckersCore.Invariant
import CheckersCore.Codegen
import GenericSFE.Algebra

/-!
# `CheckersSynth.Types`

Closed, typed interchange structures at the GPU-to-Lean boundary (`ml/train_az_sae.py`
exports pure numeric tensors; all symbolic AST construction, relational scoring,
VIPER policy synthesis, and DAgger rollouts execute directly on `CheckersCore`
types in Lean).
-/

namespace CheckersSynth

open CheckersCore

/-- Ground-truth WLD label for the side to move (`0 = draw`, `1 = win`, `2 = loss`). -/
inductive WldClass where
  | draw
  | win
  | loss
deriving DecidableEq, Repr, Inhabited

def WldClass.fromNat : Nat → Except String WldClass
  | 0 => pure .draw
  | 1 => pure .win
  | 2 => pure .loss
  | n => throw s!"invalid WldClass: {n}"

/-- Whether the position is safe (non-loss) for Black, assuming `wld` is from
side-to-move perspective (`whiteTurn = false` -> Black to move). -/
def WldClass.isSafeForBlack (whiteTurn : Bool) : WldClass → Bool
  | .draw => true
  | .win  => !whiteTurn
  | .loss => whiteTurn

/-- One piece slot in physical board coordinates (never 180°-rotated). -/
structure PieceSlot where
  physSq   : BitVec 5
  isBlack  : Bool
  isKing   : Bool
  nodeAttr : Float
deriving Repr, Inhabited

/-- Directed relational attention edge `srcSq -> dstSq` extracted from
`PieceHypergraphLayer`'s message-passing gates and message norms. -/
structure AttentionEdge where
  srcSq      : BitVec 5
  dstSq      : BitVec 5
  srcIsBlack : Bool
  dstIsBlack : Bool
  gateMean   : Float
  gateLast   : Float
  msgNorm    : Float
deriving Repr, Inhabited

/-- 1-ply value-head lookahead `Q(s, a) = -V(s')`, NN policy probability, and
optional exact oracle safety flag `isSafe` for one legal move `a`. -/
structure ActionQ where
  move       : AtomicMove
  qVal       : Float
  policyProb : Float
  isSafe     : Bool := true
deriving Repr

instance : Inhabited ActionQ := ⟨{ move := defaultMove, qVal := 0.0, policyProb := 0.0, isSafe := true }⟩

/-- One board sample exported from GPU inference on `PieceHypergraphAZ` + in-layer transcoder. -/
structure BoardSample where
  blackMen        : BitVec 32
  whiteMen        : BitVec 32
  kings           : BitVec 32
  whiteTurn       : Bool
  wld             : WldClass
  nnSafe          : Bool := true
  advantageWeight : Float
  actionsQ        : Array ActionQ
  nnTopLegalMove  : Option AtomicMove
  pieces          : Array PieceSlot
  attentionEdges  : Array AttentionEdge
  saeTopIdx       : Array Nat
  saeTopVal       : Array Float
  entityLatents   : Array GenericSFE.EntityLatent := #[]
  isHeldOut       : Bool := false
deriving Repr, Inhabited

def BoardSample.toBoardState (s : BoardSample) : BoardState :=
  { blackMen := s.blackMen
  , whiteMen := s.whiteMen
  , kings    := s.kings
  , turn     := if s.whiteTurn then .white else .black
  , midJump  := false
  , jumperSq := 0#5 }

def BoardSample.isSafeBlack (s : BoardSample) : Bool :=
  s.wld.isSafeForBlack s.whiteTurn

/-- Top-level request passed from the thin Python GPU driver to `synth_cli --distill`. -/
structure DistillRequest where
  checkpointSha256    : String
  irSha256            : String
  saeLatentDim        : Nat
  wldSource           : String
  rolloutBoardsMerged : Nat
  samples             : Array BoardSample
deriving Repr, Inhabited

/-- Request for `synth_cli --eval-check`: cross-check NumPy against real Lean
`CheckersCore` evaluation and render canonical `.lean` strings. -/
structure EvalCheckRequest where
  fortress : BitboardExpr
  policy   : PolicyExpr
  boards   : Array BoardState

/-- Request for `synth_cli --dagger-rollout`: roll out synthesized policies from
canonical root boards directly through `CheckersCore.Transition.apply`. -/
structure DaggerRolloutRequest where
  roots    : Array BoardState
  policies : Array (String × PolicyExpr)
  maxPlies : Nat

/-! ## Pure JSON decoders -/

def jsonToFloat? (j : Lean.Json) : Except String Float :=
  match j with
  | .num n => pure n.toFloat
  | _ => throw s!"expected JSON number, got {j.compress}"

def getOptNat (j : Lean.Json) (k : String) (default : Nat) : Except String Nat :=
  match j.getObjVal? k with
  | .ok v => v.getNat?
  | .error _ => pure default

def getOptFloat (j : Lean.Json) (k : String) (default : Float) : Except String Float :=
  match j.getObjVal? k with
  | .ok v => jsonToFloat? v
  | .error _ => pure default

def getOptStr (j : Lean.Json) (k : String) (default : String) : Except String String :=
  match j.getObjVal? k with
  | .ok v => v.getStr?
  | .error _ => pure default

def decodePieceSlot (j : Lean.Json) : Except String PieceSlot := do
  pure
    { physSq   := BitVec.ofNat 5 (← (← j.getObjVal? "physSq").getNat?)
    , isBlack  := (← (← j.getObjVal? "isBlack").getBool?)
    , isKing   := (← (← j.getObjVal? "isKing").getBool?)
    , nodeAttr := (← getOptFloat j "nodeAttr" 0.0) }

def decodeAttentionEdge (j : Lean.Json) : Except String AttentionEdge := do
  pure
    { srcSq      := BitVec.ofNat 5 (← (← j.getObjVal? "srcSq").getNat?)
    , dstSq      := BitVec.ofNat 5 (← (← j.getObjVal? "dstSq").getNat?)
    , srcIsBlack := (← (← j.getObjVal? "srcIsBlack").getBool?)
    , dstIsBlack := (← (← j.getObjVal? "dstIsBlack").getBool?)
    , gateMean   := (← getOptFloat j "gateMean" 0.0)
    , gateLast   := (← getOptFloat j "gateLast" 0.0)
    , msgNorm    := (← getOptFloat j "msgNorm" 0.0) }

def getOptBool (j : Lean.Json) (k : String) (default : Bool) : Except String Bool :=
  match j.getObjVal? k with
  | .ok v => v.getBool?
  | .error _ => pure default

def decodeEntityLatent (j : Lean.Json) : Except String GenericSFE.EntityLatent := do
  pure
    { entityIdx  := (← (← j.getObjVal? "entityIdx").getNat?)
    , latentIdx  := (← (← j.getObjVal? "latentIdx").getNat?)
    , activation := (← getOptFloat j "activation" 0.0) }

def decodeActionQ (j : Lean.Json) : Except String ActionQ := do
  let m ← decodeAtomicMove j
  let q ← getOptFloat j "q" 0.0
  -- Never silently substitute NN `q >= -0.2` as oracle ground truth.
  let safe ← getOptBool j "isSafe" false
  pure
    { move       := m
    , qVal       := q
    , policyProb := (← getOptFloat j "policyProb" 0.0)
    , isSafe     := safe }

def decodeOptMove (j : Lean.Json) (k : String) : Except String (Option AtomicMove) := do
  match j.getObjVal? k with
  | .error _ => pure none
  | .ok .null => pure none
  | .ok mv => pure (some (← decodeAtomicMove mv))

def decodeBoardSample (j : Lean.Json) : Except String BoardSample := do
  let actionsArr ←
    match j.getObjVal? "actionsQ" with
    | .ok a => (← a.getArr?).mapM decodeActionQ
    | .error _ => pure #[]
  let piecesArr ←
    match j.getObjVal? "pieces" with
    | .ok a => (← a.getArr?).mapM decodePieceSlot
    | .error _ => pure #[]
  let edgesArr ←
    match j.getObjVal? "attentionEdges" with
    | .ok a => (← a.getArr?).mapM decodeAttentionEdge
    | .error _ => pure #[]
  let saeIdxArr ←
    match j.getObjVal? "saeTopIdx" with
    | .ok a => (← a.getArr?).mapM (fun v => v.getNat?)
    | .error _ => pure #[]
  let saeValArr ←
    match j.getObjVal? "saeTopVal" with
    | .ok a => (← a.getArr?).mapM jsonToFloat?
    | .error _ => pure #[]
  let entLatArr ←
    match j.getObjVal? "entityLatents" with
    | .ok a => (← a.getArr?).mapM decodeEntityLatent
    | .error _ => pure #[]
  let heldOut ← getOptBool j "isHeldOut" false
  let wt ← (← j.getObjVal? "whiteTurn").getBool?
  -- On Black's turn with zero legal actions (stalemate), the state is a LOSS (`false`).
  let fallbackNnSafe :=
    if !wt && actionsArr.isEmpty then false
    else if actionsArr.isEmpty then true
    else (actionsArr.foldl (fun acc a => GenericSFE.fmax acc a.qVal) (-2.0)) >= -0.2
  let nnSafeVal ← getOptBool j "nnSafe" fallbackNnSafe
  pure
    { blackMen        := BitVec.ofNat 32 (← (← j.getObjVal? "blackMen").getNat?)
    , whiteMen        := BitVec.ofNat 32 (← (← j.getObjVal? "whiteMen").getNat?)
    , kings           := BitVec.ofNat 32 (← (← j.getObjVal? "kings").getNat?)
    , whiteTurn       := wt
    , wld             := (← WldClass.fromNat (← (← j.getObjVal? "wld").getNat?))
    , nnSafe          := nnSafeVal
    , advantageWeight := (← getOptFloat j "advantageWeight" 0.0)
    , actionsQ        := actionsArr
    , nnTopLegalMove  := (← decodeOptMove j "nnTopLegalMove")
    , pieces          := piecesArr
    , attentionEdges  := edgesArr
    , saeTopIdx       := saeIdxArr
    , saeTopVal       := saeValArr
    , entityLatents   := entLatArr
    , isHeldOut       := heldOut }

def decodeDistillRequest (j : Lean.Json) : Except String DistillRequest := do
  let samples ← (← (← j.getObjVal? "samples").getArr?).mapM decodeBoardSample
  pure
    { checkpointSha256    := (← getOptStr j "checkpoint_sha256" "")
    , irSha256            := (← getOptStr j "ir_sha256" "")
    , saeLatentDim        := (← getOptNat j "sae_latent_dim" 384)
    , wldSource           := (← getOptStr j "wld_source" "solve_tb_host_backend_dump")
    , rolloutBoardsMerged := (← getOptNat j "rollout_boards_merged" 0)
    , samples             := samples }

def decodeEvalCheckRequest (j : Lean.Json) : Except String EvalCheckRequest := do
  let f ← decodeBitboardExpr (← j.getObjVal? "fortress")
  let p ← decodePolicyExpr (← j.getObjVal? "policy")
  let boards ← (← (← j.getObjVal? "boards").getArr?).mapM decodeBoardState
  pure { fortress := f, policy := p, boards := boards }

def decodeDaggerRolloutRequest (j : Lean.Json) : Except String DaggerRolloutRequest := do
  let roots ← (← (← j.getObjVal? "roots").getArr?).mapM decodeBoardState
  let pols ← (← (← j.getObjVal? "policies").getArr?).mapM fun item => do
    let lbl ← (← item.getObjVal? "label").getStr?
    let p ← decodePolicyExpr (← item.getObjVal? "policy")
    pure (lbl, p)
  let maxPlies ← getOptNat j "maxPlies" 24
  pure { roots := roots, policies := pols, maxPlies := maxPlies }

end CheckersSynth
