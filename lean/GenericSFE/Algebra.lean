/-!
# `GenericSFE.Algebra`

Minimal, completely domain-agnostic typeclass interface for Symbolic Feature
and Policy Extraction (SFE). This module has ZERO imports of any game, board,
or ML framework — it sees only:

1. **Grey-box NN observations (`NnSample`):** sparse per-entity latent
   activations `z_k(e)`, NN value-head safety verdict `nnSafe`, and NN action
   value scores `Q(x, a)`. **By construction, `NnSample` carries ZERO ground-truth
   oracle/tablebase labels** — making oracle-supervised synthesis unrepresentable
   inside `GenericSFE`.
2. **Post-hoc evaluation truth (`EvalTruth`):** separate ground-truth record
   accepted ONLY by evaluation functions, never by grounding or synthesis.
3. **Target symbolic algebra (`SymbolicMaskDomain`, `SymbolicPredDomain`,
   `SymbolicPolicyDomain`):** opaque base terms, opaque unary/binary
   combinators, opaque predicate lifters, and opaque policy leaf constructors.
-/

namespace GenericSFE

/-- Float min/max helpers (pure, total). -/
def fmin (a b : Float) : Float := if a < b then a else b
def fmax (a b : Float) : Float := if a > b then a else b

/-- One active sparse latent on an entity index `entityIdx ∈ 0..31` (opaque
slot index; the SFE does not know what entities represent). -/
structure EntityLatent where
  entityIdx  : Nat
  latentIdx  : Nat
  activation : Float
deriving Repr, Inhabited

/-- One candidate action's NN value score `Q(x, a)` and policy probability.
Carries ONLY neural-network predictions (no oracle safety label). -/
structure ActionScore (Action : Type) where
  action     : Action
  qVal       : Float
  policyProb : Float
deriving Repr

/-- One grey-box NN observation on an abstract input `State`.
Carries ONLY neural-network signals (`nnSafe` from the NN value head,
`importanceWeight` from NN `Q`, `actions` from NN `Q`/policy, `entityLatents`
from the NN transcoder) — never ground-truth oracle labels. -/
structure NnSample (State Action : Type) where
  state            : State
  isDecisionState  : Bool
  nnSafe           : Bool
  importanceWeight : Float
  actions          : Array (ActionScore Action)
  topAction        : Option Action
  entityLatents    : Array EntityLatent
  isHeldOut        : Bool

/-- Separate post-hoc oracle ground truth used ONLY by evaluation routines
(`evaluateInvariantOnTruth`, `evaluatePolicyOnTruth`), never accepted by
grounding or synthesis. -/
structure EvalTruth (Action : Type) where
  oracleSafe       : Bool
  actionOracleSafe : Array (Action × Bool)

/-- Opaque named expression with structural AST cost. -/
structure NamedTerm (Expr : Type) where
  name : String
  expr : Expr
  cost : Nat
deriving Repr

/-- Opaque unary algebraic operator over `Expr`. -/
structure UnaryOp (Expr : Type) where
  name  : String
  apply : Expr → Expr
  cost  : Nat

/-- Opaque binary algebraic operator over `Expr`. -/
structure BinaryOp (Expr : Type) where
  name  : String
  apply : Expr → Expr → Expr
  cost  : Nat

/-- Domain-agnostic bitvector/entity-set algebra: the SFE composes `baseMasks`
through `unaryOps` and `binaryOps` and grounds sparse NN latents by bitwise
alignment on `evalMask` — without knowing what any bit or operator means. -/
class SymbolicMaskDomain (State MaskExpr : Type) where
  baseMasks     : List (NamedTerm MaskExpr)
  unaryOps      : List (UnaryOp MaskExpr)
  binaryOps     : List (BinaryOp MaskExpr)
  constMask?    : Option (UInt32 → MaskExpr)
  evalMask      : MaskExpr → State → UInt32
  beqMask       : MaskExpr → MaskExpr → Bool

/-- Domain-agnostic boolean predicate algebra lifted from grounded entity-set
expressions `MaskExpr`. -/
class SymbolicPredDomain (State MaskExpr PredExpr : Type) where
  liftMask      : List (String × (MaskExpr → PredExpr))
  combineAnd    : PredExpr → PredExpr → PredExpr
  negPred       : PredExpr → PredExpr
  defaultPred   : PredExpr
  evalPred      : PredExpr → State → Bool
  beqPred       : PredExpr → PredExpr → Bool

/-- Domain-agnostic policy algebra parameterized by grounded entity-set masks
`MaskExpr` and predicates `PredExpr`. -/
class SymbolicPolicyDomain (State Action MaskExpr PredExpr PolicyExpr : Type) where
  defaultPolicy : PolicyExpr
  baseLeaves    : List PolicyExpr
  maskLeaves    : MaskExpr → List PolicyExpr
  mkIte         : PredExpr → PolicyExpr → PolicyExpr → PolicyExpr
  evalPolicy    : PolicyExpr → State → Action
  isLegalAction : State → Action → Bool
  beqAction     : Action → Action → Bool
  beqPolicy     : PolicyExpr → PolicyExpr → Bool

end GenericSFE
