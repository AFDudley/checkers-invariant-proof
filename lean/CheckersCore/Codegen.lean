import Lean.Data.Json
import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant

/-!
# `CheckersCore.Codegen`

Deterministic codegen (`docs/process.md` Stratum 3, `glossary.md`
`checkers-core`): a single Lean specification (`State.lean`, `Transition.lean`,
`Invariant.lean`) compiles three ways -- Lean evaluation, `QF_BV` SMT-LIB2
refutation queries, and a self-contained C++/CUDA header
(`cpp/generated/checkers_ir.cuh`) exporting both compiled `BitboardExpr`
predicates and the authoritative atomic transition kernel (`checkers_step_target`,
`checkers_jump_target`, `checkers_dirs_for`, `checkers_can_jump_from`,
`checkers_has_any_jump`, `checkers_is_legal`, `checkers_apply`), so zero
hand-maintained duplicate move generators exist anywhere outside
`cpp/generated/`.

Board geometry tables (`kCheckersStepTarget`, `kCheckersJumpMid`,
`kCheckersJumpLand`) are computed directly by evaluating `Transition.stepTarget`
and `Transition.jumpTarget` across all `4 × 32` `(dir, sq)` pairs at Lean
compile time, making geometric drift between Lean and C++/CUDA impossible by
construction.

This module is side-effect-free (no `#eval`): `lake build` only type-checks
it. The `codegen_cli` executable (`CodegenMain.lean`, `lean/lakefile.lean`)
is the only place that writes files:

* `lake exe codegen_cli --write` writes `cpp/generated/checkers_ir.cuh` and
  stamps `cpp/generated/checkers_ir.sha256`.
* `lake exe codegen_cli --check` re-derives both deterministically and exits
  non-zero on any drift from the committed files.
* `lake exe codegen_cli --emit-smt <witness.json> <out-dir>` decodes a
  serialized `HybridProof` + start state and emits real `unsat` `QF_BV`
  SMT-LIB2 queries for all four `alternating-closure` obligations
  (`initiation.smt2`, `safety.smt2`, `black_closure.smt2`,
  `white_closure.smt2`).
-/

namespace CheckersCore

/-! ## Shared hex/bitvector string rendering -/

/-- Render `n` as exactly `width` lowercase hex digits, zero-padded on the
left (`n` must fit in `width` hex digits; call sites pass a 32-bit mask with
`width := 8`). -/
def hexPad (n : Nat) (width : Nat) : String :=
  let s := String.ofList (Nat.toDigits 16 n)
  let pad := width - s.length
  String.ofList (List.replicate pad '0') ++ s

/-- Render a 32-bit mask as exactly 8 lowercase hex digits: the shared body
of both SMT-LIB2's `#x`-literal and C/CUDA's `0x`-literal, so the two
backends never independently re-render the same constant. -/
def bv32Hex (b : BitVec 32) : String := hexPad b.toNat 8

/-- An SMT-LIB2 indexed bitvector literal `(_ bv{n} {w})`, valid for any
width `w` without needing a hand-rendered binary/hex string. -/
def smtBv (n w : Nat) : String := s!"(_ bv{n} {w})"

/-- `Diagonal.shift` rendered as an exact row-parity edge-masked SMT-LIB2
`QF_BV` expression over `inner`, reading `maskA`/`shiftAmtA`/`maskB`/`shiftAmtB`
directly from `Invariant.lean`. -/
def Diagonal.toSmtShiftOf (d : Diagonal) (inner : String) : String :=
  let mA := s!"#x{bv32Hex d.maskA}"
  let mB := s!"#x{bv32Hex d.maskB}"
  let aA := s!"#x{bv32Hex (BitVec.ofNat 32 d.shiftAmtA)}"
  let aB := s!"#x{bv32Hex (BitVec.ofNat 32 d.shiftAmtB)}"
  let op := if d.shiftLeft then "bvshl" else "bvlshr"
  s!"(bvor ({op} (bvand {inner} {mA}) {aA}) ({op} (bvand {inner} {mB}) {aB}))"

/-- `Diagonal.shift` rendered as an exact row-parity edge-masked CUDA/C++
bitmask expression over `inner`, reading `maskA`/`shiftAmtA`/`maskB`/`shiftAmtB`
directly from `Invariant.lean`. -/
def Diagonal.toCudaShiftOf (d : Diagonal) (inner : String) : String :=
  let mA := s!"0x{bv32Hex d.maskA}u"
  let mB := s!"0x{bv32Hex d.maskB}u"
  let op := if d.shiftLeft then "<<" else ">>"
  s!"((({inner} & {mA}) {op} {d.shiftAmtA}u) | (({inner} & {mB}) {op} {d.shiftAmtB}u))"

/-- `(bvor e1 (bvor e2 (... en)))`, or `#x00000000` for the empty list --
`orAll`'s bitvector analogue, needed by `Diagonal.rayDefineFun` below. -/
def bvOrAll : List String → String
  | [] => "#x00000000"
  | [x] => x
  | x :: rest => s!"(bvor {x} {bvOrAll rest})"

/-- `d`'s 7-step `rayOr` sliding union (`Invariant.lean`'s `Diagonal.rayOr`)
rendered as a `define-fun` named `name` over a free `BitVec 32` parameter
`b`: a `let`-chain of 7 once-computed intermediate shifts, each referenced
by name both by the next step's shift and by the final `bvor` reduction,
so the term stays linear in the number of steps. Textually re-substituting
`b`'s own (already large) sub-expression at each of the 7 levels instead --
`d.toSmtShiftOf` embeds its `inner` argument twice -- would double the
term's size per step, `2^7` by the 7th. -/
def Diagonal.rayDefineFun (d : Diagonal) (name : String) : String :=
  let names := (List.range 7).map fun i => s!"s{i + 1}"
  let opens := (names.foldl (fun (acc : String × String) n =>
      (acc.1 ++ s!"(let (({n} {d.toSmtShiftOf acc.2})) ", n)) ("", "b")).1
  let body := bvOrAll names
  let closes := String.join (List.replicate names.length ")")
  s!"(define-fun {name} ((b (_ BitVec 32))) (_ BitVec 32) {opens}{body}{closes})\n"

/-- `d`'s `define-fun` name, as wired by `MaskExpr.toSmtB`'s `.diagRay`
case and emitted by `diagRayDefineFuns` into every `obligationPreamble`. -/
def Diagonal.raySmtFnName : Diagonal → String
  | .northWest => "diagRayNW"
  | .northEast => "diagRayNE"
  | .southWest => "diagRaySW"
  | .southEast => "diagRaySE"

/-- `d`'s single-step shift rendered as a `define-fun` (`shiftNW`/`shiftNE`/
`shiftSW`/`shiftSE`) so bit-parallel move-generation helpers call it by name
instead of duplicating the mask/shift expression. -/
def Diagonal.shiftSmtFnName : Diagonal → String
  | .northWest => "shiftNW"
  | .northEast => "shiftNE"
  | .southWest => "shiftSW"
  | .southEast => "shiftSE"

def Diagonal.shiftDefineFun (d : Diagonal) : String :=
  s!"(define-fun {d.shiftSmtFnName} ((b (_ BitVec 32))) (_ BitVec 32) {d.toSmtShiftOf "b"})\n"

/-- All four diagonals' single-step `shift*` and 7-step `diagRay*`
`define-fun`s, concatenated for `obligationPreamble`. -/
def diagRayDefineFuns : String :=
  String.join
    [ Diagonal.northWest.shiftDefineFun
    , Diagonal.northEast.shiftDefineFun
    , Diagonal.southWest.shiftDefineFun
    , Diagonal.southEast.shiftDefineFun
    , Diagonal.northWest.rayDefineFun Diagonal.northWest.raySmtFnName
    , Diagonal.northEast.rayDefineFun Diagonal.northEast.raySmtFnName
    , Diagonal.southWest.rayDefineFun Diagonal.southWest.raySmtFnName
    , Diagonal.southEast.rayDefineFun Diagonal.southEast.raySmtFnName
    ]

/-- `d`'s 7-step `rayOr` sliding union rendered as a C++/CUDA GNU
statement-expression loop (`({ ... })`) over `inner`: the loop re-derives
`d.shift` seven times at runtime rather than unrolling seven nested calls
textually. Never exercised by any committed `MaskExpr`/`BitboardExpr`
constant in `validStateObligation` or the compiled transition tables, so
adding this case changes nothing in the committed `checkers_ir.cuh` (zero
`ir_sha256` churn). -/
def Diagonal.toCudaRayOf (d : Diagonal) (inner : String) : String :=
  "({ uint32_t checkers_ray_cur = " ++ inner ++ "; uint32_t checkers_ray_acc = 0u; " ++
  "for (int checkers_ray_i = 0; checkers_ray_i < 7; ++checkers_ray_i) { " ++
  "checkers_ray_cur = " ++ d.toCudaShiftOf "checkers_ray_cur" ++ "; " ++
  "checkers_ray_acc |= checkers_ray_cur; } " ++
  "checkers_ray_acc; })"

/-- 32-bit popcount as a `define-fun` over a sum-of-extracted-bits network
(pure `QF_BV`). -/
def popcount32DefineFun : String :=
  let bits := (List.range 32).map fun i =>
    s!"((_ zero_extend 31) ((_ extract {i} {i}) b))"
  let rec fold : List String → String
    | [] => "#x00000000"
    | [x] => x
    | x :: rest => s!"(bvadd {x} {fold rest})"
  s!"(define-fun popcount32 ((b (_ BitVec 32))) (_ BitVec 32) {fold bits})"

/-- Parity of `popcount32 b` (`popcount32 b % 2 == 1`) as a `define-fun`
over `b` directly, via a 31-`bvxor`-gate fold of `b`'s 32 individual bits
(`(_ extract i i)`) rather than computing the full `popcount32`
sum-of-extracted-bits adder network and comparing its low bit -- both
compute the same parity, but the `bvxor` fold needs no carry/adder gates
at all. -/
def popcountOddDefineFun : String :=
  let bits := (List.range 32).map fun i =>
    s!"((_ extract {i} {i}) b)"
  let rec fold : List String → String
    | [] => "#b0"
    | [x] => x
    | x :: rest => s!"(bvxor {x} {fold rest})"
  s!"(define-fun popcountOdd ((b (_ BitVec 32))) Bool (= {fold bits} #b1))"

/-- Render an SMT-LIB2 `define-fun` from a parameter list, return type, and
body text. -/
def defineFun (name : String) (params : List (String × String)) (retType : String)
    (body : String) : String :=
  let paramsStr := String.intercalate " " (params.map fun (n, t) => s!"({n} {t})")
  s!"(define-fun {name} ({paramsStr}) {retType}\n  {body})\n"

/-- `(and e1 (and e2 (... en)))`, or `"true"` for the empty list. -/
def andAll : List String → String
  | [] => "true"
  | [x] => x
  | x :: rest => s!"(and {x} {andAll rest})"

/-- `(or e1 (or e2 (... en)))`, or `"false"` for the empty list. -/
def orAll : List String → String
  | [] => "false"
  | [x] => x
  | x :: rest => s!"(or {x} {orAll rest})"

/-- Zero-extend a `BitVec 5` SMT term to `BitVec 32` (the shift-amount width
every variable-amount `bvshl`/`bvlshr` below needs). -/
def zext27 (e : String) : String := s!"((_ zero_extend 27) {e})"

/-- `squareBit sq` compiled to an SMT-LIB2 `QF_BV` term: a variable-amount
left shift, valid (defined, never UB) in `QF_BV` even when `sq` would be
out of range for a fixed-width C shift. -/
def squareBitSmt (sqE : String) : String := s!"(bvshl #x00000001 {zext27 sqE})"

/-- `testSquare board sq` compiled to an SMT-LIB2 `QF_BV` term. -/
def testSquareSmt (boardE sqE : String) : String :=
  s!"(= (bvand (bvlshr {boardE} {zext27 sqE}) #x00000001) #x00000001)"

/-! ## `MaskExpr`/`BitboardExpr` compiled to SMT-LIB2 and CUDA/C++

Parameterized over a `BoardSmtTerms` record of SMT term strings for the six
`BoardState` fields, rather than hard-coded free-variable names, so the same
compiler emits a formula over the free top-level consts *or* over an
arbitrary derived expression (e.g. the post-move board `apply` produces)
without a second compiler. -/

/-- The six `BoardState` fields, each as an arbitrary SMT-LIB2 term string
(a bare free-variable name, or a derived expression of arbitrary shape). -/
structure BoardSmtTerms where
  blackMenE  : String
  whiteMenE  : String
  kingsE     : String
  whiteTurnE : String
  midJumpE   : String
  jumperSqE  : String

/-- Occupancy mask of every piece on the board, either side. -/
def BoardSmtTerms.occE (b : BoardSmtTerms) : String := s!"(bvor {b.blackMenE} {b.whiteMenE})"

/-- Occupancy mask of the side currently to move. -/
def BoardSmtTerms.sideE (b : BoardSmtTerms) : String :=
  s!"(ite {b.whiteTurnE} {b.whiteMenE} {b.blackMenE})"

/-- Occupancy mask of the side NOT to move. -/
def BoardSmtTerms.oppE (b : BoardSmtTerms) : String :=
  s!"(ite {b.whiteTurnE} {b.blackMenE} {b.whiteMenE})"

/-- `MaskExpr` compiled to an SMT-LIB2 `QF_BV` bitvector term over `b`'s
board terms. -/
partial def MaskExpr.toSmtB (b : BoardSmtTerms) : MaskExpr → String
  | .blackMask => b.blackMenE
  | .whiteMask => b.whiteMenE
  | .kingsMask => b.kingsE
  | .jumperMask => s!"(ite {b.midJumpE} {squareBitSmt b.jumperSqE} #x00000000)"
  | .const m => s!"#x{bv32Hex m}"
  | .and l r => s!"(bvand {l.toSmtB b} {r.toSmtB b})"
  | .or l r => s!"(bvor {l.toSmtB b} {r.toSmtB b})"
  | .not e => s!"(bvnot {e.toSmtB b})"
  | .shift d e => d.toSmtShiftOf (e.toSmtB b)
  | .diagRay d e => s!"({d.raySmtFnName} {e.toSmtB b})"

/-- `MaskExpr` compiled to a C++/CUDA `uint32_t`-valued expression over
`blackMen`/`whiteMen`/`kings`/`midJump`/`jumperSq`. -/
partial def MaskExpr.toCuda : MaskExpr → String
  | .blackMask => "blackMen"
  | .whiteMask => "whiteMen"
  | .kingsMask => "kings"
  | .jumperMask => "(midJump ? checkers_square_bit(static_cast<int>(jumperSq)) : 0u)"
  | .const m => s!"0x{bv32Hex m}u"
  | .and l r => s!"({l.toCuda} & {r.toCuda})"
  | .or l r => s!"({l.toCuda} | {r.toCuda})"
  | .not e => s!"(~{e.toCuda})"
  | .shift d e => d.toCudaShiftOf e.toCuda
  | .diagRay d e => d.toCudaRayOf e.toCuda

/-- `BitboardExpr` compiled to an SMT-LIB2 `QF_BV` Boolean term over `b`'s
board terms. -/
partial def BitboardExpr.toSmtB (b : BoardSmtTerms) : BitboardExpr → String
  | .isEmpty e => s!"(= {e.toSmtB b} #x00000000)"
  | .isSubset l r => s!"(= (bvand {l.toSmtB b} (bvnot {r.toSmtB b})) #x00000000)"
  | .popcountAtMost bound e => s!"(bvule (popcount32 {e.toSmtB b}) {smtBv bound.toNat 32})"
  | .adjacent d from_ to =>
      s!"(not (= (bvand {d.toSmtShiftOf (from_.toSmtB b)} {to.toSmtB b}) #x00000000))"
  | .isMidJump => b.midJumpE
  | .isBlackTurn => s!"(not {b.whiteTurnE})"
  | .andE l r => s!"(and {l.toSmtB b} {r.toSmtB b})"
  | .orE l r => s!"(or {l.toSmtB b} {r.toSmtB b})"
  | .notE e => s!"(not {e.toSmtB b})"
  | .popcountOdd e => s!"(popcountOdd {e.toSmtB b})"

/-- `BitboardExpr` compiled to a C++/CUDA `bool`-valued expression. -/
partial def BitboardExpr.toCuda : BitboardExpr → String
  | .isEmpty e => s!"({e.toCuda} == 0u)"
  | .isSubset l r => s!"(({l.toCuda} & ~{r.toCuda}) == 0u)"
  | .popcountAtMost bound e => s!"(checkers_popcount32({e.toCuda}) <= {bound.toNat}u)"
  | .adjacent d from_ to => s!"(({d.toCudaShiftOf from_.toCuda} & {to.toCuda}) != 0u)"
  | .isMidJump => "midJump"
  | .isBlackTurn => "(!whiteTurn)"
  | .andE l r => s!"({l.toCuda} && {r.toCuda})"
  | .orE l r => s!"({l.toCuda} || {r.toCuda})"
  | .notE e => s!"(!{e.toCuda})"
  | .popcountOdd e => s!"((checkers_popcount32({e.toCuda}) & 1u) == 1u)"

/-- `BitboardExpr` compiled to a standalone C++/CUDA host+device boolean
function. Signature uses `whiteTurn` (matching `CheckersBoardState`), never
a separately-flipped `isBlackTurn` flag. -/
def BitboardExpr.toCudaDeviceFn (name : String) (e : BitboardExpr) : String :=
  s!"CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool {name}(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, bool whiteTurn = false, bool midJump = false, uint8_t jumperSq = 0u) \{\n" ++
  "  (void)whiteTurn;\n" ++
  "  (void)midJump;\n" ++
  "  (void)jumperSq;\n" ++
  s!"  return {e.toCuda};\n" ++
  "}\n"

/-!
## Concrete compiled obligation + transition tables

`validStateObligation` restates `ValidState`'s disjoint-occupancy and
promotion-rank clauses (`State.lean`) as a `BitboardExpr`.

The 4×32 step and jump tables below are evaluated directly from
`CheckersCore.Transition.stepTarget` and `CheckersCore.Transition.jumpTarget`
at Lean compile time, eliminating any second hand-written geometry table.
-/

def validStateObligation : BitboardExpr :=
  .andE
    (.isEmpty (.and .blackMask .whiteMask))
    (.andE
      (.isEmpty (.and (.and .blackMask (.not .kingsMask)) (.const blackPromotionRank)))
      (.isEmpty (.and (.and .whiteMask (.not .kingsMask)) (.const whitePromotionRank))))

def codegenValidTestBoard : BoardState :=
  { blackMen := squareBit 9, whiteMen := squareBit 14, kings := 0#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

example : validStateObligation.eval codegenValidTestBoard = true := by decide

def codegenOverlapTestBoard : BoardState :=
  { blackMen := squareBit 9, whiteMen := squareBit 9, kings := 0#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

example : validStateObligation.eval codegenOverlapTestBoard = false := by decide

def codegenPromotionRankTestBoard : BoardState :=
  { blackMen := squareBit 28, whiteMen := 0#32, kings := 0#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

example : validStateObligation.eval codegenPromotionRankTestBoard = false := by decide

/-- Render a 4×32 table of `Int` entries evaluated directly from Lean. -/
def renderTable4x32 (name : String) (cell : BitVec 2 → BitVec 5 → Int) : String :=
  let rows := (List.range 4).map fun d =>
    let entries := (List.range 32).map fun sq =>
      toString (cell (BitVec.ofNat 2 d) (BitVec.ofNat 5 sq))
    "  {" ++ String.intercalate ", " entries ++ "}"
  s!"static constexpr int8_t {name}[4][32] = \{\n" ++
  String.intercalate ",\n" rows ++ "\n};\n"

/-- Exact `stepTarget` table evaluated directly from `Transition.stepTarget`. -/
def generatedStepTable : String :=
  renderTable4x32 "kCheckersStepTarget" fun d sq =>
    match stepTarget d sq with
    | none => -1
    | some t => Int.ofNat t.toNat

/-- Exact `jumpTarget` mid-square table evaluated directly from `Transition.jumpTarget`. -/
def generatedJumpMidTable : String :=
  renderTable4x32 "kCheckersJumpMid" fun d sq =>
    match jumpTarget d sq with
    | none => -1
    | some (m, _) => Int.ofNat m.toNat

/-- Exact `jumpTarget` landing-square table evaluated directly from `Transition.jumpTarget`. -/
def generatedJumpLandTable : String :=
  renderTable4x32 "kCheckersJumpLand" fun d sq =>
    match jumpTarget d sq with
    | none => -1
    | some (_, l) => Int.ofNat l.toNat

/-- Authoritative C++/CUDA atomic transition kernel emitted directly from
`CheckersCore.State` and `CheckersCore.Transition`. Every function that
takes a raw `sq`/`dir` index guards it explicitly (`>= 32u`/`>= 4u`) rather
than silently wrapping with `& 31`/`& 3`, so an out-of-range caller is
refused instead of masked. -/
def generatedTransitionKernel : String :=
  s!"#define CHECKERS_DIR_UP_LEFT {dirUpLeft.toNat}\n" ++
  s!"#define CHECKERS_DIR_UP_RIGHT {dirUpRight.toNat}\n" ++
  s!"#define CHECKERS_DIR_DOWN_LEFT {dirDownLeft.toNat}\n" ++
  s!"#define CHECKERS_DIR_DOWN_RIGHT {dirDownRight.toNat}\n" ++
  "\n" ++
  generatedStepTable ++
  "\n" ++
  generatedJumpMidTable ++
  "\n" ++
  generatedJumpLandTable ++
  "\n" ++
  "struct CheckersBoardState {\n" ++
  "  uint32_t blackMen;\n" ++
  "  uint32_t whiteMen;\n" ++
  "  uint32_t kings;\n" ++
  "  bool whiteTurn;\n" ++
  "  bool midJump;\n" ++
  "  uint8_t jumperSq;\n" ++
  "};\n\n" ++
  "struct CheckersAtomicMove {\n" ++
  "  uint8_t fromSq;\n" ++
  "  uint8_t dir;\n" ++
  "  bool isJump;\n" ++
  "};\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE uint32_t checkers_popcount32(uint32_t x) {\n" ++
  "#ifdef __CUDA_ARCH__\n" ++
  "  return static_cast<uint32_t>(__popc(x));\n" ++
  "#else\n" ++
  "  return static_cast<uint32_t>(__builtin_popcount(x));\n" ++
  "#endif\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_test_square(uint32_t board, int sq) {\n" ++
  "  if (static_cast<uint32_t>(sq) >= 32u) return false;\n" ++
  "  return ((board >> sq) & 1u) == 1u;\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE uint32_t checkers_square_bit(int sq) {\n" ++
  "  if (static_cast<uint32_t>(sq) >= 32u) return 0u;\n" ++
  "  return 1u << sq;\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE int checkers_step_target(int dir, int sq) {\n" ++
  "  if (static_cast<uint32_t>(dir) >= 4u || static_cast<uint32_t>(sq) >= 32u) return -1;\n" ++
  "  return static_cast<int>(kCheckersStepTarget[dir][sq]);\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_jump_target(int dir, int sq, int &mid, int &land) {\n" ++
  "  if (static_cast<uint32_t>(dir) >= 4u || static_cast<uint32_t>(sq) >= 32u) return false;\n" ++
  "  int m = static_cast<int>(kCheckersJumpMid[dir][sq]);\n" ++
  "  if (m < 0) return false;\n" ++
  "  mid = m;\n" ++
  "  land = static_cast<int>(kCheckersJumpLand[dir][sq]);\n" ++
  "  return true;\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE int checkers_dirs_for(bool whiteTurn, bool isKing, int *out) {\n" ++
  "  if (isKing) {\n" ++
  "    out[0] = CHECKERS_DIR_UP_LEFT;\n" ++
  "    out[1] = CHECKERS_DIR_UP_RIGHT;\n" ++
  "    out[2] = CHECKERS_DIR_DOWN_LEFT;\n" ++
  "    out[3] = CHECKERS_DIR_DOWN_RIGHT;\n" ++
  "    return 4;\n" ++
  "  }\n" ++
  "  if (!whiteTurn) {\n" ++
  "    out[0] = CHECKERS_DIR_UP_LEFT;\n" ++
  "    out[1] = CHECKERS_DIR_UP_RIGHT;\n" ++
  "    return 2;\n" ++
  "  }\n" ++
  "  out[0] = CHECKERS_DIR_DOWN_LEFT;\n" ++
  "  out[1] = CHECKERS_DIR_DOWN_RIGHT;\n" ++
  "  return 2;\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_dir_allowed(bool whiteTurn, bool isKing, int dir) {\n" ++
  "  if (static_cast<uint32_t>(dir) >= 4u) return false;\n" ++
  "  if (isKing) return true;\n" ++
  "  if (!whiteTurn) return (dir == CHECKERS_DIR_UP_LEFT || dir == CHECKERS_DIR_UP_RIGHT);\n" ++
  "  return (dir == CHECKERS_DIR_DOWN_LEFT || dir == CHECKERS_DIR_DOWN_RIGHT);\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_can_jump_from(\n" ++
  "    uint32_t blackMen, uint32_t whiteMen, uint32_t kings, bool whiteTurn, int sq) {\n" ++
  "  uint32_t occ = blackMen | whiteMen;\n" ++
  "  uint32_t opp = whiteTurn ? blackMen : whiteMen;\n" ++
  "  int dirs[4];\n" ++
  "  int nd = checkers_dirs_for(whiteTurn, checkers_test_square(kings, sq), dirs);\n" ++
  "  for (int i = 0; i < nd; ++i) {\n" ++
  "    int mid = -1, land = -1;\n" ++
  "    if (checkers_jump_target(dirs[i], sq, mid, land) &&\n" ++
  "        checkers_test_square(opp, mid) &&\n" ++
  "        !checkers_test_square(occ, land)) {\n" ++
  "      return true;\n" ++
  "    }\n" ++
  "  }\n" ++
  "  return false;\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_has_any_jump_full(\n" ++
  "    uint32_t blackMen, uint32_t whiteMen, uint32_t kings, bool whiteTurn) {\n" ++
  "  uint32_t side = whiteTurn ? whiteMen : blackMen;\n" ++
  "  for (int sq = 0; sq < 32; ++sq) {\n" ++
  "    if (checkers_test_square(side, sq) &&\n" ++
  "        checkers_can_jump_from(blackMen, whiteMen, kings, whiteTurn, sq)) {\n" ++
  "      return true;\n" ++
  "    }\n" ++
  "  }\n" ++
  "  return false;\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_has_any_jump(const CheckersBoardState &s) {\n" ++
  "  if (s.midJump) {\n" ++
  "    return checkers_can_jump_from(s.blackMen, s.whiteMen, s.kings, s.whiteTurn, static_cast<int>(s.jumperSq));\n" ++
  "  }\n" ++
  "  return checkers_has_any_jump_full(s.blackMen, s.whiteMen, s.kings, s.whiteTurn);\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_valid_state(const CheckersBoardState &s) {\n" ++
  "  uint32_t occ = s.blackMen | s.whiteMen;\n" ++
  "  uint32_t side = s.whiteTurn ? s.whiteMen : s.blackMen;\n" ++
  "  return ((s.blackMen & s.whiteMen) == 0u) &&\n" ++
  "         (checkers_popcount32(s.blackMen) <= 12u) &&\n" ++
  "         (checkers_popcount32(s.whiteMen) <= 12u) &&\n" ++
  "         ((s.kings & ~occ) == 0u) &&\n" ++
  "         (((s.blackMen & ~s.kings) & CHECKERS_BLACK_PROMOTION_RANK) == 0u) &&\n" ++
  "         (((s.whiteMen & ~s.kings) & CHECKERS_WHITE_PROMOTION_RANK) == 0u) &&\n" ++
  "         (!s.midJump || checkers_test_square(side, static_cast<int>(s.jumperSq))) &&\n" ++
  "         (s.midJump || s.jumperSq == 0u);\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_is_legal(\n" ++
  "    const CheckersBoardState &s, const CheckersAtomicMove &m) {\n" ++
  "  if (static_cast<uint32_t>(m.fromSq) >= 32u || static_cast<uint32_t>(m.dir) >= 4u) return false;\n" ++
  "  uint32_t side = s.whiteTurn ? s.whiteMen : s.blackMen;\n" ++
  "  uint32_t opp = s.whiteTurn ? s.blackMen : s.whiteMen;\n" ++
  "  uint32_t occ = s.blackMen | s.whiteMen;\n" ++
  "  int fromSq = static_cast<int>(m.fromSq);\n" ++
  "  int dir = static_cast<int>(m.dir);\n" ++
  "  if (!checkers_test_square(side, fromSq)) return false;\n" ++
  "  if (s.midJump) {\n" ++
  "    if (m.fromSq != s.jumperSq || !m.isJump) return false;\n" ++
  "  } else {\n" ++
  "    if (checkers_has_any_jump(s) && !m.isJump) return false;\n" ++
  "  }\n" ++
  "  if (!checkers_dir_allowed(s.whiteTurn, checkers_test_square(s.kings, fromSq), dir)) return false;\n" ++
  "  if (m.isJump) {\n" ++
  "    int mid = -1, land = -1;\n" ++
  "    if (!checkers_jump_target(dir, fromSq, mid, land)) return false;\n" ++
  "    return checkers_test_square(opp, mid) && !checkers_test_square(occ, land);\n" ++
  "  } else {\n" ++
  "    int land = checkers_step_target(dir, fromSq);\n" ++
  "    if (land < 0) return false;\n" ++
  "    return !checkers_test_square(occ, land);\n" ++
  "  }\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE CheckersBoardState checkers_apply(\n" ++
  "    const CheckersBoardState &s, const CheckersAtomicMove &m) {\n" ++
  "  if (static_cast<uint32_t>(m.fromSq) >= 32u || static_cast<uint32_t>(m.dir) >= 4u) return s;\n" ++
  "  int fromSq = static_cast<int>(m.fromSq);\n" ++
  "  int dir = static_cast<int>(m.dir);\n" ++
  "  bool wasKing = checkers_test_square(s.kings, fromSq);\n" ++
  "  if (m.isJump) {\n" ++
  "    int mid = -1, land = -1;\n" ++
  "    if (!checkers_jump_target(dir, fromSq, mid, land)) return s;\n" ++
  "    bool promotes = s.whiteTurn\n" ++
  "        ? checkers_test_square(CHECKERS_WHITE_PROMOTION_RANK, land)\n" ++
  "        : checkers_test_square(CHECKERS_BLACK_PROMOTION_RANK, land);\n" ++
  "    uint32_t bm = s.blackMen, wm = s.whiteMen;\n" ++
  "    if (!s.whiteTurn) {\n" ++
  "      bm = (s.blackMen & ~checkers_square_bit(fromSq)) | checkers_square_bit(land);\n" ++
  "      wm = s.whiteMen & ~checkers_square_bit(mid);\n" ++
  "    } else {\n" ++
  "      wm = (s.whiteMen & ~checkers_square_bit(fromSq)) | checkers_square_bit(land);\n" ++
  "      bm = s.blackMen & ~checkers_square_bit(mid);\n" ++
  "    }\n" ++
  "    uint32_t kgCleared = (s.kings & ~checkers_square_bit(fromSq)) & ~checkers_square_bit(mid);\n" ++
  "    uint32_t kg = (wasKing || promotes) ? (kgCleared | checkers_square_bit(land)) : kgCleared;\n" ++
  "    bool justPromoted = promotes && !wasKing;\n" ++
  "    if (!justPromoted && checkers_can_jump_from(bm, wm, kg, s.whiteTurn, land)) {\n" ++
  "      return {bm, wm, kg, s.whiteTurn, true, static_cast<uint8_t>(land)};\n" ++
  "    }\n" ++
  "    return {bm, wm, kg, !s.whiteTurn, false, 0u};\n" ++
  "  } else {\n" ++
  "    int land = checkers_step_target(dir, fromSq);\n" ++
  "    if (land < 0) return s;\n" ++
  "    bool promotes = s.whiteTurn\n" ++
  "        ? checkers_test_square(CHECKERS_WHITE_PROMOTION_RANK, land)\n" ++
  "        : checkers_test_square(CHECKERS_BLACK_PROMOTION_RANK, land);\n" ++
  "    uint32_t bm = s.blackMen, wm = s.whiteMen;\n" ++
  "    if (!s.whiteTurn) {\n" ++
  "      bm = (s.blackMen & ~checkers_square_bit(fromSq)) | checkers_square_bit(land);\n" ++
  "    } else {\n" ++
  "      wm = (s.whiteMen & ~checkers_square_bit(fromSq)) | checkers_square_bit(land);\n" ++
  "    }\n" ++
  "    uint32_t kgCleared = s.kings & ~checkers_square_bit(fromSq);\n" ++
  "    uint32_t kg = (wasKing || promotes) ? (kgCleared | checkers_square_bit(land)) : kgCleared;\n" ++
  "    return {bm, wm, kg, !s.whiteTurn, false, 0u};\n" ++
  "  }\n" ++
  "}\n"

/-- The deterministic `cpp/generated/checkers_ir.cuh` text: board masks,
authoritative C++/CUDA atomic transition kernel generated from
`CheckersCore.Transition`, and compiled `validStateObligation`. -/
def generatedHeader : String :=
  "// GENERATED FILE -- do not hand-edit.\n" ++
  "// Produced deterministically by `lake exe codegen_cli --write`\n" ++
  "// (`lean/CheckersCore/Codegen.lean`) from `CheckersCore.State`/\n" ++
  "// `Transition`/`Invariant`.\n" ++
  "// `scripts/gate.sh`'s `ir_hash_lock` check pins the committed SHA-256\n" ++
  "// (`checkers_ir.sha256`) against this exact byte sequence.\n" ++
  "#pragma once\n" ++
  "#include <cstdint>\n" ++
  "\n" ++
  "#ifdef __CUDACC__\n" ++
  "#define CHECKERS_HOST_DEVICE __host__ __device__\n" ++
  "#define CHECKERS_FORCEINLINE __forceinline__\n" ++
  "#else\n" ++
  "#define CHECKERS_HOST_DEVICE\n" ++
  "#define CHECKERS_FORCEINLINE inline\n" ++
  "#endif\n" ++
  "\n" ++
  s!"#define CHECKERS_BLACK_PROMOTION_RANK 0x{bv32Hex blackPromotionRank}u\n" ++
  s!"#define CHECKERS_WHITE_PROMOTION_RANK 0x{bv32Hex whitePromotionRank}u\n" ++
  s!"#define CHECKERS_EVEN_ROW_MASK 0x{bv32Hex evenRowMask}u\n" ++
  s!"#define CHECKERS_ODD_ROW_MASK 0x{bv32Hex oddRowMask}u\n" ++
  s!"#define CHECKERS_COL0_MASK 0x{bv32Hex col0Mask}u\n" ++
  s!"#define CHECKERS_COL3_MASK 0x{bv32Hex col3Mask}u\n" ++
  "\n" ++
  generatedTransitionKernel ++
  "\n" ++
  BitboardExpr.toCudaDeviceFn "checkers_valid_state_obligation" validStateObligation

def cuhPath : System.FilePath := "../cpp/generated/checkers_ir.cuh"
def shaPath : System.FilePath := "../cpp/generated/checkers_ir.sha256"

/-!
## `PolicyExpr` compiled to a symbolic SMT-LIB2 move

Unlike `MaskExpr`/`BitboardExpr` (pure functions of the board), `PolicyExpr`
needs a legality predicate to evaluate `firstLegalJump`/`firstLegalMoveFrom`/
`orElse` — supplied here as `isLegalPred : MoveSmtTerms → String`, built by
every real call site from `isLegalAt` (below). -/

/-- The three `AtomicMove` fields, each as an SMT-LIB2 term string. -/
structure MoveSmtTerms where
  fromSqE : String
  dirE    : String
  isJumpE : String
deriving Inhabited

/-- `defaultMove` compiled to SMT terms. -/
def defaultMoveSmt : MoveSmtTerms :=
  { fromSqE := smtBv 0 5, dirE := smtBv 0 2, isJumpE := "false" }

/-- A concrete `AtomicMove` compiled to SMT terms. -/
def literalMoveSmt (m : AtomicMove) : MoveSmtTerms :=
  { fromSqE := smtBv m.fromSq.toNat 5
  , dirE := smtBv m.dir.toNat 2
  , isJumpE := if m.isJump then "true" else "false" }

/-- Field-wise `ite`-merge of two `MoveSmtTerms` under a shared condition. -/
def MoveSmtTerms.iteMerge (cond : String) (thenM elseM : MoveSmtTerms) : MoveSmtTerms :=
  { fromSqE := s!"(ite {cond} {thenM.fromSqE} {elseM.fromSqE})"
  , dirE := s!"(ite {cond} {thenM.dirE} {elseM.dirE})"
  , isJumpE := s!"(ite {cond} {thenM.isJumpE} {elseM.isJumpE})" }

def bv8T : String := "(_ BitVec 8)"

/-- Pack `(fromSq : 5 bits, dir : 2 bits, isJump : 1 bit)` into a single
8-bit SMT-LIB2 bitvector literal: `(fromSq << 3) | (dir << 1) | isJump`. -/
def packMoveNat (fromSq dir : Nat) (isJump : Bool) : Nat :=
  (fromSq * 8) + (dir * 2) + (if isJump then 1 else 0)

def packedMoveLit (fromSq dir : Nat) (isJump : Bool) : String :=
  smtBv (packMoveNat fromSq dir isJump) 8

def defaultPackedMoveSmt : String := packedMoveLit 0 0 false

def literalPackedMoveSmt (m : AtomicMove) : String :=
  packedMoveLit m.fromSq.toNat m.dir.toNat m.isJump

/-- `PolicyExpr.select`, compiled to a compact packed `(_ BitVec 8)` SMT term
over `bArgs` (`bm`, `wm`, `kg`, `wt`, `mj`, `js`). Each `.orElse` binds its
primary move once via `let` and `.firstLegalJump` calls the shared
`firstLegalJumpPackedAt` `define-fun`, avoiding exponential term duplication
on deeply nested policy trees. -/
partial def PolicyExpr.toSmtPackedMove (b : BoardSmtTerms) : PolicyExpr → String
  | .choose m => literalPackedMoveSmt m
  | .ite cond t e =>
      s!"(ite {cond.toSmtB b} {t.toSmtPackedMove b} {e.toSmtPackedMove b})"
  | .firstLegalJump =>
      s!"(firstLegalJumpPackedAt {b.blackMenE} {b.whiteMenE} {b.kingsE} {b.whiteTurnE} {b.midJumpE} {b.jumperSqE})"
  | .firstLegalMoveFrom fromMask dir isJump =>
      let dBits := dir.toDir
      let isJumpStr := if isJump then "true" else "false"
      let body := allSquares.foldr (fun sq acc =>
        let sqLit := smtBv sq.toNat 5
        let legalE := s!"(isLegalAt {b.blackMenE} {b.whiteMenE} {b.kingsE} {b.whiteTurnE} {b.midJumpE} {b.jumperSqE} {sqLit} {smtBv dBits.toNat 2} {isJumpStr})"
        let cond := s!"(and {testSquareSmt "fm" sqLit} {legalE})"
        s!"(ite {cond} {packedMoveLit sq.toNat dBits.toNat isJump} {acc})")
        defaultPackedMoveSmt
      s!"(let ((fm {fromMask.toSmtB b})) {body})"
  | .orElse primary fallback =>
      let pE := primary.toSmtPackedMove b
      let fE := fallback.toSmtPackedMove b
      s!"(let ((p {pE})) (ite (isLegalPackedAt {b.blackMenE} {b.whiteMenE} {b.kingsE} {b.whiteTurnE} {b.midJumpE} {b.jumperSqE} p) p {fE}))"

/-- `PolicyExpr.select`, compiled to a symbolic `MoveSmtTerms` against board
`b`, given a legality predicate `isLegalPred` over candidate `MoveSmtTerms`.
Retained for backwards compatibility with any direct callers; `blackClosureSmt`
uses `policyMoveAt` (`PolicyExpr.toSmtPackedMove`). -/
partial def PolicyExpr.toSmtMove (isLegalPred : MoveSmtTerms → String) (b : BoardSmtTerms) :
    PolicyExpr → MoveSmtTerms
  | .choose m => literalMoveSmt m
  | .ite cond t e =>
      MoveSmtTerms.iteMerge (cond.toSmtB b) (t.toSmtMove isLegalPred b) (e.toSmtMove isLegalPred b)
  | .firstLegalJump =>
      let candidates := allSquares.flatMap fun sq => allDirBits.map fun d => (sq, d)
      candidates.foldr (fun (sq, d) acc =>
        let cand : MoveSmtTerms := { fromSqE := smtBv sq.toNat 5, dirE := smtBv d.toNat 2, isJumpE := "true" }
        MoveSmtTerms.iteMerge (isLegalPred cand) cand acc)
        defaultMoveSmt
  | .firstLegalMoveFrom fromMask dir isJump =>
      let fromMaskE := fromMask.toSmtB b
      let dBits := dir.toDir
      allSquares.foldr (fun sq acc =>
        let cand : MoveSmtTerms :=
          { fromSqE := smtBv sq.toNat 5, dirE := smtBv dBits.toNat 2
          , isJumpE := if isJump then "true" else "false" }
        let cond := s!"(and {testSquareSmt fromMaskE cand.fromSqE} {isLegalPred cand})"
        MoveSmtTerms.iteMerge cond cand acc)
        defaultMoveSmt
  | .orElse primary fallback =>
      let pM := primary.toSmtMove isLegalPred b
      let fM := fallback.toSmtMove isLegalPred b
      MoveSmtTerms.iteMerge (isLegalPred pM) pM fM

/-!
## `Step`/`isLegal`/`apply` compiled to real `QF_BV` functions

Every helper below is emitted exactly once as a named `define-fun` with
*short, fixed* formal parameters (never the caller's own expression text),
so an arbitrarily large caller-supplied term (e.g. a deeply-nested
`PolicyExpr`'s compiled move) is referenced by *one* function call rather
than duplicated across a 128-way dispatch -- the dispatch tables below are
themselves bounded in size regardless of what a caller ultimately passes as
`fromSq`/`dir`.
-/

def bv32T : String := "(_ BitVec 32)"
def bv5T : String := "(_ BitVec 5)"
def bv2T : String := "(_ BitVec 2)"

/-- `(bm wm kg wt mj js)`: the canonical board formal-parameter list shared
by every board-taking `define-fun` below. -/
def boardParams : List (String × String) :=
  [("bm", bv32T), ("wm", bv32T), ("kg", bv32T), ("wt", "Bool"), ("mj", "Bool"), ("js", bv5T)]

/-- `(fromSq dir isJump)`: the canonical move formal-parameter list. -/
def moveParams : List (String × String) :=
  [("fromSq", bv5T), ("dir", bv2T), ("isJump", "Bool")]

/-- The board formal-parameter names themselves, as a `BoardSmtTerms`
(reused as the `b` argument whenever building a board-taking `define-fun`'s
*body*). -/
def bArgs : BoardSmtTerms :=
  { blackMenE := "bm", whiteMenE := "wm", kingsE := "kg"
  , whiteTurnE := "wt", midJumpE := "mj", jumperSqE := "js" }

/-- The board formal-parameter names, as plain argument strings (for
building *calls* to a board-taking `define-fun`). -/
def boardArgNames : List String := ["bm", "wm", "kg", "wt", "mj", "js"]

/-- `(name arg1 arg2 ...)`. -/
def callFn (name : String) (args : List String) : String :=
  s!"({name} {String.intercalate " " args})"

/-- `(ite (and (= dirE #bdN) (= sqE #bsN)) (onCase dN sN) acc)` folded over
all `4 × 32` `(dir, sq)` pairs: a bounded dispatch table for a value that
depends on *both* a symbolic direction and a symbolic square (used by
`isLegalAt`/`applyXAt`, where the move being checked/applied is fully
symbolic). -/
def dispatchDirSq (dirE sqE : String) (onCase : BitVec 2 → BitVec 5 → String)
    (elseCase : String) : String :=
  (List.range 4).foldr (fun dn accD =>
    (List.range 32).foldr (fun sn accS =>
      s!"(ite (and (= {dirE} {smtBv dn 2}) (= {sqE} {smtBv sn 5})) {onCase (BitVec.ofNat 2 dn) (BitVec.ofNat 5 sn)} {accS})")
      accD)
    elseCase

/-- Single-direction (`d` concrete) 32-way dispatch on a symbolic-or-concrete
square term `sqE` (used by `canJumpFromAt`, where the direction is unrolled
at codegen time but the square may be `js`, the move's `fromSq`, or a
concrete literal). -/
def dispatchSq32 (sqE : String) (onSq : BitVec 5 → String) (elseCase : String) : String :=
  (List.range 32).foldr (fun sn acc =>
    s!"(ite (= {sqE} {smtBv sn 5}) {onSq (BitVec.ofNat 5 sn)} {acc})") elseCase

def stepValidSmt (dirE sqE : String) : String :=
  dispatchDirSq dirE sqE (fun d sq => match stepTarget d sq with | some _ => "true" | none => "false") "false"
def stepLandSmt (dirE sqE : String) : String :=
  dispatchDirSq dirE sqE (fun d sq => match stepTarget d sq with | some l => smtBv l.toNat 5 | none => smtBv 0 5) (smtBv 0 5)
def jumpValidSmt (dirE sqE : String) : String :=
  dispatchDirSq dirE sqE (fun d sq => match jumpTarget d sq with | some _ => "true" | none => "false") "false"
def jumpMidSmt (dirE sqE : String) : String :=
  dispatchDirSq dirE sqE (fun d sq => match jumpTarget d sq with | some (m, _) => smtBv m.toNat 5 | none => smtBv 0 5) (smtBv 0 5)
def jumpLandSmt (dirE sqE : String) : String :=
  dispatchDirSq dirE sqE (fun d sq => match jumpTarget d sq with | some (_, l) => smtBv l.toNat 5 | none => smtBv 0 5) (smtBv 0 5)

def jumpValidAtDirSmt (d : BitVec 2) (sqE : String) : String :=
  dispatchSq32 sqE (fun sq => match jumpTarget d sq with | some _ => "true" | none => "false") "false"
def jumpMidAtDirSmt (d : BitVec 2) (sqE : String) : String :=
  dispatchSq32 sqE (fun sq => match jumpTarget d sq with | some (m, _) => smtBv m.toNat 5 | none => smtBv 0 5) (smtBv 0 5)
def jumpLandAtDirSmt (d : BitVec 2) (sqE : String) : String :=
  dispatchSq32 sqE (fun sq => match jumpTarget d sq with | some (_, l) => smtBv l.toNat 5 | none => smtBv 0 5) (smtBv 0 5)

/-- `dirsFor side isKing |>.contains dir` for a *symbolic* `dir`: `isKing`
permits every direction; otherwise only the two forward directions for
`side` (`northWest`/`northEast` = `0`/`1` for Black, `southWest`/`southEast`
= `2`/`3` for White). -/
def dirAllowedSymbolicSmt (dirE isKingE whiteTurnE : String) : String :=
  let isForwardDir := s!"(or (= {dirE} {smtBv 0 2}) (= {dirE} {smtBv 1 2}))"
  s!"(or {isKingE} (ite {isForwardDir} (not {whiteTurnE}) {whiteTurnE}))"

/-- `canJumpFrom`'s body for `canJumpFromAt`'s `define-fun` (`sq`, `bm`,
`wm`, `kg`, `wt` are all this function's own formal parameters -- bounded
size regardless of caller). -/
def canJumpFromAtBodySmt (b : BoardSmtTerms) (sqE : String) : String :=
  let isKingE := testSquareSmt b.kingsE sqE
  orAll <| allDirBits.map fun d =>
    andAll
      [ jumpValidAtDirSmt d sqE
      , dirAllowedSymbolicSmt (smtBv d.toNat 2) isKingE b.whiteTurnE
      , testSquareSmt b.oppE (jumpMidAtDirSmt d sqE)
      , s!"(not {testSquareSmt b.occE (jumpLandAtDirSmt d sqE)})"
      ]

def canJumpFromAtCall (bmE wmE kgE wtE sqE : String) : String :=
  callFn "canJumpFromAt" [bmE, wmE, kgE, wtE, sqE]

/-- Bit-parallel `hasAnyJump` body matching `CheckersProofs.BVBridge.hasAnyJumpBV_eq`:
when `midJump = true`, checks `canJumpFromAt` on `js`; otherwise checks the
4 diagonal 2-step bit-parallel shifts over `side` (forward) and `side & kg`
(backward) into `opp` then `~occ`. -/
def hasAnyJumpAtBodySmt (b : BoardSmtTerms) : String :=
  let midCase := canJumpFromAtCall b.blackMenE b.whiteMenE b.kingsE b.whiteTurnE b.jumperSqE
  let jumpDir (d : Diagonal) (movers : String) : String :=
    s!"(bvand ({d.shiftSmtFnName} (bvand ({d.shiftSmtFnName} {movers}) opp)) empty)"
  let blackJumps := bvOrAll
    [ jumpDir .northWest "side", jumpDir .northEast "side"
    , jumpDir .southWest "sk",   jumpDir .southEast "sk" ]
  let whiteJumps := bvOrAll
    [ jumpDir .southWest "side", jumpDir .southEast "side"
    , jumpDir .northWest "sk",   jumpDir .northEast "sk" ]
  let notMidCase :=
    s!"(let ((side {b.sideE}) (opp {b.oppE}) (empty (bvnot {b.occE}))) " ++
    s!"(let ((sk (bvand side {b.kingsE}))) " ++
    s!"(not (= (ite {b.whiteTurnE} {whiteJumps} {blackJumps}) #x00000000))))"
  s!"(ite {b.midJumpE} {midCase} {notMidCase})"

/-- Bit-parallel `existsLegalMoveAt` body: when `midJump = true`, requires
`testSquare side js ∧ canJumpFromAt js`; otherwise true iff `hasAnyJumpAt`
holds or any piece in `side`/`side & kg` has a legal quiet step into `~occ`. -/
def existsLegalMoveAtBodySmt (b : BoardSmtTerms) : String :=
  let midCase := andAll
    [ testSquareSmt b.sideE b.jumperSqE
    , canJumpFromAtCall b.blackMenE b.whiteMenE b.kingsE b.whiteTurnE b.jumperSqE ]
  let stepDir (d : Diagonal) (movers : String) : String :=
    s!"(bvand ({d.shiftSmtFnName} {movers}) empty)"
  let blackSteps := bvOrAll
    [ stepDir .northWest "side", stepDir .northEast "side"
    , stepDir .southWest "sk",   stepDir .southEast "sk" ]
  let whiteSteps := bvOrAll
    [ stepDir .southWest "side", stepDir .southEast "side"
    , stepDir .northWest "sk",   stepDir .northEast "sk" ]
  let anyStep :=
    s!"(let ((side {b.sideE}) (empty (bvnot {b.occE}))) " ++
    s!"(let ((sk (bvand side {b.kingsE}))) " ++
    s!"(not (= (ite {b.whiteTurnE} {whiteSteps} {blackSteps}) #x00000000))))"
  let notMidCase := s!"(or {callFn "hasAnyJumpAt" boardArgNames} {anyStep})"
  s!"(ite {b.midJumpE} {midCase} {notMidCase})"

/-- `isLegal`'s body for `isLegalAt`'s `define-fun`. `hasAnyJumpCallE` is a
pre-built call to `hasAnyJumpAt` (never recomputed inline). -/
def isLegalAtBodySmt (b : BoardSmtTerms) (hasAnyJumpCallE fromSqE dirE isJumpE : String) : String :=
  let c1 := testSquareSmt b.sideE fromSqE
  let midBranch := andAll [s!"(= {fromSqE} {b.jumperSqE})", isJumpE]
  let notMidBranch := s!"(or (not {hasAnyJumpCallE}) {isJumpE})"
  let c2 := s!"(ite {b.midJumpE} {midBranch} {notMidBranch})"
  let isKingE := testSquareSmt b.kingsE fromSqE
  let c3 := dirAllowedSymbolicSmt dirE isKingE b.whiteTurnE
  let jumpBranch :=
    andAll [ jumpValidSmt dirE fromSqE
           , testSquareSmt b.oppE (jumpMidSmt dirE fromSqE)
           , s!"(not {testSquareSmt b.occE (jumpLandSmt dirE fromSqE)})" ]
  let stepBranch :=
    andAll [ stepValidSmt dirE fromSqE
           , s!"(not {testSquareSmt b.occE (stepLandSmt dirE fromSqE)})" ]
  let c4 := s!"(ite {isJumpE} {jumpBranch} {stepBranch})"
  andAll [c1, c2, c3, c4]

/-- `promotes`'s SMT term: whichever promotion rank matches the mover's
side (`whiteTurnE` selects White's rank, else Black's). -/
def promotesSmt (whiteTurnE landE : String) : String :=
  s!"(ite {whiteTurnE} {testSquareSmt s!"#x{bv32Hex whitePromotionRank}" landE} {testSquareSmt s!"#x{bv32Hex blackPromotionRank}" landE})"

/-- All six post-`apply` board fields, computed once as SMT term strings
over board `b` and move terms `fromSqE`/`dirE`/`isJumpE` (all cheap formal
names when built for `applyXAt`'s bodies). Matches `Transition.apply`
exactly, including its `none`-case identity fallback and the king-row
promotion-stop rule. -/
def applyAllFieldsSmt (b : BoardSmtTerms) (fromSqE dirE isJumpE : String) : BoardSmtTerms :=
  let wasKingE := testSquareSmt b.kingsE fromSqE
  -- jump branch
  let capturedE := jumpMidSmt dirE fromSqE
  let jLandE := jumpLandSmt dirE fromSqE
  let jValidE := jumpValidSmt dirE fromSqE
  let jPromotesE := promotesSmt b.whiteTurnE jLandE
  let jBm' := s!"(ite {b.whiteTurnE} (bvand {b.blackMenE} (bvnot {squareBitSmt capturedE})) (bvor (bvand {b.blackMenE} (bvnot {squareBitSmt fromSqE})) {squareBitSmt jLandE}))"
  let jWm' := s!"(ite {b.whiteTurnE} (bvor (bvand {b.whiteMenE} (bvnot {squareBitSmt fromSqE})) {squareBitSmt jLandE}) (bvand {b.whiteMenE} (bvnot {squareBitSmt capturedE})))"
  let jKgCleared := s!"(bvand (bvand {b.kingsE} (bvnot {squareBitSmt fromSqE})) (bvnot {squareBitSmt capturedE}))"
  let jKg' := s!"(ite (or {wasKingE} {jPromotesE}) (bvor {jKgCleared} {squareBitSmt jLandE}) {jKgCleared})"
  let jJustPromoted := andAll [jPromotesE, s!"(not {wasKingE})"]
  let jContinues := andAll [s!"(not {jJustPromoted})", canJumpFromAtCall jBm' jWm' jKg' b.whiteTurnE jLandE]
  let jWhiteTurnOut := s!"(ite {jContinues} {b.whiteTurnE} (not {b.whiteTurnE}))"
  let jJumperSqOut := s!"(ite {jContinues} {jLandE} {smtBv 0 5})"
  let jBlackMenF := s!"(ite {jValidE} {jBm'} {b.blackMenE})"
  let jWhiteMenF := s!"(ite {jValidE} {jWm'} {b.whiteMenE})"
  let jKingsF := s!"(ite {jValidE} {jKg'} {b.kingsE})"
  let jWhiteTurnF := s!"(ite {jValidE} {jWhiteTurnOut} {b.whiteTurnE})"
  let jMidJumpF := s!"(ite {jValidE} {jContinues} {b.midJumpE})"
  let jJumperSqF := s!"(ite {jValidE} {jJumperSqOut} {b.jumperSqE})"
  -- step (quiet) branch
  let sLandE := stepLandSmt dirE fromSqE
  let sValidE := stepValidSmt dirE fromSqE
  let sPromotesE := promotesSmt b.whiteTurnE sLandE
  let sBm' := s!"(ite {b.whiteTurnE} {b.blackMenE} (bvor (bvand {b.blackMenE} (bvnot {squareBitSmt fromSqE})) {squareBitSmt sLandE}))"
  let sWm' := s!"(ite {b.whiteTurnE} (bvor (bvand {b.whiteMenE} (bvnot {squareBitSmt fromSqE})) {squareBitSmt sLandE}) {b.whiteMenE})"
  let sKgCleared := s!"(bvand {b.kingsE} (bvnot {squareBitSmt fromSqE}))"
  let sKg' := s!"(ite (or {wasKingE} {sPromotesE}) (bvor {sKgCleared} {squareBitSmt sLandE}) {sKgCleared})"
  let sBlackMenF := s!"(ite {sValidE} {sBm'} {b.blackMenE})"
  let sWhiteMenF := s!"(ite {sValidE} {sWm'} {b.whiteMenE})"
  let sKingsF := s!"(ite {sValidE} {sKg'} {b.kingsE})"
  let sWhiteTurnF := s!"(ite {sValidE} (not {b.whiteTurnE}) {b.whiteTurnE})"
  let sMidJumpF := s!"(ite {sValidE} false {b.midJumpE})"
  let sJumperSqF := s!"(ite {sValidE} {smtBv 0 5} {b.jumperSqE})"
  { blackMenE  := s!"(ite {isJumpE} {jBlackMenF} {sBlackMenF})"
  , whiteMenE  := s!"(ite {isJumpE} {jWhiteMenF} {sWhiteMenF})"
  , kingsE     := s!"(ite {isJumpE} {jKingsF} {sKingsF})"
  , whiteTurnE := s!"(ite {isJumpE} {jWhiteTurnF} {sWhiteTurnF})"
  , midJumpE   := s!"(ite {isJumpE} {jMidJumpF} {sMidJumpF})"
  , jumperSqE  := s!"(ite {isJumpE} {jJumperSqF} {sJumperSqF})" }

/-- `isLossSmt`'s body: the side to move has no pieces. -/
def isLossSmt (b : BoardSmtTerms) : String := s!"(= {b.sideE} #x00000000)"

/-- `ValidState`'s body, folding the canonical `jumperSq` clause in as the
same compound last conjunct `State.lean` uses. -/
def validStateBodySmt (b : BoardSmtTerms) : String :=
  andAll
    [ s!"(= (bvand {b.blackMenE} {b.whiteMenE}) #x00000000)"
    , s!"(bvule (popcount32 {b.blackMenE}) {smtBv 12 32})"
    , s!"(bvule (popcount32 {b.whiteMenE}) {smtBv 12 32})"
    , s!"(= (bvand {b.kingsE} (bvnot {b.occE})) #x00000000)"
    , s!"(= (bvand (bvand {b.blackMenE} (bvnot {b.kingsE})) #x{bv32Hex blackPromotionRank}) #x00000000)"
    , s!"(= (bvand (bvand {b.whiteMenE} (bvnot {b.kingsE})) #x{bv32Hex whitePromotionRank}) #x00000000)"
    , s!"(or (not {b.midJumpE}) {testSquareSmt b.sideE b.jumperSqE})"
    , s!"(or {b.midJumpE} (= {b.jumperSqE} {smtBv 0 5}))"
    ]

/-- `boardEqSmt b s`: `b` equals the concrete literal board `s`, field by
field (used by the finite `tablebase`/`tablebasePolicy` lookups). -/
def boardEqSmt (b : BoardSmtTerms) (s : BoardState) : String :=
  andAll
    [ s!"(= {b.blackMenE} #x{bv32Hex s.blackMen})"
    , s!"(= {b.whiteMenE} #x{bv32Hex s.whiteMen})"
    , s!"(= {b.kingsE} #x{bv32Hex s.kings})"
    , s!"(= {b.whiteTurnE} {if s.turn == .white then "true" else "false"})"
    , s!"(= {b.midJumpE} {if s.midJump then "true" else "false"})"
    , s!"(= {b.jumperSqE} {smtBv s.jumperSq.toNat 5})"
    ]

/-- Packed `firstLegalJump` body over `bArgs`, emitted once as
`firstLegalJumpPackedAt`. -/
def firstLegalJumpPackedBodySmt : String :=
  let candidates := allSquares.flatMap fun sq => allDirBits.map fun d => (sq, d)
  candidates.foldr (fun (sq, d) acc =>
    let legalE := callFn "isLegalAt" (boardArgNames ++ [smtBv sq.toNat 5, smtBv d.toNat 2, "true"])
    s!"(ite {legalE} {packedMoveLit sq.toNat d.toNat true} {acc})")
    defaultPackedMoveSmt

/-- Packed policy move body over `bArgs` (`tablebasePolicy` falling back to
`h.policy.toSmtPackedMove bArgs`), emitted once as `policyMoveAt`. -/
def policyMoveAtBodySmt (h : HybridProof) : String :=
  let fallback := h.policy.toSmtPackedMove bArgs
  h.tablebasePolicy.foldr (fun (board, move) acc =>
    s!"(ite {boardEqSmt bArgs board} {literalPackedMoveSmt move} {acc})")
    fallback

/-- All shared `define-fun`s for one `HybridProof` witness `h`, in
dependency order (`canJumpFromAt` before `hasAnyJumpAt` before `isLegalAt`
before `isLegalPackedAt`/`firstLegalJumpPackedAt`/`policyMoveAt`/
`existsLegalMoveAt`/`applyXAt`; `fortressAt`/`inTablebaseAt` before
`invariantAt`). -/
def sharedDefineFuns (h : HybridProof) : String :=
  let hasAnyJumpCall := callFn "hasAnyJumpAt" boardArgNames
  let applied := applyAllFieldsSmt bArgs "fromSq" "dir" "isJump"
  let isLegalPackedBody :=
    callFn "isLegalAt"
      (boardArgNames ++ ["((_ extract 7 3) mv)", "((_ extract 2 1) mv)", "(= ((_ extract 0 0) mv) #b1)"])
  String.intercalate "\n"
    [ defineFun "canJumpFromAt" [("bm", bv32T), ("wm", bv32T), ("kg", bv32T), ("wt", "Bool"), ("sq", bv5T)]
        "Bool" (canJumpFromAtBodySmt { blackMenE := "bm", whiteMenE := "wm", kingsE := "kg", whiteTurnE := "wt", midJumpE := "mj", jumperSqE := "js" } "sq")
    , defineFun "hasAnyJumpAt" boardParams "Bool" (hasAnyJumpAtBodySmt bArgs)
    , defineFun "isLegalAt" (boardParams ++ moveParams) "Bool"
        (isLegalAtBodySmt bArgs hasAnyJumpCall "fromSq" "dir" "isJump")
    , defineFun "isLegalPackedAt" (boardParams ++ [("mv", bv8T)]) "Bool" isLegalPackedBody
    , defineFun "firstLegalJumpPackedAt" boardParams bv8T firstLegalJumpPackedBodySmt
    , defineFun "policyMoveAt" boardParams bv8T (policyMoveAtBodySmt h)
    , defineFun "existsLegalMoveAt" boardParams "Bool" (existsLegalMoveAtBodySmt bArgs)
    , defineFun "applyBlackMenAt" (boardParams ++ moveParams) bv32T applied.blackMenE
    , defineFun "applyWhiteMenAt" (boardParams ++ moveParams) bv32T applied.whiteMenE
    , defineFun "applyKingsAt" (boardParams ++ moveParams) bv32T applied.kingsE
    , defineFun "applyWhiteTurnAt" (boardParams ++ moveParams) "Bool" applied.whiteTurnE
    , defineFun "applyMidJumpAt" (boardParams ++ moveParams) "Bool" applied.midJumpE
    , defineFun "applyJumperSqAt" (boardParams ++ moveParams) bv5T applied.jumperSqE
    , defineFun "isLossAt" boardParams "Bool" (isLossSmt bArgs)
    , defineFun "validStateAt" boardParams "Bool" (validStateBodySmt bArgs)
    , defineFun "fortressAt" boardParams "Bool" (h.fortress.toSmtB bArgs)
    , defineFun "inTablebaseAt" boardParams "Bool"
        (if h.tablebase.isEmpty then "false" else orAll (h.tablebase.map (boardEqSmt bArgs)))
    , defineFun "invariantAt" boardParams "Bool"
        (s!"(or {callFn "fortressAt" boardArgNames} {callFn "inTablebaseAt" boardArgNames})")
    ]

def obligationPreamble (h : HybridProof) : String :=
  "(set-logic QF_BV)\n" ++ popcount32DefineFun ++ "\n" ++ popcountOddDefineFun ++ "\n" ++
  diagRayDefineFuns ++ sharedDefineFuns h ++ "\n"

def freeBoardDecls : String :=
  "(declare-const blackMen (_ BitVec 32))\n" ++
  "(declare-const whiteMen (_ BitVec 32))\n" ++
  "(declare-const kings (_ BitVec 32))\n" ++
  "(declare-const whiteTurn Bool)\n" ++
  "(declare-const midJump Bool)\n" ++
  "(declare-const jumperSq (_ BitVec 5))\n"

def freeBoardArgs : List String := ["blackMen", "whiteMen", "kings", "whiteTurn", "midJump", "jumperSq"]

def boardLitArgs (s : BoardState) : List String :=
  [ s!"#x{bv32Hex s.blackMen}", s!"#x{bv32Hex s.whiteMen}", s!"#x{bv32Hex s.kings}"
  , if s.turn == .white then "true" else "false"
  , if s.midJump then "true" else "false"
  , smtBv s.jumperSq.toNat 5 ]

/-- `Initiation h start`, as a `QF_BV` `unsat` refutation query: `start` is
fully concrete, so no free consts are needed. -/
def initiationSmt (h : HybridProof) (start : BoardState) : String :=
  let args := boardLitArgs start
  obligationPreamble h ++
  s!"(assert (not (and {callFn "validStateAt" args} {callFn "invariantAt" args})))\n" ++
  "(check-sat)\n"

/-- `Safety h Step`, as a `QF_BV` `unsat` refutation query. The guard's and
conclusion's `∃ m s', Step s m s'` are both the *same* finite, bounded
disjunction `existsLegalMoveAt` (`s'` is always `apply s m`, so only the
move itself is existential, and the move ranges over a known-finite
`32 × 4 × 2` domain -- no genuine quantifier is needed). -/
def safetySmt (h : HybridProof) : String :=
  let va := callFn "validStateAt" freeBoardArgs
  let mg := s!"(=> midJump {callFn "existsLegalMoveAt" freeBoardArgs})"
  let iv := callFn "invariantAt" freeBoardArgs
  let turnBlack := "(not whiteTurn)"
  let concl := s!"(and (not {callFn "isLossAt" freeBoardArgs}) {callFn "existsLegalMoveAt" freeBoardArgs})"
  obligationPreamble h ++ freeBoardDecls ++
  s!"(assert (not (=> (and {va} {mg} {iv} {turnBlack}) {concl})))\n" ++
  "(check-sat)\n"

/-- The policy move `BlackClosure` actually checks: a finite `tablebasePolicy`
lookup (exact board equality) falling back to `h.policy`'s own compiled
Skolem move. -/
def policySmtMove (h : HybridProof) (isLegalPred : MoveSmtTerms → String) (b : BoardSmtTerms) :
    MoveSmtTerms :=
  let fallback := h.policy.toSmtMove isLegalPred b
  h.tablebasePolicy.foldr (fun (board, move) acc =>
    MoveSmtTerms.iteMerge (boardEqSmt b board) (literalMoveSmt move) acc)
    fallback

/-- `BlackClosure h Step isLegal`, as a `QF_BV` `unsat` refutation query.
Evaluates the shared `policyMoveAt` `define-fun` once on `freeBoardArgs` and
unpacks `(chosenFromSq, chosenDir, chosenIsJump)` via `let`, so all symbols
are properly bound to `freeBoardDecls` and policy evaluation stays linear. -/
def blackClosureSmt (h : HybridProof) : String :=
  let va := callFn "validStateAt" freeBoardArgs
  let mg := s!"(=> midJump {callFn "existsLegalMoveAt" freeBoardArgs})"
  let iv := callFn "invariantAt" freeBoardArgs
  let turnBlack := "(not whiteTurn)"
  let chosenArgs := freeBoardArgs ++ ["chosenFromSq", "chosenDir", "chosenIsJump"]
  let legal := callFn "isLegalAt" chosenArgs
  let newArgs :=
    [ callFn "applyBlackMenAt" chosenArgs, callFn "applyWhiteMenAt" chosenArgs
    , callFn "applyKingsAt" chosenArgs, callFn "applyWhiteTurnAt" chosenArgs
    , callFn "applyMidJumpAt" chosenArgs, callFn "applyJumperSqAt" chosenArgs ]
  let concl := s!"(and {legal} {callFn "invariantAt" newArgs})"
  let letMove := s!"((chosenMove {callFn "policyMoveAt" freeBoardArgs}))"
  let letFields :=
    "((chosenFromSq ((_ extract 7 3) chosenMove)) " ++
    "(chosenDir ((_ extract 2 1) chosenMove)) " ++
    "(chosenIsJump (= ((_ extract 0 0) chosenMove) #b1)))"
  obligationPreamble h ++ freeBoardDecls ++
  s!"(assert (let {letMove} (let {letFields} (not (=> (and {va} {mg} {iv} {turnBlack}) {concl})))))\n" ++
  "(check-sat)\n"

/-- `WhiteClosure h Step`, as a `QF_BV` `unsat` refutation query. `m`'s
three fields are ordinary free consts (universally quantified by the
refutation convention, matching `WhiteClosure`'s own `∀ s m s'`), and
`s' = apply s m` is substituted directly rather than declared separately. -/
def whiteClosureSmt (h : HybridProof) : String :=
  let va := callFn "validStateAt" freeBoardArgs
  let mg := s!"(=> midJump {callFn "existsLegalMoveAt" freeBoardArgs})"
  let iv := callFn "invariantAt" freeBoardArgs
  let turnWhite := "whiteTurn"
  let moveArgs := freeBoardArgs ++ ["fromSq", "dir", "isJump"]
  let legal := callFn "isLegalAt" moveArgs
  let newArgs :=
    [ callFn "applyBlackMenAt" moveArgs, callFn "applyWhiteMenAt" moveArgs
    , callFn "applyKingsAt" moveArgs, callFn "applyWhiteTurnAt" moveArgs
    , callFn "applyMidJumpAt" moveArgs, callFn "applyJumperSqAt" moveArgs ]
  obligationPreamble h ++ freeBoardDecls ++
  "(declare-const fromSq (_ BitVec 5))\n(declare-const dir (_ BitVec 2))\n(declare-const isJump Bool)\n" ++
  s!"(assert (not (=> (and {va} {mg} {iv} {turnWhite} {legal}) {callFn "invariantAt" newArgs})))\n" ++
  "(check-sat)\n"

/-!
## Witness JSON decoding (`--emit-smt`)

Manual recursive `Lean.Json` decoders for `BoardState`/`AtomicMove`/
`Diagonal`/`MaskExpr`/`BitboardExpr`/`PolicyExpr`/`HybridProof`, so
`--emit-smt` accepts *any* serialized `HybridProof` witness, not just the
one committed in `CheckersProofs.Slice4pc`.
-/

def decodeBitVec (w : Nat) (j : Lean.Json) : Except String (BitVec w) := do
  let n ← j.getNat?
  pure (BitVec.ofNat w n)

def decodeSide (j : Lean.Json) : Except String Side := do
  match (← j.getStr?) with
  | "black" => pure .black
  | "white" => pure .white
  | s => throw s!"invalid Side: {s}"

def getObjValAlt? (j : Lean.Json) (k1 k2 : String) : Except String Lean.Json :=
  match j.getObjVal? k1 with
  | .ok v => pure v
  | .error _ => j.getObjVal? k2

def getTag? (j : Lean.Json) : Except String String := do
  (← getObjValAlt? j "tag" "node").getStr?

def unwrapAst (j : Lean.Json) : Lean.Json :=
  match j.getObjVal? "ast" with
  | .ok inner => inner
  | .error _ => j

def decodeBoardState (j : Lean.Json) : Except String BoardState := do
  let turn ←
    match j.getObjVal? "turn" with
    | .ok tv => decodeSide tv
    | .error _ =>
        match j.getObjVal? "whiteTurn" with
        | .ok wv => pure (if (← wv.getBool?) then .white else .black)
        | .error e => throw e
  let midJump ←
    match j.getObjVal? "midJump" with
    | .ok mjv => mjv.getBool?
    | .error _ => pure false
  let jumperSq ←
    match j.getObjVal? "jumperSq" with
    | .ok jsv => decodeBitVec 5 jsv
    | .error _ => pure 0#5
  pure
    { blackMen := (← decodeBitVec 32 (← j.getObjVal? "blackMen"))
    , whiteMen := (← decodeBitVec 32 (← j.getObjVal? "whiteMen"))
    , kings := (← decodeBitVec 32 (← j.getObjVal? "kings"))
    , turn := turn
    , midJump := midJump
    , jumperSq := jumperSq }

def decodeAtomicMove (j : Lean.Json) : Except String AtomicMove := do
  pure
    { fromSq := (← decodeBitVec 5 (← j.getObjVal? "fromSq"))
    , dir := (← decodeBitVec 2 (← j.getObjVal? "dir"))
    , isJump := (← (← j.getObjVal? "isJump").getBool?) }

def decodeDiagonal (j : Lean.Json) : Except String Diagonal := do
  match j.getStr? with
  | .ok "northEast" => pure .northEast
  | .ok "northWest" => pure .northWest
  | .ok "southEast" => pure .southEast
  | .ok "southWest" => pure .southWest
  | .ok s => throw s!"invalid Diagonal: {s}"
  | .error _ =>
      match j.getNat? with
      | .ok 0 => pure .northWest
      | .ok 1 => pure .northEast
      | .ok 2 => pure .southWest
      | .ok 3 => pure .southEast
      | .ok n => throw s!"invalid Diagonal index: {n}"
      | .error e => throw e

partial def decodeMaskExpr (j : Lean.Json) : Except String MaskExpr := do
  match (← getTag? j) with
  | "blackMask" => pure .blackMask
  | "whiteMask" => pure .whiteMask
  | "kingsMask" => pure .kingsMask
  | "jumperMask" => pure .jumperMask
  | "const" => pure (.const (← decodeBitVec 32 (← getObjValAlt? j "m" "value")))
  | "and" => pure (.and (← decodeMaskExpr (← j.getObjVal? "l")) (← decodeMaskExpr (← j.getObjVal? "r")))
  | "or" => pure (.or (← decodeMaskExpr (← j.getObjVal? "l")) (← decodeMaskExpr (← j.getObjVal? "r")))
  | "not" => pure (.not (← decodeMaskExpr (← j.getObjVal? "e")))
  | "shift" => pure (.shift (← decodeDiagonal (← getObjValAlt? j "d" "dir")) (← decodeMaskExpr (← j.getObjVal? "e")))
  | "diagRay" => pure (.diagRay (← decodeDiagonal (← getObjValAlt? j "d" "dir")) (← decodeMaskExpr (← j.getObjVal? "e")))
  | tag => throw s!"invalid MaskExpr tag: {tag}"

partial def decodeBitboardExpr (j : Lean.Json) : Except String BitboardExpr := do
  match (← getTag? j) with
  | "isEmpty" => pure (.isEmpty (← decodeMaskExpr (← j.getObjVal? "e")))
  | "isSubset" => pure (.isSubset (← decodeMaskExpr (← j.getObjVal? "l")) (← decodeMaskExpr (← j.getObjVal? "r")))
  | "popcountAtMost" =>
      pure (.popcountAtMost (← decodeBitVec 6 (← j.getObjVal? "bound")) (← decodeMaskExpr (← j.getObjVal? "e")))
  | "adjacent" =>
      pure (.adjacent (← decodeDiagonal (← getObjValAlt? j "d" "dir")) (← decodeMaskExpr (← j.getObjVal? "from"))
        (← decodeMaskExpr (← j.getObjVal? "to")))
  | "isMidJump" => pure .isMidJump
  | "isBlackTurn" => pure .isBlackTurn
  | "andE" => pure (.andE (← decodeBitboardExpr (← j.getObjVal? "l")) (← decodeBitboardExpr (← j.getObjVal? "r")))
  | "orE" => pure (.orE (← decodeBitboardExpr (← j.getObjVal? "l")) (← decodeBitboardExpr (← j.getObjVal? "r")))
  | "notE" => pure (.notE (← decodeBitboardExpr (← j.getObjVal? "e")))
  | "popcountOdd" => pure (.popcountOdd (← decodeMaskExpr (← j.getObjVal? "e")))
  | tag => throw s!"invalid BitboardExpr tag: {tag}"

partial def decodePolicyExpr (j : Lean.Json) : Except String PolicyExpr := do
  match (← getTag? j) with
  | "choose" => pure (.choose (← decodeAtomicMove (← j.getObjVal? "m")))
  | "ite" =>
      pure (.ite (← decodeBitboardExpr (← j.getObjVal? "cond")) (← decodePolicyExpr (← j.getObjVal? "then"))
        (← decodePolicyExpr (← j.getObjVal? "else")))
  | "firstLegalJump" => pure .firstLegalJump
  | "firstLegalMoveFrom" =>
      pure (.firstLegalMoveFrom (← decodeMaskExpr (← j.getObjVal? "fromMask"))
        (← decodeDiagonal (← getObjValAlt? j "dir" "d"))
        (← (← j.getObjVal? "isJump").getBool?))
  | "orElse" =>
      pure (.orElse (← decodePolicyExpr (← j.getObjVal? "primary")) (← decodePolicyExpr (← j.getObjVal? "fallback")))
  | tag => throw s!"invalid PolicyExpr tag: {tag}"

def decodeTablebasePair (j : Lean.Json) : Except String (BoardState × AtomicMove) := do
  pure (← decodeBoardState (← j.getObjVal? "state"), ← decodeAtomicMove (← j.getObjVal? "move"))

/-- A full serializable `HybridProof` witness, plus the designated start
state `Initiation` is checked against. -/
structure Witness where
  start : BoardState
  proof : HybridProof

def decodeWitness (j : Lean.Json) : Except String Witness := do
  let fortressJson := unwrapAst (← getObjValAlt? j "fortress" "fortress_expr")
  let policyJson := unwrapAst (← getObjValAlt? j "policy" "policy_expr")
  let fortress ← decodeBitboardExpr fortressJson
  let policy ← decodePolicyExpr policyJson
  let tablebase ←
    match j.getObjVal? "tablebase" with
    | .ok tb => (← tb.getArr?).toList.mapM decodeBoardState
    | .error _ => pure []
  let tablebasePolicy ←
    match j.getObjVal? "tablebasePolicy" with
    | .ok tbp => (← tbp.getArr?).toList.mapM decodeTablebasePair
    | .error _ => pure []
  let start ← decodeBoardState (← getObjValAlt? j "start" "start_state")
  pure
    { start := start
    , proof := { fortress := fortress, policy := policy, tablebase := tablebase, tablebasePolicy := tablebasePolicy } }

/-!
## `codegen_cli` entry point (`CodegenMain.lean`, `lean/lakefile.lean`)
-/

/-- `lake exe codegen_cli --write`: writes `cpp/generated/checkers_ir.cuh`
and stamps `cpp/generated/checkers_ir.sha256` with `sha256sum` on the exact
bytes written. -/
def writeIr : IO Unit := do
  let some dir := cuhPath.parent | throw <| IO.userError s!"no parent dir for {cuhPath}"
  IO.FS.createDirAll dir
  IO.FS.writeFile cuhPath generatedHeader
  let out ← IO.Process.output { cmd := "sha256sum", args := #[cuhPath.toString] }
  if out.exitCode != 0 then
    throw <| IO.userError s!"sha256sum failed: {out.stderr}"
  IO.FS.writeFile shaPath out.stdout

/-- `lake exe codegen_cli --check`: re-derives `generatedHeader` and its
SHA-256 and compares both against the committed files, returning `true`
only on an exact match. -/
def checkIr : IO Bool := do
  if !(← cuhPath.pathExists) || !(← shaPath.pathExists) then
    IO.eprintln s!"codegen_cli --check: missing {cuhPath} or {shaPath}"
    pure false
  else
    let committedCuh ← IO.FS.readFile cuhPath
    if committedCuh != generatedHeader then
      IO.eprintln "codegen_cli --check: checkers_ir.cuh drift detected"
      pure false
    else
      let out ← IO.Process.output { cmd := "sha256sum", args := #[cuhPath.toString] }
      if out.exitCode != 0 then
        throw <| IO.userError s!"sha256sum failed: {out.stderr}"
      let committedSha ← IO.FS.readFile shaPath
      if out.stdout != committedSha then
        IO.eprintln "codegen_cli --check: checkers_ir.sha256 drift detected"
        pure false
      else
        pure true

/-- `lake exe codegen_cli --emit-smt <witness.json> <out-dir>`: decodes a
serialized `HybridProof` witness and emits all four `alternating-closure`
obligations as real `unsat` `QF_BV` SMT-LIB2 queries. -/
def emitSmt (witnessPath outDir : String) : IO Bool := do
  let txt ← IO.FS.readFile witnessPath
  match Lean.Json.parse txt >>= decodeWitness with
  | .error e =>
      IO.eprintln s!"codegen_cli --emit-smt: {e}"
      pure false
  | .ok w =>
      IO.FS.createDirAll (outDir : System.FilePath)
      IO.FS.writeFile (System.FilePath.mk outDir / "initiation.smt2") (initiationSmt w.proof w.start)
      IO.FS.writeFile (System.FilePath.mk outDir / "safety.smt2") (safetySmt w.proof)
      IO.FS.writeFile (System.FilePath.mk outDir / "black_closure.smt2") (blackClosureSmt w.proof)
      IO.FS.writeFile (System.FilePath.mk outDir / "white_closure.smt2") (whiteClosureSmt w.proof)
      pure true

/-- `codegen_cli`'s argument-dispatching main body. -/
def codegenMain (args : List String) : IO UInt32 := do
  match args with
  | ["--write"] =>
      writeIr
      IO.println s!"codegen_cli --write: wrote {cuhPath} and {shaPath}"
      pure 0
  | ["--check"] =>
      if (← checkIr) then
        IO.println "codegen_cli --check: ok"
        pure 0
      else
        pure 1
  | ["--emit-smt", witnessPath, outDir] =>
      if (← emitSmt witnessPath outDir) then
        IO.println s!"codegen_cli --emit-smt: wrote 4 obligation files to {outDir}"
        pure 0
      else
        pure 1
  | _ =>
      IO.eprintln "usage: codegen_cli (--write | --check | --emit-smt <witness.json> <out-dir>)"
      pure 2

end CheckersCore
