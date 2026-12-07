import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant

/-!
# `CheckersCore.Codegen`

Deterministic codegen (`docs/process.md` Stratum 3, `glossary.md`
`checkers-core`): a single Lean specification (`State.lean`, `Transition.lean`,
`Invariant.lean`) compiles three ways -- Lean evaluation, `QF_BV` SMT-LIB2
refutation queries (`toSmt`), and a self-contained C++/CUDA header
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

`regenerate`'s `#eval` at the bottom of this file writes
`cpp/generated/checkers_ir.cuh` and stamps `cpp/generated/checkers_ir.sha256`
using `sha256sum` on the exact bytes written.
-/

namespace CheckersCore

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

/-- `MaskExpr` compiled to an SMT-LIB2 `QF_BV` bitvector term over the
free constants `blackMen`/`whiteMen`/`kings`. -/
partial def MaskExpr.toSmt : MaskExpr → String
  | .blackMask => "blackMen"
  | .whiteMask => "whiteMen"
  | .kingsMask => "kings"
  | .const m => s!"#x{bv32Hex m}"
  | .and l r => s!"(bvand {l.toSmt} {r.toSmt})"
  | .or l r => s!"(bvor {l.toSmt} {r.toSmt})"
  | .not e => s!"(bvnot {e.toSmt})"
  | .shift d e => d.toSmtShiftOf e.toSmt

/-- `MaskExpr` compiled to a C++/CUDA `uint32_t`-valued expression over
`blackMen`/`whiteMen`/`kings`. -/
partial def MaskExpr.toCuda : MaskExpr → String
  | .blackMask => "blackMen"
  | .whiteMask => "whiteMen"
  | .kingsMask => "kings"
  | .const m => s!"0x{bv32Hex m}u"
  | .and l r => s!"({l.toCuda} & {r.toCuda})"
  | .or l r => s!"({l.toCuda} | {r.toCuda})"
  | .not e => s!"(~{e.toCuda})"
  | .shift d e => d.toCudaShiftOf e.toCuda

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

/-- The `QF_BV` preamble shared by every emitted obligation: logic
declaration, board-mask constants, turn/mid-jump flags, and `popcount32`. -/
def smtPreamble : String :=
  "(set-logic QF_BV)\n" ++
  "(declare-const blackMen (_ BitVec 32))\n" ++
  "(declare-const whiteMen (_ BitVec 32))\n" ++
  "(declare-const kings (_ BitVec 32))\n" ++
  "(declare-const isBlackTurn Bool)\n" ++
  "(declare-const midJump Bool)\n" ++
  popcount32DefineFun ++ "\n"

/-- `BitboardExpr` compiled to an SMT-LIB2 `QF_BV` Boolean term. -/
partial def BitboardExpr.toSmt : BitboardExpr → String
  | .isEmpty e => s!"(= {e.toSmt} #x00000000)"
  | .isSubset l r => s!"(= (bvand {l.toSmt} (bvnot {r.toSmt})) #x00000000)"
  | .popcountAtMost bound e => s!"(bvule (popcount32 {e.toSmt}) (_ bv{bound} 32))"
  | .adjacent d from_ to => s!"(not (= (bvand {d.toSmtShiftOf from_.toSmt} {to.toSmt}) #x00000000))"
  | .isMidJump => "midJump"
  | .isBlackTurn => "isBlackTurn"
  | .andE l r => s!"(and {l.toSmt} {r.toSmt})"
  | .orE l r => s!"(or {l.toSmt} {r.toSmt})"
  | .notE e => s!"(not {e.toSmt})"
  | .quiesce _fuel e => e.toSmt

/-- `BitboardExpr` compiled to a C++/CUDA `bool`-valued expression. -/
partial def BitboardExpr.toCuda : BitboardExpr → String
  | .isEmpty e => s!"({e.toCuda} == 0u)"
  | .isSubset l r => s!"(({l.toCuda} & ~{r.toCuda}) == 0u)"
  | .popcountAtMost bound e => s!"(checkers_popcount32({e.toCuda}) <= {bound}u)"
  | .adjacent d from_ to => s!"(({d.toCudaShiftOf from_.toCuda} & {to.toCuda}) != 0u)"
  | .isMidJump => "midJump"
  | .isBlackTurn => "isBlackTurn"
  | .andE l r => s!"({l.toCuda} && {r.toCuda})"
  | .orE l r => s!"({l.toCuda} || {r.toCuda})"
  | .notE e => s!"(!{e.toCuda})"
  | .quiesce _fuel e => e.toCuda

/-- A full `QF_BV` refutation query for obligation `name`/`e`: assert the
obligation's own negation and ask for `unsat`. -/
def BitboardExpr.toSmtObligation (name : String) (e : BitboardExpr) : String :=
  smtPreamble ++
  s!"(define-fun {name} () Bool {e.toSmt})\n" ++
  s!"(assert (not {name}))\n" ++
  "(check-sat)\n"

/-- `BitboardExpr` compiled to a standalone C++/CUDA host+device boolean
function. -/
def BitboardExpr.toCudaDeviceFn (name : String) (e : BitboardExpr) : String :=
  s!"CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool {name}(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, bool isBlackTurn = true, bool midJump = false) \{\n" ++
  "  (void)isBlackTurn;\n" ++
  "  (void)midJump;\n" ++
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

/-- Escape a Lean `String` for embedding as a C string-literal body. -/
def cEscape (s : String) : String :=
  s.foldl (fun acc c =>
    match c with
    | '\n' => acc ++ "\\n"
    | '"' => acc ++ "\\\""
    | '\\' => acc ++ "\\\\"
    | _ => acc.push c) ""

/-- Authoritative C++/CUDA atomic transition kernel emitted directly from
`CheckersCore.State` and `CheckersCore.Transition`. -/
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
  "  return ((board >> sq) & 1u) == 1u;\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE uint32_t checkers_square_bit(int sq) {\n" ++
  "  return 1u << sq;\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE int checkers_step_target(int dir, int sq) {\n" ++
  "  return static_cast<int>(kCheckersStepTarget[dir & 3][sq & 31]);\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_jump_target(int dir, int sq, int &mid, int &land) {\n" ++
  "  int m = static_cast<int>(kCheckersJumpMid[dir & 3][sq & 31]);\n" ++
  "  if (m < 0) return false;\n" ++
  "  mid = m;\n" ++
  "  land = static_cast<int>(kCheckersJumpLand[dir & 3][sq & 31]);\n" ++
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
  "  if (isKing) return (dir >= 0 && dir <= 3);\n" ++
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
  "         (!s.midJump || checkers_test_square(side, static_cast<int>(s.jumperSq)));\n" ++
  "}\n\n" ++
  "CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_is_legal(\n" ++
  "    const CheckersBoardState &s, const CheckersAtomicMove &m) {\n" ++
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
`CheckersCore.Transition`, compiled `validStateObligation`, and its embedded
SMT-LIB2 `QF_BV` obligation. -/
def generatedHeader : String :=
  "// GENERATED FILE -- do not hand-edit.\n" ++
  "// Produced deterministically by `lean/CheckersCore/Codegen.lean`'s\n" ++
  "// `regenerate` from `CheckersCore.State`/`Transition`/`Invariant`.\n" ++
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
  BitboardExpr.toCudaDeviceFn "checkers_valid_state_obligation" validStateObligation ++
  "\n" ++
  "// The same `validStateObligation` AST compiled to an SMT-LIB2 QF_BV\n" ++
  "// refutation query (one codegen-emitter emits the CUDA kernel above\n" ++
  "// and this SMT obligation together, never the kernel alone):\n" ++
  "static const char *const kCheckersIrSmtObligation =\n" ++
  "    \"" ++ cEscape (BitboardExpr.toSmtObligation "valid_state_obligation" validStateObligation) ++ "\";\n"

def cuhPath : System.FilePath := "../cpp/generated/checkers_ir.cuh"
def shaPath : System.FilePath := "../cpp/generated/checkers_ir.sha256"

def regenerate : IO Unit := do
  let some dir := cuhPath.parent | throw <| IO.userError s!"no parent dir for {cuhPath}"
  IO.FS.createDirAll dir
  IO.FS.writeFile cuhPath generatedHeader
  let out ← IO.Process.output { cmd := "sha256sum", args := #[cuhPath.toString] }
  if out.exitCode != 0 then
    throw <| IO.userError s!"sha256sum failed: {out.stderr}"
  IO.FS.writeFile shaPath out.stdout

#eval regenerate

end CheckersCore
