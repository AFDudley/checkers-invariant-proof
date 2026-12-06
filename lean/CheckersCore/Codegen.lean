import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant

/-!
# `CheckersCore.Codegen`

Deterministic codegen (`docs/process.md` Stratum 3, `glossary.md`
`checkers-core`): a single `BitboardExpr`/`MaskExpr` AST compiles three ways
-- Lean `BitboardExpr.eval` (already total, `CheckersCore.Invariant`), a
`QF_BV` SMT-LIB2 refutation query (`toSmt`), and a CUDA `__device__` boolean
function (`toCuda`) -- so no hand-maintained duplicate rules engine exists
for the obligations this file compiles. The three diagonal-shift constants
(`Diagonal.shiftAmt`/`shiftLeft`) are extracted once here and pinned against
`Invariant.lean`'s own `Diagonal.shift` by a `decide`-checked `example`
below, so a future edit to either definition that diverges fails this
module's build rather than silently miscompiling the generated output.

`regenerate`'s `#eval` at the bottom of this file writes
`cpp/generated/checkers_ir.cuh` and shells out to the standard `sha256sum`
coreutil (present in every build environment, `nix/gate.nix`) to stamp
`cpp/generated/checkers_ir.sha256` from the actual bytes just written --
the committed hash is never hand-computed, so it cannot drift from the
artifact it locks. `scripts/gate.sh`'s `p05_lake_build` check
(`lake build CheckersCore.Codegen`) re-runs this `#eval` on every fresh
build, matching `docs/process.md`'s Stratum 3 description ("Static gate
re-runs `CheckersCore.Codegen`, asserts SHA-256 ... matches the committed
hash"); the always-on `ir_hash_lock` check then verifies the committed
`.sha256` matches the committed `.cuh` on every `scripts/gate.sh` run,
build or no build.
-/

namespace CheckersCore

/-- Render `n` as exactly `width` lowercase hex digits, zero-padded on the
left (`n` must fit in `width` hex digits; both call sites below pass a
32-bit mask with `width := 8`). -/
def hexPad (n : Nat) (width : Nat) : String :=
  let s := String.ofList (Nat.toDigits 16 n)
  let pad := width - s.length
  String.ofList (List.replicate pad '0') ++ s

/-- Render a 32-bit mask as exactly 8 lowercase hex digits: the shared body
of both SMT-LIB2's `#x`-literal and C/CUDA's `0x`-literal, so the two
backends never independently re-render the same constant. -/
def bv32Hex (b : BitVec 32) : String := hexPad b.toNat 8

/-- The magnitude of `Diagonal.shift`'s bit-shift, extracted once as plain
data (`Invariant.lean`'s `Diagonal.shift` itself is an opaque function, not
inspectable data). -/
def Diagonal.shiftAmt : Diagonal → Nat
  | .northEast => 4
  | .northWest => 3
  | .southEast => 3
  | .southWest => 4

/-- Whether `Diagonal.shift`'s bit-shift is a left shift (`<<<`) or a right
shift (`>>>`). -/
def Diagonal.shiftLeft : Diagonal → Bool
  | .northEast => true
  | .northWest => true
  | .southEast => false
  | .southWest => false

/-- Codegen's extracted `(shiftAmt, shiftLeft)` pair reproduces
`Invariant.lean`'s `Diagonal.shift` exactly, for every diagonal and an
arbitrary mask -- checked by `rfl` at `lake build` time. -/
example (d : Diagonal) (b : BitVec 32) :
    d.shift b = (if d.shiftLeft then b <<< d.shiftAmt else b >>> d.shiftAmt) := by
  cases d <;> rfl

/-- `Diagonal.shiftAmt`/`shiftLeft` rendered as an SMT-LIB2 `bvshl`/`bvlshr`
application over `inner`. -/
def Diagonal.toSmtShiftOf (d : Diagonal) (inner : String) : String :=
  let amt := s!"#x{bv32Hex (BitVec.ofNat 32 d.shiftAmt)}"
  if d.shiftLeft then s!"(bvshl {inner} {amt})" else s!"(bvlshr {inner} {amt})"

/-- `Diagonal.shiftAmt`/`shiftLeft` rendered as a CUDA `<<`/`>>` application
over `inner`. -/
def Diagonal.toCudaShiftOf (d : Diagonal) (inner : String) : String :=
  if d.shiftLeft then s!"({inner} << {d.shiftAmt}u)" else s!"({inner} >> {d.shiftAmt}u)"

/-- `MaskExpr` compiled to an SMT-LIB2 `QF_BV` bitvector term over the
free constants `blackMen`/`whiteMen`/`kings` (`smtPreamble` below declares
them). Structural recursion on `MaskExpr` mirrors `MaskExpr.eval` node for
node. -/
partial def MaskExpr.toSmt : MaskExpr → String
  | .blackMask => "blackMen"
  | .whiteMask => "whiteMen"
  | .kingsMask => "kings"
  | .const m => s!"#x{bv32Hex m}"
  | .and l r => s!"(bvand {l.toSmt} {r.toSmt})"
  | .or l r => s!"(bvor {l.toSmt} {r.toSmt})"
  | .not e => s!"(bvnot {e.toSmt})"
  | .shift d e => d.toSmtShiftOf e.toSmt

/-- `MaskExpr` compiled to a CUDA `uint32_t`-valued expression over the
device-function parameters `blackMen`/`whiteMen`/`kings`. Structural
recursion on `MaskExpr` mirrors `MaskExpr.eval` node for node, the same
shape `toSmt` mirrors. -/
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
(pure `QF_BV`: no `int2bv`, no mixed-theory numerals), called as
`(popcount32 x)` wherever `BitboardExpr.toSmt` compiles a
`popcountAtMost`. -/
def popcount32DefineFun : String :=
  let bits := (List.range 32).map fun i =>
    s!"((_ zero_extend 31) ((_ extract {i} {i}) b))"
  let rec fold : List String → String
    | [] => "#x00000000"
    | [x] => x
    | x :: rest => s!"(bvadd {x} {fold rest})"
  s!"(define-fun popcount32 ((b (_ BitVec 32))) (_ BitVec 32) {fold bits})"

/-- The `QF_BV` preamble shared by every emitted obligation: the logic
declaration, the three free board-mask constants, and `popcount32`. -/
def smtPreamble : String :=
  "(set-logic QF_BV)\n" ++
  "(declare-const blackMen (_ BitVec 32))\n" ++
  "(declare-const whiteMen (_ BitVec 32))\n" ++
  "(declare-const kings (_ BitVec 32))\n" ++
  popcount32DefineFun ++ "\n"

/-- `BitboardExpr` compiled to an SMT-LIB2 `QF_BV` Boolean term. Structural
recursion on `BitboardExpr` mirrors `BitboardExpr.eval` node for node;
`quiesce`'s zero-ply reading matches `eval`'s (`Invariant.lean`'s doc
comment on `BitboardExpr.eval` explains why a faithful multi-ply reading
needs `Transition.lean`'s step relation, unavailable to this closed AST
compiler). -/
partial def BitboardExpr.toSmt : BitboardExpr → String
  | .isEmpty e => s!"(= {e.toSmt} #x00000000)"
  | .isSubset l r => s!"(= (bvand {l.toSmt} (bvnot {r.toSmt})) #x00000000)"
  | .popcountAtMost bound e => s!"(bvule (popcount32 {e.toSmt}) (_ bv{bound} 32))"
  | .adjacent d from_ to => s!"(not (= (bvand {d.toSmtShiftOf from_.toSmt} {to.toSmt}) #x00000000))"
  | .andE l r => s!"(and {l.toSmt} {r.toSmt})"
  | .orE l r => s!"(or {l.toSmt} {r.toSmt})"
  | .notE e => s!"(not {e.toSmt})"
  | .quiesce _fuel e => e.toSmt

/-- `BitboardExpr` compiled to a CUDA `bool`-valued expression, the same
shape `toSmt` mirrors. `__popc` is CUDA's native 32-bit popcount
intrinsic. -/
partial def BitboardExpr.toCuda : BitboardExpr → String
  | .isEmpty e => s!"({e.toCuda} == 0u)"
  | .isSubset l r => s!"(({l.toCuda} & ~{r.toCuda}) == 0u)"
  | .popcountAtMost bound e => s!"(__popc({e.toCuda}) <= {bound})"
  | .adjacent d from_ to => s!"(({d.toCudaShiftOf from_.toCuda} & {to.toCuda}) != 0u)"
  | .andE l r => s!"({l.toCuda} && {r.toCuda})"
  | .orE l r => s!"({l.toCuda} || {r.toCuda})"
  | .notE e => s!"(!{e.toCuda})"
  | .quiesce _fuel e => e.toCuda

/-- A full `QF_BV` refutation query for obligation `name`/`e`: assert the
obligation's own negation and ask for `unsat` (the project's established
Bitwuzla convention, `docs/process.md` Stratum 6: `bitwuzla_unsat`). -/
def BitboardExpr.toSmtObligation (name : String) (e : BitboardExpr) : String :=
  smtPreamble ++
  s!"(define-fun {name} () Bool {e.toSmt})\n" ++
  s!"(assert (not {name}))\n" ++
  "(check-sat)\n"

/-- `BitboardExpr` compiled to a standalone CUDA `__device__` boolean
function over the three raw masks. -/
def BitboardExpr.toCudaDeviceFn (name : String) (e : BitboardExpr) : String :=
  s!"__device__ __forceinline__ bool {name}(uint32_t blackMen, uint32_t whiteMen, uint32_t kings) \{\n" ++
  s!"  return {e.toCuda};\n" ++
  "}\n"

/-!
## A concrete compiled obligation

`validStateObligation` restates `ValidState`'s disjoint-occupancy and
promotion-rank clauses (`State.lean`) as a `BitboardExpr`: the one AST this
file compiles three ways, demonstrated below by two `decide`-checked
differential examples against `BitboardExpr.eval` and by the generated
CUDA/SMT-LIB2 text `regenerate` writes together.
-/

/-- `blackMen ∩ whiteMen = ∅ ∧ (blackMen \ kings) ∩ blackPromotionRank = ∅ ∧
(whiteMen \ kings) ∩ whitePromotionRank = ∅` -- `ValidState`'s first,
fourth, and fifth clauses, restated as a `BitboardExpr`. -/
def validStateObligation : BitboardExpr :=
  .andE
    (.isEmpty (.and .blackMask .whiteMask))
    (.andE
      (.isEmpty (.and (.and .blackMask (.not .kingsMask)) (.const blackPromotionRank)))
      (.isEmpty (.and (.and .whiteMask (.not .kingsMask)) (.const whitePromotionRank))))

/-- A lone Black man at square `9`, lone White man at `14`: satisfies every
clause `validStateObligation` states. -/
def codegenValidTestBoard : BoardState :=
  { blackMen := squareBit 9, whiteMen := squareBit 14, kings := 0#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

/-- Differential pin: `validStateObligation.eval` agrees with direct
inspection on a structurally valid board. -/
example : validStateObligation.eval codegenValidTestBoard = true := by decide

/-- A Black man and a White man sharing square `9`: violates the
disjoint-occupancy clause. -/
def codegenOverlapTestBoard : BoardState :=
  { blackMen := squareBit 9, whiteMen := squareBit 9, kings := 0#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

/-- Differential pin: `validStateObligation.eval` catches the
disjoint-occupancy violation. -/
example : validStateObligation.eval codegenOverlapTestBoard = false := by decide

/-- An unpromoted Black man sitting on Black's own promotion rank (square
`28`): violates the promotion-rank clause even with disjoint occupancy. -/
def codegenPromotionRankTestBoard : BoardState :=
  { blackMen := squareBit 28, whiteMen := 0#32, kings := 0#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

/-- Differential pin: `validStateObligation.eval` catches the
promotion-rank violation. -/
example : validStateObligation.eval codegenPromotionRankTestBoard = false := by decide

/-- Escape a Lean `String` for embedding as a single C string-literal body
(`\\`, `"`, and newline are the only bytes `generatedHeader` below can ever
produce inside an SMT-LIB2 obligation). -/
def cEscape (s : String) : String :=
  s.foldl (fun acc c =>
    match c with
    | '\n' => acc ++ "\\n"
    | '"' => acc ++ "\\\""
    | '\\' => acc ++ "\\\\"
    | _ => acc.push c) ""

/-- The deterministic `cpp/generated/checkers_ir.cuh` text: the raw mask
constants, `validStateObligation` compiled to a CUDA `__device__` function,
and the same `validStateObligation` compiled to an embedded SMT-LIB2
`QF_BV` obligation string -- one codegen pass over one AST emits both the
CUDA kernel and its SMT obligation together, never the kernel alone. -/
def generatedHeader : String :=
  "// GENERATED FILE -- do not hand-edit.\n" ++
  "// Produced deterministically by `lean/CheckersCore/Codegen.lean`'s\n" ++
  "// `regenerate` from `CheckersCore.State`/`Transition`/`Invariant`.\n" ++
  "// `scripts/gate.sh`'s `ir_hash_lock` check pins the committed SHA-256\n" ++
  "// (`checkers_ir.sha256`) against this exact byte sequence.\n" ++
  "#pragma once\n" ++
  "#include <cstdint>\n" ++
  "\n" ++
  s!"#define CHECKERS_BLACK_PROMOTION_RANK 0x{bv32Hex blackPromotionRank}u\n" ++
  s!"#define CHECKERS_WHITE_PROMOTION_RANK 0x{bv32Hex whitePromotionRank}u\n" ++
  s!"#define CHECKERS_EVEN_ROW_MASK 0x{bv32Hex evenRowMask}u\n" ++
  s!"#define CHECKERS_ODD_ROW_MASK 0x{bv32Hex oddRowMask}u\n" ++
  s!"#define CHECKERS_COL0_MASK 0x{bv32Hex col0Mask}u\n" ++
  s!"#define CHECKERS_COL3_MASK 0x{bv32Hex col3Mask}u\n" ++
  "\n" ++
  BitboardExpr.toCudaDeviceFn "checkers_valid_state_obligation" validStateObligation ++
  "\n" ++
  "// The same `validStateObligation` AST compiled to an SMT-LIB2 QF_BV\n" ++
  "// refutation query (one codegen-emitter emits the CUDA kernel above\n" ++
  "// and this SMT obligation together, never the kernel alone):\n" ++
  "static const char *const kCheckersIrSmtObligation =\n" ++
  "    \"" ++ cEscape (BitboardExpr.toSmtObligation "valid_state_obligation" validStateObligation) ++ "\";\n"

/-- Repo-root-relative path to the generated header, resolved from `lean/`
-- `lake build`'s working directory per `scripts/gate.sh`'s
`run_lake_build`, and the conventional directory `lake build` runs from for
this package. -/
def cuhPath : System.FilePath := "../cpp/generated/checkers_ir.cuh"

/-- Repo-root-relative path to the hash-pin file, alongside `cuhPath`. -/
def shaPath : System.FilePath := "../cpp/generated/checkers_ir.sha256"

/-- Regenerate the hash-pinned IR artifact: write the deterministic header,
then shell out to the standard `sha256sum` coreutil (present in every build
environment, `nix/gate.nix`) to stamp the hash file from the actual bytes
just written -- the committed `.sha256` is never hand-computed, so it
cannot drift from the artifact it locks. -/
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
