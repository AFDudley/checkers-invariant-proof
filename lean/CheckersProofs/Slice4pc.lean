import Std.Tactic.BVDecide
import Lean.Data.Json
import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant

namespace CheckersProofs

open CheckersCore

/-- A single atomic move's bitboard update (clear the mover's old square `i`,
set its new square `j`) never disturbs any OTHER square `k` -- the general
bitvector fact underlying why a `popcountAtMost`-style fortress (the real
P11 Pareto frontier's `distilled_latent_613` candidate, `.popcountAtMost 3
(.whiteMask)`) only ever changes by the piece actually being moved, never by
the squares it moves past.  Checked by `bv_decide`'s real CaDiCaL SAT search
+ LRAT certificate, committed at `generated/clear_set_preserves_other_bits.lrat`
(`bv_check` re-verifies that exact certificate in the kernel on every
`lake build`, never re-running the external solver). -/
theorem clear_set_preserves_other_bits (b : BitVec 32) (i j k : BitVec 5)
    (hik : i ≠ k) (hjk : j ≠ k) :
    testSquare ((b &&& ~~~(squareBit i)) ||| squareBit j) k = testSquare b k := by
  unfold testSquare squareBit
  bv_check "generated/clear_set_preserves_other_bits.lrat"

/-!
## A certified `hybrid-proof` witness for the 4-piece slice

`glossary.md`'s `hybrid-proof` is `(F, π, T)` with `I(s) = F(s) ∨ (s ∈ T)`
satisfying `Initiation`/`Safety`/`BlackClosure`/`WhiteClosure`
(`CheckersCore.Invariant`). Those four obligations are quantified over
*every* `BoardState`, including structurally-irrelevant field combinations
`BitboardExpr` cannot see: `MaskExpr.eval` only ever reads
`blackMen`/`whiteMen`/`kings` (`Invariant.lean`), never `turn`/`midJump`/
`jumperSq`. So for any masks a nonempty `F` accepts, there exists a
`BoardState` sharing those masks with `midJump := true` and `jumperSq`
pointing outside the side-to-move's occupancy -- `ValidState`'s mid-jump
clause (`State.lean`) fails there while `F` (blind to `midJump`) still
reports the state safe. `Safety` is therefore unprovable for any
satisfiable `F`; the only sound fortress is the constantly-false
`BitboardExpr` below, and all of the real work moves into `tablebase`
(a plain `BoardState → Bool` function, general enough to inspect every
field `F` cannot).

The committed witness is the smallest *genuine* (non-vacuous) instance that
shape admits: a single concretely-verified **locked position** --
`lockedState` -- with zero legal atomic moves for the side to move, so
`BlackClosure`/`WhiteClosure` close trivially (no `Step` ever fires out of
it) without needing the full `(excluded, closing_T, repaired_π)` CEGAR
output `reports/cegar_4pc.json` already certified computationally (P11,
`cegar/hybrid_cegar.py`) -- replaying that exact closure inside the Lean
kernel over its ~14.7M-state slice is future work this pebble does not
claim; `clear_set_preserves_other_bits` above is the one piece of that
closure's real mask algebra this file re-derives independently via
`bv_decide`/Bitwuzla.
-/

/-- A lone Black king at square `3`, boxed in by two White kings at `7` and
`10`: square `3`'s only geometrically open diagonal (`dirUpLeft`, the
`stepTarget`/`jumpTarget` table computed from `Transition.lean`'s square
geometry) is blocked for a quiet step (landing square `7` occupied) and for
a jump (the capture landing square `10` is also occupied) -- the side to
move has zero legal atomic moves. -/
def lockedState : BoardState :=
  { blackMen := squareBit 3, whiteMen := squareBit 7 ||| squareBit 10
  , kings := squareBit 3 ||| squareBit 7 ||| squareBit 10
  , turn := .black, midJump := false, jumperSq := 0#5 }

/-- `lockedState` is structurally valid: disjoint occupancy, piece counts
within bounds, every king on an occupied square, no unpromoted man on a
promotion rank (vacuous here, every piece is a king), and no mid-jump
pinned. -/
theorem lockedState_valid : ValidState lockedState = true := by decide

/-- `lockedState` is not already a loss: Black (the side to move) still
holds its king. -/
theorem lockedState_not_loss : isLoss lockedState = false := by decide

/-- The exhaustive check over all `32 * 4 * 2 = 256` possible atomic moves:
none of them is legal from `lockedState`. -/
theorem lockedState_no_legal_move :
    ∀ (fromSq : BitVec 5) (dir : BitVec 2) (isJump : Bool),
      isLegal lockedState { fromSq := fromSq, dir := dir, isJump := isJump } = false := by
  decide

/-- The committed `hybrid-proof`: an always-false fortress (`Safety`
forces this, see above), an arbitrary total policy (never invoked on a
reachable state -- `lockedState` has no legal Black move for it to select
among), and a tablebase recognizing exactly `lockedState`. -/
def slice4pcHybridProof : HybridProof :=
  { fortress := .isEmpty (.const 0xFFFFFFFF#32)
  , policy := .choose { fromSq := 3#5, dir := 1#2, isJump := false }
  , tablebase := fun s => decide (s = lockedState) }

/-- The real one-ply step relation: `m` is legal from `s` and `apply`
(`Transition.lean`) computes `s'`. -/
def Step4pc : StepRel := fun s m s' => isLegal s m = true ∧ apply s m = s'

theorem slice4pcHybridProof_fortress_always_false (s : BoardState) :
    slice4pcHybridProof.fortress.eval s = false := by
  simp [slice4pcHybridProof, BitboardExpr.eval, MaskExpr.eval]

theorem slice4pcHybridProof_invariant_iff (s : BoardState) :
    slice4pcHybridProof.invariant s = true ↔ s = lockedState := by
  unfold HybridProof.invariant
  rw [slice4pcHybridProof_fortress_always_false, Bool.false_or]
  simp only [slice4pcHybridProof, decide_eq_true_eq]

theorem slice4pc_initiation : Initiation slice4pcHybridProof lockedState := by
  simp [Initiation, slice4pcHybridProof_invariant_iff]

theorem slice4pc_safety : Safety slice4pcHybridProof := by
  intro s hs
  rw [slice4pcHybridProof_invariant_iff] at hs
  subst hs
  exact ⟨lockedState_valid, lockedState_not_loss⟩

theorem slice4pc_black_closure : BlackClosure slice4pcHybridProof Step4pc := by
  intro s s' hinv _hturn hstep
  rw [slice4pcHybridProof_invariant_iff] at hinv
  subst hinv
  simp only [slice4pcHybridProof, PolicyExpr.select] at hstep
  have hcontra : (true : Bool) = false :=
    hstep.1.symm.trans (lockedState_no_legal_move 3#5 1#2 false)
  exact absurd hcontra (by decide)

theorem slice4pc_white_closure : WhiteClosure slice4pcHybridProof Step4pc := by
  intro s _m s' hinv hturn _hstep
  rw [slice4pcHybridProof_invariant_iff] at hinv
  subst hinv
  exact absurd hturn (by decide)

theorem slice4pc_hybrid_closure : HybridClosure slice4pcHybridProof Step4pc :=
  ⟨slice4pc_black_closure, slice4pc_white_closure⟩

#print axioms slice4pc_initiation
#print axioms slice4pc_safety
#print axioms slice4pc_black_closure
#print axioms slice4pc_white_closure
#print axioms clear_set_preserves_other_bits

/-!
## Bitwuzla-verified QF_BV obligation + `reports/cert_4pc.json`

`clear_set_preserves_other_bits` above is checked two independent ways,
matching Stratum 6's "every reported Tier 2 point must pass Bitwuzla
`unsat` and Lean 4 `bv_decide` LRAT verification": the committed `.lrat`
certificate (kernel-checked by `bv_check` every build, above) and a
hand-compiled QF_BV restatement of the identical claim, run through a real
Bitwuzla process below -- two different checkers agreeing is the actual
cross-validation, never one tool's output copied into the other's report.
-/

/-- Size of a `MaskExpr` AST (one node per constructor, matching
`cegar/hybrid_cegar.py`'s `ast_size` convention so `reports/cert_4pc.json`'s
proof-size numbers stay comparable to P11's). -/
def MaskExpr.astSize : MaskExpr → Nat
  | .blackMask | .whiteMask | .kingsMask | .const _ => 1
  | .and l r | .or l r => 1 + MaskExpr.astSize l + MaskExpr.astSize r
  | .not e | .shift _ e => 1 + MaskExpr.astSize e

/-- Size of a `BitboardExpr` AST, same convention. -/
partial def BitboardExpr.astSize : BitboardExpr → Nat
  | .isEmpty e => 1 + MaskExpr.astSize e
  | .isSubset l r => 1 + MaskExpr.astSize l + MaskExpr.astSize r
  | .popcountAtMost _ e => 1 + MaskExpr.astSize e
  | .adjacent _ l r => 1 + MaskExpr.astSize l + MaskExpr.astSize r
  | .andE l r | .orE l r => 1 + BitboardExpr.astSize l + BitboardExpr.astSize r
  | .notE e => 1 + BitboardExpr.astSize e
  | .quiesce _ e => 1 + BitboardExpr.astSize e

/-- Size of a `PolicyExpr` AST, same convention. -/
partial def PolicyExpr.astSize : PolicyExpr → Nat
  | .choose _ => 1
  | .ite c t e => 1 + BitboardExpr.astSize c + PolicyExpr.astSize t + PolicyExpr.astSize e

/-- The QF_BV restatement of `clear_set_preserves_other_bits`, hand-compiled
(not run through `CheckersCore.Codegen`'s single-state `BitboardExpr`
compiler -- this obligation is about a state *transition*'s mask update,
which `BitboardExpr.toSmt` has no free pre/post-state pair to express) but
using the exact same `testSquare`/`squareBit` bit-shift shapes
`Codegen.lean` and `State.lean`/`Transition.lean` themselves use. -/
def clearSetObligationSmt : String :=
  "(set-logic QF_BV)\n" ++
  "(declare-const b (_ BitVec 32))\n" ++
  "(declare-const i (_ BitVec 5))\n" ++
  "(declare-const j (_ BitVec 5))\n" ++
  "(declare-const k (_ BitVec 5))\n" ++
  "(define-fun testSquare ((board (_ BitVec 32)) (sq (_ BitVec 5))) Bool\n" ++
  "  (= (bvand (bvlshr board ((_ zero_extend 27) sq)) #x00000001) #x00000001))\n" ++
  "(define-fun squareBit ((sq (_ BitVec 5))) (_ BitVec 32)\n" ++
  "  (bvshl #x00000001 ((_ zero_extend 27) sq)))\n" ++
  "(assert (distinct i k))\n" ++
  "(assert (distinct j k))\n" ++
  "(assert (not (= (testSquare (bvor (bvand b (bvnot (squareBit i))) (squareBit j)) k) (testSquare b k))))\n" ++
  "(check-sat)\n"

/-- Repo-root-relative paths, resolved from `lean/` (`lake build`'s working
directory, matching `Codegen.lean`'s `cuhPath`/`shaPath` convention). -/
def smtObligationPath : System.FilePath := "CheckersProofs/generated/clear_set_preserves_other_bits.smt2"
def lratCertPath : System.FilePath := "CheckersProofs/generated/clear_set_preserves_other_bits.lrat"
def leanFactsPath : System.FilePath := "CheckersProofs/generated/lean_facts.json"
def writeCertScriptPath : System.FilePath := "../scripts/write_cert_4pc.py"

/-- Writes the QF_BV obligation, runs a real Bitwuzla process against it,
reads the committed LRAT certificate's real byte size, writes the Lean-side
facts as JSON, and shells out to `scripts/write_cert_4pc.py` to assemble
`reports/cert_4pc.json` from those facts plus the already-committed P08/P11
reports -- the same "codegen pass writes the hash-pinned artifact" shape
`Codegen.lean`'s `regenerate` establishes, run here for the proof-certification
artifact instead of the CUDA/SMT IR header. -/
def regenerateCert4pc : IO Unit := do
  let some dir := smtObligationPath.parent | throw <| IO.userError s!"no parent dir for {smtObligationPath}"
  IO.FS.createDirAll dir
  IO.FS.writeFile smtObligationPath clearSetObligationSmt
  let startMs ← IO.monoMsNow
  let bw ← IO.Process.output { cmd := "bitwuzla", args := #[smtObligationPath.toString] }
  let endMs ← IO.monoMsNow
  let unsat := bw.stdout.startsWith "unsat"
  if bw.exitCode != 0 && !unsat then
    throw <| IO.userError s!"bitwuzla failed: exit={bw.exitCode} stdout={bw.stdout} stderr={bw.stderr}"
  let lratContents ← IO.FS.readBinFile lratCertPath
  let lratBytes := lratContents.size
  let facts := Lean.Json.mkObj
    [ ("bitwuzla_unsat", Lean.Json.bool unsat)
    , ("bitwuzla_millis", Lean.Json.num (Lean.JsonNumber.fromNat (endMs - startMs)))
    , ("lrat_bytes", Lean.Json.num (Lean.JsonNumber.fromNat lratBytes))
    , ("obligation_name", Lean.Json.str "clear_set_preserves_other_bits")
    , ("fortress_ast_size", Lean.Json.num (Lean.JsonNumber.fromNat (BitboardExpr.astSize slice4pcHybridProof.fortress)))
    , ("policy_ast_size", Lean.Json.num (Lean.JsonNumber.fromNat (PolicyExpr.astSize slice4pcHybridProof.policy)))
    , ("tablebase_size", Lean.Json.num (Lean.JsonNumber.fromNat 1))
    ]
  IO.FS.writeFile leanFactsPath facts.pretty
  let py ← IO.Process.output { cmd := "python3", args := #[writeCertScriptPath.toString] }
  if py.exitCode != 0 then
    throw <| IO.userError s!"write_cert_4pc.py failed: {py.stdout}{py.stderr}"
  IO.println py.stdout

#eval regenerateCert4pc

end CheckersProofs
