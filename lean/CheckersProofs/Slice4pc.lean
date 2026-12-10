import Std.Tactic.BVDecide
import Lean.Data.Json
import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant
import CheckersCore.Theorems
import CheckersProofs.Full4pcCore
import CheckersProofs.SingleRoot10

namespace CheckersProofs

open CheckersCore

/-!
# Non-vacuous 4-piece-slice `HybridProof` witness (`CheckersProofs.Slice4pc`)

Replaces the retired vacuous `F = False` / `lockedState` witness (now rejected
by construction by `CheckersCore.Invariant.BlackClosure`'s witnessed-move
requirement) with a genuine, non-vacuous pure-`BitboardExpr` fortress
(`tablebase := []`) covering the double-corner `2_kings_v_1_king`
endgame family (`blackMen` has one king on `{0, 4}` and one king on `{27, 31}`,
`whiteMen` has at most one king anywhere disjoint on the board).

All four obligations (`Initiation`, `Safety`, `BlackClosure`, `WhiteClosure`)
and `rim_uncapturable` are verified with zero `sorry` and zero `sorryAx`.
-/

/-- Double-corner A (`sq 0` and `sq 4`), both on the outer rim. -/
def dcA : BitVec 32 := squareBit 0 ||| squareBit 4

/-- Double-corner B (`sq 27` and `sq 31`), both on the outer rim. -/
def dcB : BitVec 32 := squareBit 27 ||| squareBit 31

/-- Both double corners combined (`{0, 4, 27, 31}`). -/
def dcBoth : BitVec 32 := dcA ||| dcB

/-- Landing squares reached by capturing a lone White king from `dcBoth`:
`0→5→9`, `4→8→13`, `27→23→18`, `31→26→22`. -/
def jumpLandings : BitVec 32 :=
  squareBit 9 ||| squareBit 13 ||| squareBit 18 ||| squareBit 22

/-- All squares a Black king may occupy in the active or post-capture won
states (`{0, 4, 9, 13, 18, 22, 27, 31}`). -/
def allSafeSquares : BitVec 32 := dcBoth ||| jumpLandings

/-- Active `2K vs ≤1K` double-corner fortress predicate (pure `BitboardExpr`). -/
def activeFortress : BitboardExpr :=
  .andE (.notE .isMidJump)
    (.andE (.popcountAtMost 1#6 .whiteMask)
      (.andE (.isSubset .whiteMask .kingsMask)
        (.andE (.isSubset .blackMask .kingsMask)
          (.andE (.isSubset .blackMask (.const dcBoth))
            (.andE (.popcountAtMost 2#6 .blackMask)
              (.andE (.notE (.isEmpty (.and .blackMask (.const dcA))))
                (.notE (.isEmpty (.and .blackMask (.const dcB))))))))))

/-- Post-capture won endgame predicate (`whiteMen = 0`, at least one double
corner still holds a lone Black king that can shuttle freely). -/
def wonFortress : BitboardExpr :=
  .andE (.notE .isMidJump)
    (.andE (.isEmpty .whiteMask)
      (.andE (.isSubset .blackMask .kingsMask)
        (.andE (.isSubset .blackMask (.const allSafeSquares))
          (.andE (.popcountAtMost 2#6 .blackMask)
            (.andE (.popcountAtMost 1#6 (.and .blackMask (.const dcA)))
              (.andE (.popcountAtMost 1#6 (.and .blackMask (.const dcB)))
                (.orE (.notE (.isEmpty (.and .blackMask (.const dcA))))
                  (.notE (.isEmpty (.and .blackMask (.const dcB)))))))))))

/-- Full non-vacuous `BitboardExpr` fortress `F = activeFortress ∨ wonFortress`. -/
def slice4pcFortress : BitboardExpr :=
  .orE activeFortress wonFortress

/-- Helper predicate: `sq` is occupied in `mask`. -/
def hasSq (mask : MaskExpr) (sq : BitVec 5) : BitboardExpr :=
  .notE (.isEmpty (.and mask (.const (squareBit sq))))

/-- Helper predicate: `sq` is empty on the board. -/
def sqEmpty (sq : BitVec 5) : BitboardExpr :=
  .isEmpty (.and (.or .blackMask .whiteMask) (.const (squareBit sq)))

/-- Skolem `PolicyExpr` for `slice4pcFortress`: takes any mandatory capture of
White's lone king first, otherwise shuttles whichever double-corner king has an
empty partner square. -/
def slice4pcPolicy : PolicyExpr :=
  .ite (.andE (hasSq .blackMask 0) (.andE (hasSq .whiteMask 5) (sqEmpty 9)))
    (.choose { fromSq := 0#5, dir := dirUpRight, isJump := true })
  (.ite (.andE (hasSq .blackMask 4) (.andE (hasSq .whiteMask 8) (sqEmpty 13)))
    (.choose { fromSq := 4#5, dir := dirUpRight, isJump := true })
  (.ite (.andE (hasSq .blackMask 27) (.andE (hasSq .whiteMask 23) (sqEmpty 18)))
    (.choose { fromSq := 27#5, dir := dirDownLeft, isJump := true })
  (.ite (.andE (hasSq .blackMask 31) (.andE (hasSq .whiteMask 26) (sqEmpty 22)))
    (.choose { fromSq := 31#5, dir := dirDownLeft, isJump := true })
  (.ite (.andE (hasSq .blackMask 0) (sqEmpty 4))
    (.choose { fromSq := 0#5, dir := dirUpLeft, isJump := false })
  (.ite (.andE (hasSq .blackMask 4) (sqEmpty 0))
    (.choose { fromSq := 4#5, dir := dirDownRight, isJump := false })
  (.ite (.andE (hasSq .blackMask 27) (sqEmpty 31))
    (.choose { fromSq := 27#5, dir := dirUpLeft, isJump := false })
    (.choose { fromSq := 31#5, dir := dirDownRight, isJump := false })))))))

/-- Pure-fortress `HybridProof` witness (`tablebase = ∅`): all drawing
structure lives in the closed `BitboardExpr` / `PolicyExpr` pair. -/
def slice4pcHybridProof : HybridProof :=
  { fortress := slice4pcFortress
  , policy := slice4pcPolicy
  , tablebase := []
  , tablebasePolicy := [] }

/-- Concrete `2_kings_v_1_king` root position inside `slice4pcFortress`:
Black kings at `0` and `27`, White king at `14`, Black to move. -/
def slice4pcStartState : BoardState :=
  { blackMen := squareBit 0 ||| squareBit 27
  , whiteMen := squareBit 14
  , kings := squareBit 0 ||| squareBit 27 ||| squareBit 14
  , turn := .black, midJump := false, jumperSq := 0#5 }

/-- The real one-ply step relation from `CheckersCore.Transition`. -/
def Step4pc : StepRel := fun s m s' => isLegal s m = true ∧ apply s m = s'

/-- Outer-rim uncapturability: no legal jump geometry anywhere on the 32-square
board ever has its captured middle square inside `dcBoth = {0, 4, 27, 31}`. -/
theorem rim_uncapturable :
    ∀ (d : BitVec 2) (sq : BitVec 5),
      (match jumpTarget d sq with
       | none => true
       | some (mid, _) => !testSquare dcBoth mid) = true := by
  decide

/-!
## Bitvector characterization helpers
-/

private theorem testSquare_eq_getLsbD (b : BitVec 32) (sq : BitVec 5) :
    testSquare b sq = b.getLsbD sq.toNat := by
  unfold testSquare
  cases hbit : b.getLsbD sq.toNat
  · simp only [beq_eq_false_iff_ne]
    intro heq
    have h0 : ((b >>> sq.toNat) &&& 1#32).getLsbD 0 = (1#32).getLsbD 0 := by rw [heq]
    simp [hbit] at h0
  · simp only [beq_iff_eq]
    apply BitVec.eq_of_getLsbD_eq
    intro j _
    cases j with
    | zero => simp [hbit]
    | succ k => simp

private theorem mem_allSquares (sq : BitVec 5) : sq ∈ allSquares := by
  unfold allSquares
  refine List.mem_map.mpr ⟨sq.toNat, List.mem_range.mpr sq.isLt, ?_⟩
  simp

private theorem popcount32_eq_zero_iff (b : BitVec 32) :
    popcount32 b = 0 ↔ b = 0#32 := by
  constructor
  · intro h
    apply BitVec.eq_of_getLsbD_eq
    intro i hlt
    simp only [BitVec.getLsbD_zero]
    have hmod : (BitVec.ofNat 5 i).toNat = i := by
      simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
    cases hts : testSquare b (BitVec.ofNat 5 i)
    · rw [testSquare_eq_getLsbD, hmod] at hts
      exact hts
    · have hclear := popcount32_clear b (BitVec.ofNat 5 i) hts
      omega
  · intro h; subst h; decide

private theorem exists_set_bit_of_ne_zero (b : BitVec 32) (hne : b ≠ 0#32) :
    ∃ sq : BitVec 5, testSquare b sq = true := by
  match hfind : allSquares.find? (testSquare b) with
  | some sq =>
    exact ⟨sq, List.find?_some hfind⟩
  | none =>
    exfalso
    have hnone : ∀ sq ∈ allSquares, testSquare b sq = false := by
      intro sq hmem
      have h := List.find?_eq_none.mp hfind sq hmem
      cases hv : testSquare b sq
      · rfl
      · exact absurd hv h
    apply hne
    apply BitVec.eq_of_getLsbD_eq
    intro i hlt
    simp only [BitVec.getLsbD_zero]
    have hmod : (BitVec.ofNat 5 i).toNat = i := by
      simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt]
    have hf := hnone (BitVec.ofNat 5 i) (mem_allSquares _)
    rw [testSquare_eq_getLsbD, hmod] at hf
    exact hf

private theorem popcount32_le_one_cases (b : BitVec 32) (h : popcount32 b ≤ 1) :
    b = 0#32 ∨ ∃ sq : BitVec 5, b = squareBit sq := by
  by_cases hb : b = 0#32
  · exact Or.inl hb
  · obtain ⟨sq, hsq⟩ := exists_set_bit_of_ne_zero b hb
    have hclear := popcount32_clear b sq hsq
    have hrem0 : popcount32 (b &&& ~~~(squareBit sq)) = 0 := by omega
    have hrem : b &&& ~~~(squareBit sq) = 0#32 := (popcount32_eq_zero_iff _).mp hrem0
    have hdecomp : b = (b &&& ~~~(squareBit sq)) ||| (b &&& squareBit sq) := by
      generalize hsb : squareBit sq = sb; bv_decide
    rw [hrem, and_squareBit_eq, hsq] at hdecomp
    simp only [ite_true] at hdecomp
    right
    refine ⟨sq, ?_⟩
    simpa using hdecomp

/-- Exact 4 possible `blackMen` masks satisfying `activeFortress`. -/
private def activeBlackMasks : List (BitVec 32) :=
  [ squareBit 0 ||| squareBit 27
  , squareBit 0 ||| squareBit 31
  , squareBit 4 ||| squareBit 27
  , squareBit 4 ||| squareBit 31 ]

private theorem sq_mem_dcA_of_subset (sq : BitVec 5)
    (h : (squareBit sq &&& ~~~dcA) = 0#32) : sq = 0#5 ∨ sq = 4#5 := by
  revert sq h; decide

private theorem sq_mem_dcB_of_subset (sq : BitVec 5)
    (h : (squareBit sq &&& ~~~dcB) = 0#32) : sq = 27#5 ∨ sq = 31#5 := by
  revert sq h; decide

private theorem testSquare_dcA_cases (sq : BitVec 5)
    (h : testSquare dcA sq = true) : sq = 0#5 ∨ sq = 4#5 := by
  revert sq h; decide

private theorem testSquare_dcB_cases (sq : BitVec 5)
    (h : testSquare dcB sq = true) : sq = 27#5 ∨ sq = 31#5 := by
  revert sq h; decide

private theorem testSquare_and_left (a b : BitVec 32) (sq : BitVec 5)
    (h : testSquare (a &&& b) sq = true) : testSquare a sq = true := by
  rw [testSquare_eq_getLsbD] at h ⊢
  rw [BitVec.getLsbD_and, Bool.and_eq_true] at h
  exact h.1

private theorem testSquare_and_right (a b : BitVec 32) (sq : BitVec 5)
    (h : testSquare (a &&& b) sq = true) : testSquare b sq = true := by
  rw [testSquare_eq_getLsbD] at h ⊢
  rw [BitVec.getLsbD_and, Bool.and_eq_true] at h
  exact h.2

private theorem activeBlackMasks_complete (bm : BitVec 32)
    (hsub : (bm &&& ~~~dcBoth) = 0#32)
    (hpop : popcount32 bm ≤ 2)
    (ha : bm &&& dcA ≠ 0#32)
    (hb : bm &&& dcB ≠ 0#32) :
    bm ∈ activeBlackMasks := by
  have hdisj : (bm &&& dcA) &&& (bm &&& dcB) = 0#32 := by
    unfold dcA dcB squareBit; bv_decide
  have hor : (bm &&& dcA) ||| (bm &&& dcB) = bm := by
    have hsub' : (bm &&& ~~~(dcA ||| dcB)) = 0#32 := hsub
    bv_decide
  have hsum : popcount32 bm = popcount32 (bm &&& dcA) + popcount32 (bm &&& dcB) := by
    have hpd := popcount32_or_disjoint (bm &&& dcA) (bm &&& dcB) hdisj
    rw [hor] at hpd
    exact hpd
  have hpa_pos : popcount32 (bm &&& dcA) ≥ 1 := by
    cases h0 : popcount32 (bm &&& dcA)
    · exact absurd ((popcount32_eq_zero_iff _).mp h0) ha
    · omega
  have hpb_pos : popcount32 (bm &&& dcB) ≥ 1 := by
    cases h0 : popcount32 (bm &&& dcB)
    · exact absurd ((popcount32_eq_zero_iff _).mp h0) hb
    · omega
  have hpa_le : popcount32 (bm &&& dcA) ≤ 1 := by omega
  have hpb_le : popcount32 (bm &&& dcB) ≤ 1 := by omega
  have ha_cases : bm &&& dcA = squareBit 0 ∨ bm &&& dcA = squareBit 4 := by
    rcases popcount32_le_one_cases (bm &&& dcA) hpa_le with h0 | ⟨sq, hsq⟩
    · exact absurd h0 ha
    · have hsubA : (squareBit sq &&& ~~~dcA) = 0#32 := by
        rw [← hsq]; generalize hx : bm = x; generalize ha' : dcA = m; bv_decide
      rcases sq_mem_dcA_of_subset sq hsubA with rfl | rfl
      · exact Or.inl hsq
      · exact Or.inr hsq
  have hb_cases : bm &&& dcB = squareBit 27 ∨ bm &&& dcB = squareBit 31 := by
    rcases popcount32_le_one_cases (bm &&& dcB) hpb_le with h0 | ⟨sq, hsq⟩
    · exact absurd h0 hb
    · have hsubB : (squareBit sq &&& ~~~dcB) = 0#32 := by
        rw [← hsq]; generalize hx : bm = x; generalize hb' : dcB = m; bv_decide
      rcases sq_mem_dcB_of_subset sq hsubB with rfl | rfl
      · exact Or.inl hsq
      · exact Or.inr hsq
  rw [← hor]
  rcases ha_cases with ha' | ha' <;> rcases hb_cases with hb' | hb' <;>
    simp [activeBlackMasks, ha', hb']

/-- Exact finite list of valid `blackMen` masks satisfying `wonFortress`. -/
private def safeSqs : List (BitVec 5) := [0#5, 4#5, 9#5, 13#5, 18#5, 22#5, 27#5, 31#5]

private def dcSqs : List (BitVec 5) := [0#5, 4#5, 27#5, 31#5]

private def wonBlackMasks : List (BitVec 32) :=
  let singles := dcSqs.map squareBit
  let pairs := singles.flatMap fun a =>
    safeSqs.filterMap fun s =>
      let m := a ||| squareBit s
      if m == a then none
      else if (m &&& dcA == dcA) || (m &&& dcB == dcB) then none
      else some m
  singles ++ pairs

private theorem mem_safeSqs_of_subset (sq : BitVec 5)
    (h : (squareBit sq &&& ~~~allSafeSquares) = 0#32) : sq ∈ safeSqs := by
  revert sq h; decide

private def pairMemCheck : Bool :=
  dcSqs.all fun a =>
    safeSqs.all fun b =>
      let m := squareBit a ||| squareBit b
      if (a != b) && (m &&& dcA != dcA) && (m &&& dcB != dcB) then
        wonBlackMasks.contains m
      else true

private theorem pairMemCheck_true : pairMemCheck = true := by decide

private theorem pair_mem_wonBlackMasks (sq1 sq2 : BitVec 5)
    (h1 : sq1 ∈ dcSqs) (h2 : sq2 ∈ safeSqs)
    (hne : sq1 ≠ sq2)
    (hna : (squareBit sq1 ||| squareBit sq2) &&& dcA ≠ dcA)
    (hnb : (squareBit sq1 ||| squareBit sq2) &&& dcB ≠ dcB) :
    (squareBit sq1 ||| squareBit sq2) ∈ wonBlackMasks := by
  have hall := List.all_eq_true.mp pairMemCheck_true sq1 h1
  have hb := List.all_eq_true.mp hall sq2 h2
  have hcond : ((sq1 != sq2) && ((squareBit sq1 ||| squareBit sq2) &&& dcA != dcA) &&
      ((squareBit sq1 ||| squareBit sq2) &&& dcB != dcB)) = true := by
    simp [bne_iff_ne, hne, hna, hnb]
  simp only [hcond, ↓reduceIte] at hb
  exact List.contains_iff_mem.mp hb

private theorem squareBit_and_self_ne_zero (sq : BitVec 5) :
    squareBit sq &&& squareBit sq ≠ 0#32 := by
  revert sq; decide

private theorem wonBlackMasks_complete (bm : BitVec 32)
    (hsub : (bm &&& ~~~allSafeSquares) = 0#32)
    (hpop : popcount32 bm ≤ 2)
    (ha_le : popcount32 (bm &&& dcA) ≤ 1)
    (hb_le : popcount32 (bm &&& dcB) ≤ 1)
    (hnonempty : bm &&& dcA ≠ 0#32 ∨ bm &&& dcB ≠ 0#32) :
    bm ∈ wonBlackMasks := by
  have h1 : ∃ sq1 : BitVec 5, sq1 ∈ dcSqs ∧ testSquare bm sq1 = true := by
    rcases hnonempty with ha | hb
    · obtain ⟨sq, hsq⟩ := exists_set_bit_of_ne_zero (bm &&& dcA) ha
      have hsq_mem := testSquare_dcA_cases sq (testSquare_and_right bm dcA sq hsq)
      have hbm := testSquare_and_left bm dcA sq hsq
      rcases hsq_mem with rfl | rfl <;> exact ⟨_, by decide, hbm⟩
    · obtain ⟨sq, hsq⟩ := exists_set_bit_of_ne_zero (bm &&& dcB) hb
      have hsq_mem := testSquare_dcB_cases sq (testSquare_and_right bm dcB sq hsq)
      have hbm := testSquare_and_left bm dcB sq hsq
      rcases hsq_mem with rfl | rfl <;> exact ⟨_, by decide, hbm⟩
  obtain ⟨sq1, hsq1_in, hsq1_set⟩ := h1
  have hclear := popcount32_clear bm sq1 hsq1_set
  have hrem_le : popcount32 (bm &&& ~~~(squareBit sq1)) ≤ 1 := by omega
  have hdecomp : bm = (bm &&& ~~~(squareBit sq1)) ||| squareBit sq1 := by
    have hd : bm = (bm &&& ~~~(squareBit sq1)) ||| (bm &&& squareBit sq1) := by
      generalize hsb : squareBit sq1 = sb; bv_decide
    rw [and_squareBit_eq, hsq1_set] at hd
    simpa using hd
  rcases popcount32_le_one_cases (bm &&& ~~~(squareBit sq1)) hrem_le with h0 | ⟨sq2, hsq2⟩
  · have hbm_eq : bm = squareBit sq1 := by
      rw [h0] at hdecomp; simpa using hdecomp
    subst hbm_eq
    unfold wonBlackMasks
    exact List.mem_append_left _ (List.mem_map.mpr ⟨sq1, hsq1_in, rfl⟩)
  · have hbm_eq : bm = squareBit sq1 ||| squareBit sq2 := by
      rw [hsq2] at hdecomp
      have hcomm : squareBit sq2 ||| squareBit sq1 = squareBit sq1 ||| squareBit sq2 :=
        BitVec.or_comm (squareBit sq2) (squareBit sq1)
      exact hdecomp.trans hcomm
    have hsq2_sub : (squareBit sq2 &&& ~~~allSafeSquares) = 0#32 := by
      rw [hbm_eq] at hsub
      generalize h1' : squareBit sq1 = s1 at hsub
      generalize h2' : squareBit sq2 = s2 at hsub ⊢
      generalize ha' : allSafeSquares = m at hsub ⊢
      bv_decide
    have hsq2_in : sq2 ∈ safeSqs := mem_safeSqs_of_subset sq2 hsq2_sub
    have hne_sq : sq1 ≠ sq2 := by
      intro heq; subst heq
      have hzero : (bm &&& ~~~(squareBit sq1)) &&& squareBit sq1 = 0#32 := by
        generalize hsb : squareBit sq1 = sb; bv_decide
      rw [hsq2] at hzero
      exact squareBit_and_self_ne_zero sq1 hzero
    have hnot_dcA : (squareBit sq1 ||| squareBit sq2) &&& dcA ≠ dcA := by
      intro heq; rw [← hbm_eq] at heq; rw [heq] at ha_le
      have h2 : popcount32 dcA = 2 := by decide
      omega
    have hnot_dcB : (squareBit sq1 ||| squareBit sq2) &&& dcB ≠ dcB := by
      intro heq; rw [← hbm_eq] at heq; rw [heq] at hb_le
      have h2 : popcount32 dcB = 2 := by decide
      omega
    rw [hbm_eq]
    exact pair_mem_wonBlackMasks sq1 sq2 hsq1_in hsq2_in hne_sq hnot_dcA hnot_dcB

private theorem closure_kings_eq_occ_of_valid_and_subsets (bm wm kg : BitVec 32)
    (h1 : (kg &&& ~~~(bm ||| wm)) = 0#32)
    (h2 : (bm &&& ~~~kg) = 0#32)
    (h3 : (wm &&& ~~~kg) = 0#32) :
    kg = bm ||| wm := by
  bv_check "generated/closure_kings_eq_occ.lrat"

private theorem canJumpFrom_irrel_jumperSq (bm wm kg : BitVec 32) (t : Side) (mj : Bool)
    (j : BitVec 5) (sq : BitVec 5) :
    canJumpFrom { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := mj, jumperSq := j } sq
      = canJumpFrom { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := mj, jumperSq := 0#5 } sq := by
  rfl

private theorem isLegal_irrel_jumperSq (bm wm kg : BitVec 32) (t : Side) (j : BitVec 5) (m : AtomicMove) :
    isLegal { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := j } m
      = isLegal { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := 0#5 } m := by
  rfl

private theorem testSquare_zero (sq : BitVec 5) : testSquare 0#32 sq = false := by
  revert sq; decide

private theorem apply_irrel_jumperSq (bm wm kg : BitVec 32) (t : Side) (j : BitVec 5) (m : AtomicMove)
    (hl : isLegal { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := 0#5 } m = true) :
    apply { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := j } m
      = apply { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := 0#5 } m := by
  unfold isLegal at hl
  unfold apply
  cases hm : m.isJump
  · simp only [hm, Bool.false_eq_true, ite_false, Bool.and_eq_true] at hl ⊢
    cases hst : stepTarget m.dir m.fromSq
    · simp [hst] at hl
    · rfl
  · simp only [hm, ite_true, Bool.and_eq_true] at hl ⊢
    cases hjt : jumpTarget m.dir m.fromSq with
    | none => simp [hjt] at hl
    | some p =>
      rcases p with ⟨mid, land⟩
      dsimp only
      simp only [BoardState.isKingAt, canJumpFrom, BoardState.opponentOccupancy, BoardState.occupied]
      rfl

private theorem maskEval_irrel_jumperSq (m : MaskExpr) (bm wm kg : BitVec 32) (t : Side) (j : BitVec 5) :
    m.eval { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := j }
      = m.eval { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := 0#5 } := by
  induction m with
  | blackMask => rfl
  | whiteMask => rfl
  | kingsMask => rfl
  | jumperMask => rfl
  | const c => rfl
  | and l r ihl ihr => simp [MaskExpr.eval, ihl, ihr]
  | or l r ihl ihr => simp [MaskExpr.eval, ihl, ihr]
  | not e ih => simp [MaskExpr.eval, ih]
  | shift d e ih => simp [MaskExpr.eval, ih]
  | diagRay d e ih => simp [MaskExpr.eval, ih]

private theorem eval_irrel_jumperSq (e : BitboardExpr) (bm wm kg : BitVec 32) (t : Side) (j : BitVec 5) :
    e.eval { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := j }
      = e.eval { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := 0#5 } := by
  induction e with
  | isEmpty m => simp [BitboardExpr.eval, maskEval_irrel_jumperSq]
  | isSubset l r => simp [BitboardExpr.eval, maskEval_irrel_jumperSq]
  | popcountAtMost b m => simp [BitboardExpr.eval, maskEval_irrel_jumperSq]
  | adjacent d l r => simp [BitboardExpr.eval, maskEval_irrel_jumperSq]
  | popcountOdd m => simp [BitboardExpr.eval, maskEval_irrel_jumperSq]
  | isMidJump => rfl
  | isBlackTurn => rfl
  | andE l r ihl ihr => simp [BitboardExpr.eval, ihl, ihr]
  | orE l r ihl ihr => simp [BitboardExpr.eval, ihl, ihr]
  | notE e ih => simp [BitboardExpr.eval, ih]

private theorem policy_irrel_jumperSq (p : PolicyExpr) (bm wm kg : BitVec 32) (t : Side) (j : BitVec 5) :
    p.select isLegal { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := j }
      = p.select isLegal { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := 0#5 } := by
  have hpred : isLegal { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := j }
             = isLegal { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := false, jumperSq := 0#5 } :=
    funext fun m => isLegal_irrel_jumperSq bm wm kg t j m
  induction p with
  | choose m => rfl
  | ite c tbr ebr iht ihe =>
    simp [PolicyExpr.select, eval_irrel_jumperSq, iht, ihe]
  | firstLegalJump =>
    simp only [PolicyExpr.select, hpred]
  | firstLegalMoveFrom fromMask dir isJump =>
    have hmask := maskEval_irrel_jumperSq fromMask bm wm kg t j
    simp only [PolicyExpr.select, hpred, hmask]
  | orElse primary fallback ihp ihf =>
    simp only [PolicyExpr.select, hpred, ihp, ihf]

/-!
## Exhaustive compiled Boolean closure checks over the characterized fortress
-/

private def activeBlackStepOk (bm wm : BitVec 32) : Bool :=
  if (bm &&& wm) == 0#32 then
    let s : BoardState :=
      { blackMen := bm, whiteMen := wm, kings := bm ||| wm
      , turn := .black, midJump := false, jumperSq := 0#5 }
    let m := slice4pcPolicy.select isLegal s
    isLegal s m && slice4pcFortress.eval (apply s m)
  else true

private def activeBlackZeroCheck : Bool :=
  activeBlackMasks.all fun bm => activeBlackStepOk bm 0#32

private theorem activeBlackZeroCheck_true : activeBlackZeroCheck = true := by decide

private def activeBlackSingleCheck : Bool :=
  activeBlackMasks.all fun bm => allSquares.all fun w => activeBlackStepOk bm (squareBit w)

private theorem activeBlackSingleCheck_true : activeBlackSingleCheck = true := by decide

private def wonBlackStepOk (bm : BitVec 32) : Bool :=
  let s : BoardState :=
    { blackMen := bm, whiteMen := 0#32, kings := bm
    , turn := .black, midJump := false, jumperSq := 0#5 }
  let m := slice4pcPolicy.select isLegal s
  isLegal s m && slice4pcFortress.eval (apply s m)

private def wonBlackCheck : Bool :=
  wonBlackMasks.all wonBlackStepOk

private theorem wonBlackCheck_true : wonBlackCheck = true := by decide

private def activeWhiteStepOk (bm wm : BitVec 32) (fromSq : BitVec 5) (dir : BitVec 2) (isJump : Bool) : Bool :=
  if (bm &&& wm) == 0#32 then
    let s : BoardState :=
      { blackMen := bm, whiteMen := wm, kings := bm ||| wm
      , turn := .white, midJump := false, jumperSq := 0#5 }
    let m : AtomicMove := { fromSq := fromSq, dir := dir, isJump := isJump }
    if isLegal s m then slice4pcFortress.eval (apply s m) else true
  else true

private def allBools : List Bool := [false, true]

private def activeWhiteSingleCheck : Bool :=
  activeBlackMasks.all fun bm =>
    allSquares.all fun w =>
      allDirs.all fun dir =>
        allBools.all fun isJump =>
          activeWhiteStepOk bm (squareBit w) w dir isJump

private theorem activeWhiteSingleCheck_true : activeWhiteSingleCheck = true := by decide

private theorem mem_allDirs (d : BitVec 2) : d ∈ allDirs := by
  revert d; decide

private theorem mem_allBools (b : Bool) : b ∈ allBools := by
  cases b <;> decide

private theorem eq_of_testSquare_squareBit (w f : BitVec 5)
    (h : testSquare (squareBit w) f = true) : f = w := by
  have hall :
      (allSquares.all fun a => allSquares.all fun b =>
        !(testSquare (squareBit a) b) || (b == a)) = true := by
    decide
  have h1 := List.all_eq_true.mp hall w (mem_allSquares w)
  have h2 := List.all_eq_true.mp h1 f (mem_allSquares f)
  simp only [h, Bool.not_true, Bool.false_or, beq_iff_eq] at h2
  exact h2

/-!
## Top-level formal certification theorems (`CHK-004`)
-/

theorem slice4pc_fortress_nonvacuous :
    ∃ s, ValidState s = true ∧ slice4pcHybridProof.fortress.eval s = true :=
  ⟨slice4pcStartState, by decide, by decide⟩

theorem slice4pc_initiation : Initiation slice4pcHybridProof slice4pcStartState := by
  exact ⟨by decide, by decide⟩

theorem slice4pc_black_closure : BlackClosure slice4pcHybridProof Step4pc isLegal := by
  intro s hvalid _hmjguard hinv hturn
  cases s with
  | mk bm wm kg t mj jsq =>
    dsimp only at hturn
    subst hturn
    simp only [slice4pcHybridProof, HybridProof.invariant, HybridProof.inTablebase, List.contains_nil, Bool.or_false,
      slice4pcFortress, BitboardExpr.eval, Bool.or_eq_true] at hinv
    rcases hinv with hact | hwon
    · have hact' := hact
      simp only [activeFortress, BitboardExpr.eval, MaskExpr.eval, Bool.and_eq_true,
        Bool.not_eq_true', beq_iff_eq, beq_eq_false_iff_ne, Nat.ble_eq] at hact'
      obtain ⟨hmj, hwm_pop, hwm_kg, hbm_kg, hbm_sub, hbm_pop, hbm_a, hbm_b⟩ := hact'
      subst hmj
      have hvalid' := hvalid
      simp only [ValidState, Bool.and_eq_true, beq_iff_eq] at hvalid'
      have hdisj_bw : (bm &&& wm) == 0#32 := by
        simp [hvalid'.1.1.1.1.1.1]
      have hkg : kg = bm ||| wm :=
        closure_kings_eq_occ_of_valid_and_subsets bm wm kg hvalid'.1.1.1.2 hbm_kg hwm_kg
      subst hkg
      have hbm_mem : bm ∈ activeBlackMasks :=
        activeBlackMasks_complete bm hbm_sub hbm_pop hbm_a hbm_b
      have hstep_ok : activeBlackStepOk bm wm = true := by
        rcases popcount32_le_one_cases wm hwm_pop with rfl | ⟨w, rfl⟩
        · exact List.all_eq_true.mp activeBlackZeroCheck_true bm hbm_mem
        · exact List.all_eq_true.mp
            (List.all_eq_true.mp activeBlackSingleCheck_true bm hbm_mem) w (mem_allSquares w)
      unfold activeBlackStepOk at hstep_ok
      simp only [hdisj_bw, ↓reduceIte, Bool.and_eq_true] at hstep_ok
      refine ⟨apply { blackMen := bm, whiteMen := wm, kings := bm ||| wm, turn := .black, midJump := false, jumperSq := jsq }
              (slice4pcPolicy.select isLegal { blackMen := bm, whiteMen := wm, kings := bm ||| wm, turn := .black, midJump := false, jumperSq := jsq }),
              ⟨?_, rfl⟩, ?_⟩
      · rw [policy_irrel_jumperSq, isLegal_irrel_jumperSq]
        exact hstep_ok.1
      · simp only [slice4pcHybridProof, HybridProof.invariant, HybridProof.inTablebase, List.contains_nil, Bool.or_false]
        rw [policy_irrel_jumperSq, apply_irrel_jumperSq _ _ _ _ _ _ hstep_ok.1]
        exact hstep_ok.2
    · have hwon' := hwon
      simp only [wonFortress, BitboardExpr.eval, MaskExpr.eval, Bool.and_eq_true,
        Bool.or_eq_true, Bool.not_eq_true', beq_iff_eq, beq_eq_false_iff_ne, Nat.ble_eq] at hwon'
      obtain ⟨hmj, hwm0, hbm_kg, hbm_sub, hbm_pop, ha_le, hb_le, hnonempty⟩ := hwon'
      subst hmj; subst hwm0
      have hvalid' := hvalid
      simp only [ValidState, Bool.and_eq_true, beq_iff_eq] at hvalid'
      have hkg : kg = bm := by
        have h := closure_kings_eq_occ_of_valid_and_subsets bm 0#32 kg hvalid'.1.1.1.2 hbm_kg (by bv_decide)
        simpa using h
      subst kg
      have hbm_mem : bm ∈ wonBlackMasks :=
        wonBlackMasks_complete bm hbm_sub hbm_pop ha_le hb_le hnonempty
      have hstep_ok := List.all_eq_true.mp wonBlackCheck_true bm hbm_mem
      unfold wonBlackStepOk at hstep_ok
      simp only [Bool.and_eq_true] at hstep_ok
      refine ⟨apply { blackMen := bm, whiteMen := 0#32, kings := bm, turn := .black, midJump := false, jumperSq := jsq }
              (slice4pcPolicy.select isLegal { blackMen := bm, whiteMen := 0#32, kings := bm, turn := .black, midJump := false, jumperSq := jsq }),
              ⟨?_, rfl⟩, ?_⟩
      · rw [policy_irrel_jumperSq, isLegal_irrel_jumperSq]
        exact hstep_ok.1
      · simp only [slice4pcHybridProof, HybridProof.invariant, HybridProof.inTablebase, List.contains_nil, Bool.or_false]
        rw [policy_irrel_jumperSq, apply_irrel_jumperSq _ _ _ _ _ _ hstep_ok.1]
        exact hstep_ok.2

theorem slice4pc_white_closure : WhiteClosure slice4pcHybridProof Step4pc := by
  intro s m s' hvalid _hmjguard hinv hturn hstep
  obtain ⟨hleg, happ⟩ := hstep
  subst happ
  cases s with
  | mk bm wm kg t mj jsq =>
    dsimp only at hturn
    subst hturn
    simp only [slice4pcHybridProof, HybridProof.invariant, HybridProof.inTablebase, List.contains_nil, Bool.or_false,
      slice4pcFortress, BitboardExpr.eval, Bool.or_eq_true] at hinv
    rcases hinv with hact | hwon
    · have hact' := hact
      simp only [activeFortress, BitboardExpr.eval, MaskExpr.eval, Bool.and_eq_true,
        Bool.not_eq_true', beq_iff_eq, beq_eq_false_iff_ne, Nat.ble_eq] at hact'
      obtain ⟨hmj, hwm_pop, hwm_kg, hbm_kg, hbm_sub, hbm_pop, hbm_a, hbm_b⟩ := hact'
      subst hmj
      have hvalid' := hvalid
      simp only [ValidState, Bool.and_eq_true, beq_iff_eq] at hvalid'
      have hdisj_bw : (bm &&& wm) == 0#32 := by
        simp [hvalid'.1.1.1.1.1.1]
      have hkg : kg = bm ||| wm :=
        closure_kings_eq_occ_of_valid_and_subsets bm wm kg hvalid'.1.1.1.2 hbm_kg hwm_kg
      subst hkg
      have hbm_mem : bm ∈ activeBlackMasks :=
        activeBlackMasks_complete bm hbm_sub hbm_pop hbm_a hbm_b
      cases m with
      | mk fromSq dir isJump =>
        have hl0 : isLegal { blackMen := bm, whiteMen := wm, kings := bm ||| wm
                           , turn := .white, midJump := false, jumperSq := 0#5 }
                           { fromSq := fromSq, dir := dir, isJump := isJump } = true := by
          rwa [← isLegal_irrel_jumperSq bm wm (bm ||| wm) .white jsq]
        have hstep_ok : activeWhiteStepOk bm wm fromSq dir isJump = true := by
          rcases popcount32_le_one_cases wm hwm_pop with rfl | ⟨w, rfl⟩
          · exfalso
            unfold isLegal at hl0
            simp only [Bool.and_eq_true, BoardState.sideOccupancy] at hl0
            have hts : testSquare 0#32 fromSq = true := hl0.1.1.1
            exact Bool.noConfusion (hts.symm.trans (testSquare_zero fromSq))
          · have hfrom_eq : fromSq = w := by
              have hts : testSquare (squareBit w) fromSq = true := by
                unfold isLegal at hl0
                simp only [Bool.and_eq_true, BoardState.sideOccupancy] at hl0
                exact hl0.1.1.1
              exact eq_of_testSquare_squareBit w fromSq hts
            subst hfrom_eq
            have h1 := List.all_eq_true.mp activeWhiteSingleCheck_true bm hbm_mem
            have h2 := List.all_eq_true.mp h1 fromSq (mem_allSquares fromSq)
            have h3 := List.all_eq_true.mp h2 dir (mem_allDirs dir)
            exact List.all_eq_true.mp h3 isJump (mem_allBools isJump)
        unfold activeWhiteStepOk at hstep_ok
        simp only [hdisj_bw, hl0, ↓reduceIte] at hstep_ok
        simp only [slice4pcHybridProof, HybridProof.invariant, HybridProof.inTablebase, List.contains_nil, Bool.or_false]
        rw [apply_irrel_jumperSq _ _ _ _ _ _ hl0]
        exact hstep_ok
    · have hwon' := hwon
      simp only [wonFortress, BitboardExpr.eval, MaskExpr.eval, Bool.and_eq_true,
        beq_iff_eq] at hwon'
      have hwm0 : wm = 0#32 := hwon'.2.1
      subst hwm0
      unfold isLegal at hleg
      simp only [Bool.and_eq_true, BoardState.sideOccupancy] at hleg
      have hts : testSquare 0#32 m.fromSq = true := hleg.1.1.1
      exact Bool.noConfusion (hts.symm.trans (testSquare_zero m.fromSq))

theorem slice4pc_safety : Safety slice4pcHybridProof Step4pc := by
  intro s hvalid hmjguard hinv hturn
  obtain ⟨s', hstep, _⟩ := slice4pc_black_closure s hvalid hmjguard hinv hturn
  refine ⟨?_, slice4pcHybridProof.policy.select isLegal s, s', hstep⟩
  simp only [slice4pcHybridProof, HybridProof.invariant, HybridProof.inTablebase, List.contains_nil, Bool.or_false,
    slice4pcFortress, activeFortress, wonFortress, BitboardExpr.eval, MaskExpr.eval,
    Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne] at hinv
  have hbm_ne : s.blackMen ≠ 0#32 := by
    intro h0
    rcases hinv with hact | hwon
    · have ha := hact.2.2.2.2.2.2.1
      rw [h0] at ha; exact ha (by decide)
    · rcases hwon.2.2.2.2.2.2.2 with ha | hb
      · rw [h0] at ha; exact ha (by decide)
      · rw [h0] at hb; exact hb (by decide)
  simp [isLoss, BoardState.sideOccupancy, hturn, hbm_ne]

theorem slice4pc_hybrid_closure : HybridClosure slice4pcHybridProof Step4pc isLegal :=
  ⟨slice4pc_black_closure, slice4pc_white_closure⟩

#print axioms rim_uncapturable
#print axioms slice4pc_fortress_nonvacuous
#print axioms slice4pc_initiation
#print axioms slice4pc_safety
#print axioms slice4pc_black_closure
#print axioms slice4pc_white_closure
#print axioms slice4pc_hybrid_closure
#print axioms CheckersProofs.Full4pcCore.SymmetryDrawTheorem
#print axioms CheckersProofs.Full4pcCore.dcBoth_uncapturable_sym
#print axioms CheckersProofs.SingleRoot10.sr10_all_10_normalized_roots_valid

/-!
## Bitwuzla-verified QF_BV obligation + `reports/cert_4pc.json`

`closure_kings_eq_occ_of_valid_and_subsets` above is the bitvector fact both
`slice4pc_black_closure` and `slice4pc_white_closure` reconstruct the real
board's `kings` occupancy from `blackMen`/`whiteMen` with -- the one piece of
arithmetic every closure case in this file depends on. It is checked two
independent ways, matching Stratum 6's "every reported Tier 2 point must pass
Bitwuzla `unsat` and Lean 4 `bv_decide` LRAT verification": the committed
`.lrat` certificate above (kernel-checked by `bv_check` every build, never
re-running the external SAT solver) and a hand-compiled QF_BV restatement of
the identical claim, run through a real Bitwuzla process below -- two
different checkers agreeing is the actual cross-validation, never one tool's
output copied into the other's report.
-/

/-- Size of a `MaskExpr` AST (one node per constructor, matching
`cegar/hybrid_cegar.py`'s `ast_size` convention so `reports/cert_4pc.json`'s
proof-size numbers stay comparable to P11's). -/
def MaskExpr.astSize : MaskExpr → Nat
  | .blackMask | .whiteMask | .kingsMask | .jumperMask | .const _ => 1
  | .and l r | .or l r => 1 + MaskExpr.astSize l + MaskExpr.astSize r
  | .not e | .shift _ e => 1 + MaskExpr.astSize e
  | .diagRay _ e => 1 + MaskExpr.astSize e

/-- Size of a `BitboardExpr` AST, same convention. -/
partial def BitboardExpr.astSize : BitboardExpr → Nat
  | .isEmpty e => 1 + MaskExpr.astSize e
  | .isSubset l r => 1 + MaskExpr.astSize l + MaskExpr.astSize r
  | .popcountAtMost _ e => 1 + MaskExpr.astSize e
  | .adjacent _ l r => 1 + MaskExpr.astSize l + MaskExpr.astSize r
  | .andE l r | .orE l r => 1 + BitboardExpr.astSize l + BitboardExpr.astSize r
  | .notE e => 1 + BitboardExpr.astSize e
  | .isMidJump | .isBlackTurn => 1
  | .popcountOdd e => 1 + MaskExpr.astSize e

/-- Size of a `PolicyExpr` AST, same convention. -/
partial def PolicyExpr.astSize : PolicyExpr → Nat
  | .choose _ => 1
  | .ite c t e => 1 + BitboardExpr.astSize c + PolicyExpr.astSize t + PolicyExpr.astSize e
  | .firstLegalJump => 1
  | .firstLegalMoveFrom m _ _ => 1 + MaskExpr.astSize m
  | .orElse p f => 1 + PolicyExpr.astSize p + PolicyExpr.astSize f

/-- The QF_BV restatement of `closure_kings_eq_occ_of_valid_and_subsets`,
hand-compiled directly in terms of `bvand`/`bvor`/`bvnot` over `BitVec 32`
(this obligation is a pure mask identity with no square-indexed
`testSquare`/`squareBit` machinery to restate, unlike the retired
`clear_set_preserves_other_bits` obligation this file previously certified
against the now-deleted vacuous witness). -/
def closureKingsObligationSmt : String :=
  "(set-logic QF_BV)\n" ++
  "(declare-const bm (_ BitVec 32))\n" ++
  "(declare-const wm (_ BitVec 32))\n" ++
  "(declare-const kg (_ BitVec 32))\n" ++
  "(assert (= (bvand kg (bvnot (bvor bm wm))) #x00000000))\n" ++
  "(assert (= (bvand bm (bvnot kg)) #x00000000))\n" ++
  "(assert (= (bvand wm (bvnot kg)) #x00000000))\n" ++
  "(assert (not (= kg (bvor bm wm))))\n" ++
  "(check-sat)\n"

/-- Repo-root-relative paths, resolved from `lean/` (`lake build`'s working
directory, matching `Codegen.lean`'s `cuhPath`/`shaPath` convention). -/
def smtObligationPath : System.FilePath := "CheckersProofs/generated/closure_kings_eq_occ.smt2"
def lratCertPath : System.FilePath := "CheckersProofs/generated/closure_kings_eq_occ.lrat"
def leanFactsPath : System.FilePath := "CheckersProofs/generated/lean_facts.json"
def hybridProofReprPath : System.FilePath := "CheckersProofs/generated/hybrid_proof_4pc.repr"
def writeCertScriptPath : System.FilePath := "../scripts/write_cert_4pc.py"

/-- Writes the QF_BV obligation, runs a real Bitwuzla process against it,
reads the committed LRAT certificate's real byte size, computes the real
`BitboardExpr`/`PolicyExpr` AST sizes off the committed non-vacuous
`slice4pcHybridProof`, serializes the FULL closed `HybridProof (F, pi, T)`
term (every constituent type -- `Diagonal`/`MaskExpr`/`BitboardExpr`/
`PolicyExpr`/`AtomicMove`/`BoardState`/`Side` -- derives `Repr`, so this is
a real, total, inspectable rendering of the committed term, not an AST-node
estimate) to `hybridProofReprPath` and reads back its real on-disk byte
size, writes the Lean-side facts as JSON, and shells out to
`scripts/write_cert_4pc.py` to assemble `reports/cert_4pc.json` from those
facts plus the already-committed P08/P11 reports -- the same "codegen pass
writes the hash-pinned artifact" shape `Codegen.lean`'s `regenerate`
establishes, run here for the proof-certification artifact instead of the
CUDA/SMT IR header. -/
def regenerateCert4pc : IO Unit := do
  let some dir := smtObligationPath.parent | throw <| IO.userError s!"no parent dir for {smtObligationPath}"
  IO.FS.createDirAll dir
  IO.FS.writeFile smtObligationPath closureKingsObligationSmt
  let startMs ← IO.monoMsNow
  let bw ← IO.Process.output { cmd := "bitwuzla", args := #[smtObligationPath.toString] }
  let endMs ← IO.monoMsNow
  let unsat := bw.stdout.startsWith "unsat"
  if bw.exitCode != 0 && !unsat then
    throw <| IO.userError s!"bitwuzla failed: exit={bw.exitCode} stdout={bw.stdout} stderr={bw.stderr}"
  let lratContents ← IO.FS.readBinFile lratCertPath
  let lratBytes := lratContents.size
  let hybridProofRepr :=
    "-- slice4pcHybridProof.fortress\n" ++ toString (repr slice4pcHybridProof.fortress) ++ "\n" ++
    "-- slice4pcHybridProof.policy\n" ++ toString (repr slice4pcHybridProof.policy) ++ "\n" ++
    "-- slice4pcHybridProof.tablebase\n" ++ toString (repr slice4pcHybridProof.tablebase) ++ "\n" ++
    "-- slice4pcHybridProof.tablebasePolicy\n" ++ toString (repr slice4pcHybridProof.tablebasePolicy) ++ "\n"
  IO.FS.writeFile hybridProofReprPath hybridProofRepr
  let hybridProofContents ← IO.FS.readBinFile hybridProofReprPath
  let hybridProofBytes := hybridProofContents.size
  let facts := Lean.Json.mkObj
    [ ("bitwuzla_unsat", Lean.Json.bool unsat)
    , ("bitwuzla_millis", Lean.Json.num (Lean.JsonNumber.fromNat (endMs - startMs)))
    , ("lrat_bytes", Lean.Json.num (Lean.JsonNumber.fromNat lratBytes))
    , ("obligation_name", Lean.Json.str "closure_kings_eq_occ_of_valid_and_subsets")
    , ("fortress_ast_size", Lean.Json.num (Lean.JsonNumber.fromNat (BitboardExpr.astSize slice4pcHybridProof.fortress)))
    , ("policy_ast_size", Lean.Json.num (Lean.JsonNumber.fromNat (PolicyExpr.astSize slice4pcHybridProof.policy)))
    , ("tablebase_size", Lean.Json.num (Lean.JsonNumber.fromNat slice4pcHybridProof.tablebaseSize))
    , ("hybrid_proof_bytes", Lean.Json.num (Lean.JsonNumber.fromNat hybridProofBytes))
    ]
  IO.FS.writeFile leanFactsPath facts.pretty
  let py ← IO.Process.output { cmd := "python3", args := #[writeCertScriptPath.toString] }
  if py.exitCode != 0 then
    throw <| IO.userError s!"write_cert_4pc.py failed: {py.stdout}{py.stderr}"
  IO.println py.stdout

/-- `cert_cli`'s argument-dispatching main body (`CertMain.lean`,
`lean/lakefile.lean`): `lake exe cert_cli --write` is the only trigger for
`regenerateCert4pc`'s real-`bitwuzla` + `reports/cert_4pc.json` side effect
-- never an unconditional top-level `#eval`, so a plain `lake build` stays a
pure build with no network/process/filesystem side effects. -/
def certMain (args : List String) : IO UInt32 := do
  match args with
  | ["--write"] =>
      regenerateCert4pc
      pure 0
  | _ =>
      IO.eprintln "usage: cert_cli --write"
      pure 2

end CheckersProofs
