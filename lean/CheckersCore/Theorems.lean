import Std.Tactic.BVDecide
import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant

/-!
# `CheckersCore.Theorems`

Trusted Formal Verification Kernel proofs (`docs/process.md` Stratum 2, 4,
5) over `CheckersCore.Transition`'s atomic step relation: `bv_decide`-backed
preservation of `ValidState` across every legal `apply`, one reachability
theorem per atomic move kind (quiet step, single jump, mid-jump
continuation, king-row promotion stop), and exact English draughts
`perft(1..7)` node counts from the standard 12-against-12 starting position,
checked against the published sequence OEIS A133046 (Schaeffer et al.,
*Checkers is Solved*, Science 317, 2007) — an oracle external to this file,
never a value produced by running the move generator under test and pinned.

Zero `sorry`/`sorryAx` anywhere below; `#print axioms` at the end of each
section names every theorem's dependencies for `scripts/gate.sh --check
p04`'s axiom check.
-/

namespace CheckersCore

/-!
## `ValidState` preservation

Pure `Nat`-popcount bookkeeping lemmas over `BitVec 32` masks, built up to
`popcount32_clear_set` (clearing one bit and setting another distinct,
previously-clear bit leaves popcount unchanged), then `apply_preserves_ValidState`:
every `ValidState`-satisfying `s` stays `ValidState` after any `isLegal`
atomic move, case-split over Black/White and quiet/jump and closed per case
by `bv_decide` over the mask algebra plus `omega` over the popcount
arithmetic.
-/

theorem popcount32_squareBit (j : BitVec 5) : popcount32 (squareBit j) = 1 := by
  revert j; decide

theorem and_squareBit_eq (b : BitVec 32) (i : BitVec 5) :
    b &&& squareBit i = if testSquare b i then squareBit i else 0#32 := by
  unfold testSquare squareBit; split <;> bv_decide

theorem List.foldl_add_const {α} (l : List α) (h : α → Nat) (c : Nat) :
    l.foldl (fun acc x => acc + h x) c = c + l.foldl (fun acc x => acc + h x) 0 := by
  induction l generalizing c with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [ih (c + h x), ih (0 + h x)]
    omega

theorem List.foldl_ite_or_disjoint {α} (l : List α) (f g : α → Bool)
    (hd : ∀ x ∈ l, ¬ (f x = true ∧ g x = true)) :
    l.foldl (fun acc x => acc + if (f x || g x) then 1 else 0) 0
      = l.foldl (fun acc x => acc + if f x then 1 else 0) 0
      + l.foldl (fun acc x => acc + if g x then 1 else 0) 0 := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    have hdx : ¬ (f x = true ∧ g x = true) := hd x (List.mem_cons_self)
    have ihx := ih (fun y hy => hd y (List.mem_cons_of_mem x hy))
    simp only [List.foldl_cons]
    rw [List.foldl_add_const xs _ (0 + _), List.foldl_add_const xs _ (0 + _),
        List.foldl_add_const xs _ (0 + _)]
    rw [ihx]
    rcases hf : f x <;> rcases hg : g x <;> simp_all <;> omega

theorem popcount32_or_disjoint (p q : BitVec 32) (hpq : p &&& q = 0#32) :
    popcount32 (p ||| q) = popcount32 p + popcount32 q := by
  unfold popcount32
  have hd : ∀ x ∈ List.finRange 32, ¬ (p.getLsb x = true ∧ q.getLsb x = true) := by
    intro x _ ⟨hpx, hqx⟩
    have handEq : (p &&& q).getLsb x = (p.getLsb x && q.getLsb x) := by simp
    have hand : (p &&& q).getLsb x = true := by rw [handEq, hpx, hqx]; rfl
    rw [hpq] at hand
    simp at hand
  have hfold := List.foldl_ite_or_disjoint (List.finRange 32)
    (fun x => p.getLsb x) (fun x => q.getLsb x) hd
  have horEq : ∀ x : Fin 32, (p ||| q).getLsb x = (p.getLsb x || q.getLsb x) := by
    intro x; simp
  simp only [horEq]
  exact hfold

theorem popcount32_set (c : BitVec 32) (j : BitVec 5) (hj : testSquare c j = false) :
    popcount32 (c ||| squareBit j) = popcount32 c + 1 := by
  have hdisj : c &&& squareBit j = 0#32 := by simp [and_squareBit_eq, hj]
  rw [popcount32_or_disjoint c (squareBit j) hdisj, popcount32_squareBit]

theorem popcount32_clear (b : BitVec 32) (i : BitVec 5) (hi : testSquare b i = true) :
    popcount32 (b &&& ~~~(squareBit i)) + 1 = popcount32 b := by
  have hdecomp : b = (b &&& ~~~(squareBit i)) ||| (b &&& squareBit i) := by bv_decide
  have hdisj : (b &&& ~~~(squareBit i)) &&& (b &&& squareBit i) = 0#32 := by bv_decide
  have hsplit : popcount32 b = popcount32 (b &&& ~~~(squareBit i)) + popcount32 (b &&& squareBit i) := by
    have hthis := popcount32_or_disjoint (b &&& ~~~(squareBit i)) (b &&& squareBit i) hdisj
    rwa [← hdecomp] at hthis
  rw [hsplit, and_squareBit_eq, hi]
  simp [popcount32_squareBit]

theorem testSquare_clear_other (b : BitVec 32) (i j : BitVec 5) (hij : i ≠ j) :
    testSquare (b &&& ~~~(squareBit i)) j = testSquare b j := by
  unfold testSquare squareBit; bv_decide

theorem popcount32_clear_set (b : BitVec 32) (i j : BitVec 5) (hij : i ≠ j)
    (hi : testSquare b i = true) (hj : testSquare b j = false) :
    popcount32 ((b &&& ~~~(squareBit i)) ||| squareBit j) = popcount32 b := by
  have hj' : testSquare (b &&& ~~~(squareBit i)) j = false := by
    rw [testSquare_clear_other b i j hij, hj]
  have hset := popcount32_set (b &&& ~~~(squareBit i)) j hj'
  have hclear := popcount32_clear b i hi
  omega

theorem occupied_of_sideOccupancy (s : BoardState) (sq : BitVec 5)
    (h : testSquare s.sideOccupancy sq = true) : testSquare s.occupied sq = true := by
  unfold BoardState.sideOccupancy BoardState.occupied at *
  cases s.turn <;> unfold testSquare at * <;> bv_decide

/-- `ValidState` preservation (`docs/process.md` Stratum 2/5): every legal
atomic move out of a structurally valid state lands on a structurally valid
state. Case-split on Black/White and quiet-step/jump; each of the four
cases is closed by `bv_decide` over the occupancy/kings mask algebra
(disjointness, king-on-occupied-square, no-man-on-own-promotion-rank) and
`omega` over the popcount piece-count bookkeeping above. -/
theorem apply_preserves_ValidState (s : BoardState) (m : AtomicMove)
    (hv : ValidState s = true) (hl : isLegal s m = true) :
    ValidState (apply s m) = true := by
  have hfrom : testSquare s.sideOccupancy m.fromSq = true := by
    unfold isLegal at hl
    simp only [Bool.and_eq_true] at hl
    exact hl.1.1.1
  have hfromOcc : testSquare s.occupied m.fromSq = true := occupied_of_sideOccupancy s m.fromSq hfrom
  simp only [ValidState, Bool.and_eq_true, Nat.ble_eq] at hv
  obtain ⟨⟨⟨⟨⟨⟨hv1,hv2⟩,hv3⟩,hv4⟩,hv5⟩,hv6⟩,hv7⟩ := hv
  unfold isLegal at hl
  unfold apply
  cases hturn : s.turn <;> cases hjump : m.isJump <;>
    simp only [hturn, hjump, Bool.false_eq_true, if_true, if_false] at hl ⊢
  -- black, quiet
  case black.false =>
    cases hst : stepTarget m.dir m.fromSq with
    | none => simp [hst] at hl
    | some landSq =>
      simp only [hst, Bool.and_eq_true] at hl ⊢
      simp only [ValidState, Bool.and_eq_true, Nat.ble_eq] at ⊢
      have hland : testSquare s.occupied landSq = false := by
        simpa using hl.2
      have hfromB : testSquare s.blackMen m.fromSq = true := by
        simpa [BoardState.sideOccupancy, hturn] using hfrom
      have hlandBlack : testSquare s.blackMen landSq = false := by
        rcases h : testSquare s.blackMen landSq with _ | _
        · rfl
        · exact absurd hfromOcc (by
            have : testSquare s.occupied landSq = true := by
              unfold BoardState.occupied; unfold testSquare at h ⊢; bv_decide
            simp_all)
      have hne : m.fromSq ≠ landSq := by
        intro heq
        rw [heq] at hfromOcc
        simp [hland] at hfromOcc
      have hpc : popcount32 (s.blackMen &&& ~~~(squareBit m.fromSq) ||| squareBit landSq)
          = popcount32 s.blackMen := popcount32_clear_set s.blackMen m.fromSq landSq hne hfromB hlandBlack
      have hfromW : testSquare s.whiteMen m.fromSq = false := by
        simp only [testSquare] at hfromB hv1 ⊢; bv_decide
      have hlandW : testSquare s.whiteMen landSq = false := by
        simp only [testSquare, BoardState.occupied] at hland ⊢; bv_decide
      simp only [testSquare] at hfromB hlandBlack hfromW hlandW hland hfromOcc
      simp only [blackPromotionRank, whitePromotionRank] at hv5 hv6 ⊢
      by_cases hkc : (s.isKingAt m.fromSq || testSquare (4026531840#32) landSq) = true <;>
        simp only [hkc, Bool.not_eq_true, if_true, if_false] at ⊢
      all_goals (
        refine ⟨⟨⟨⟨⟨⟨?_,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩
        · simp only [squareBit] at hfromB hlandBlack hfromW hlandW hland hfromOcc hv1 ⊢; bv_decide
        · rw [hpc]; exact hv2
        · exact hv3
        · simp only [squareBit, testSquare] at hv4 hfromB hlandBlack hfromW hlandW hkc ⊢
          clear hl hst hland hpc hfromOcc hfrom hv2 hv3 hv5 hv6 hv7
          bv_decide
        · simp only [squareBit, testSquare] at hv5 hfromB hlandBlack hkc ⊢
          clear hl hst hland hpc hfromOcc hfrom hfromW hlandW hv2 hv3 hv4 hv6 hv7
          bv_decide
        · simp only [squareBit, testSquare] at hv6 hfromW hlandW hkc ⊢
          clear hl hst hland hpc hfromOcc hfrom hfromB hlandBlack hv2 hv3 hv4 hv5 hv7
          bv_decide
        · simp)
  case white.false =>
    cases hst : stepTarget m.dir m.fromSq with
    | none => simp [hst] at hl
    | some landSq =>
      simp only [hst, Bool.and_eq_true] at hl ⊢
      simp only [ValidState, Bool.and_eq_true, Nat.ble_eq] at ⊢
      have hland : testSquare s.occupied landSq = false := by
        simpa using hl.2
      have hfromWp : testSquare s.whiteMen m.fromSq = true := by
        simpa [BoardState.sideOccupancy, hturn] using hfrom
      have hlandWhite : testSquare s.whiteMen landSq = false := by
        rcases h : testSquare s.whiteMen landSq with _ | _
        · rfl
        · exact absurd hfromOcc (by
            have : testSquare s.occupied landSq = true := by
              unfold BoardState.occupied; unfold testSquare at h ⊢; bv_decide
            simp_all)
      have hne : m.fromSq ≠ landSq := by
        intro heq
        rw [heq] at hfromOcc
        simp [hland] at hfromOcc
      have hpc : popcount32 (s.whiteMen &&& ~~~(squareBit m.fromSq) ||| squareBit landSq)
          = popcount32 s.whiteMen := popcount32_clear_set s.whiteMen m.fromSq landSq hne hfromWp hlandWhite
      have hfromBl : testSquare s.blackMen m.fromSq = false := by
        simp only [testSquare] at hfromWp hv1 ⊢; bv_decide
      have hlandBl : testSquare s.blackMen landSq = false := by
        simp only [testSquare, BoardState.occupied] at hland ⊢; bv_decide
      simp only [testSquare] at hfromWp hlandWhite hfromBl hlandBl hland hfromOcc
      simp only [blackPromotionRank, whitePromotionRank] at hv5 hv6 ⊢
      by_cases hkc : (s.isKingAt m.fromSq || testSquare (15#32) landSq) = true <;>
        simp only [hkc, Bool.not_eq_true, if_true, if_false] at ⊢
      all_goals (
        refine ⟨⟨⟨⟨⟨⟨?_,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩
        · simp only [squareBit] at hfromWp hlandWhite hfromBl hlandBl hland hfromOcc hv1 ⊢; bv_decide
        · exact hv2
        · rw [hpc]; exact hv3
        · simp only [squareBit, testSquare] at hv4 hfromWp hlandWhite hfromBl hlandBl hkc ⊢
          clear hl hst hland hpc hfromOcc hfrom hv2 hv3 hv5 hv6 hv7
          bv_decide
        · simp only [squareBit, testSquare] at hv5 hfromBl hlandBl hkc ⊢
          clear hl hst hland hpc hfromOcc hfrom hfromWp hlandWhite hv2 hv3 hv4 hv6 hv7
          bv_decide
        · simp only [squareBit, testSquare] at hv6 hfromWp hlandWhite hkc ⊢
          clear hl hst hland hpc hfromOcc hfrom hfromBl hlandBl hv2 hv3 hv4 hv5 hv7
          bv_decide
        · simp)
  case black.true =>
    cases hjt : jumpTarget m.dir m.fromSq with
    | none => simp [hjt] at hl
    | some p =>
      obtain ⟨capturedSq, landSq⟩ := p
      simp only [hjt, Bool.and_eq_true] at hl ⊢
      simp only [ValidState, Bool.and_eq_true, Nat.ble_eq] at ⊢
      have hland : testSquare s.occupied landSq = false := by simpa using hl.2.2
      have hcapW : testSquare s.whiteMen capturedSq = true := by
        simpa [BoardState.opponentOccupancy, hturn] using hl.2.1
      have hfromB : testSquare s.blackMen m.fromSq = true := by
        simpa [BoardState.sideOccupancy, hturn] using hfrom
      have hlandBlack : testSquare s.blackMen landSq = false := by
        rcases h : testSquare s.blackMen landSq with _ | _
        · rfl
        · exact absurd hfromOcc (by
            have : testSquare s.occupied landSq = true := by
              unfold BoardState.occupied; unfold testSquare at h ⊢; bv_decide
            simp_all)
      have hne : m.fromSq ≠ landSq := by
        intro heq; rw [heq] at hfromOcc; simp [hland] at hfromOcc
      have hpc : popcount32 (s.blackMen &&& ~~~(squareBit m.fromSq) ||| squareBit landSq)
          = popcount32 s.blackMen := popcount32_clear_set s.blackMen m.fromSq landSq hne hfromB hlandBlack
      have hpcOpp : popcount32 (s.whiteMen &&& ~~~(squareBit capturedSq)) + 1 = popcount32 s.whiteMen :=
        popcount32_clear s.whiteMen capturedSq hcapW
      have hfromW : testSquare s.whiteMen m.fromSq = false := by
        simp only [testSquare] at hfromB hv1 ⊢; bv_decide
      have hlandW : testSquare s.whiteMen landSq = false := by
        simp only [testSquare, BoardState.occupied] at hland ⊢; bv_decide
      have hcapBl : testSquare s.blackMen capturedSq = false := by
        simp only [testSquare] at hcapW hv1 ⊢; bv_decide
      have hneCapLand : capturedSq ≠ landSq := by
        intro heq
        have hcapOcc : testSquare s.occupied capturedSq = true := by
          simp only [testSquare, BoardState.occupied] at hcapW ⊢; bv_decide
        rw [heq] at hcapOcc; simp [hland] at hcapOcc
      simp only [testSquare] at hfromB hlandBlack hfromW hlandW hland hfromOcc hcapW hcapBl
      simp only [blackPromotionRank, whitePromotionRank] at hv5 hv6 ⊢
      by_cases hkc : (s.isKingAt m.fromSq || testSquare (4026531840#32) landSq) = true
      · simp only [hkc, Bool.not_eq_true, if_true] at ⊢
        by_cases hcont : ((!(testSquare (4026531840#32) landSq && !s.isKingAt m.fromSq)) = true ∧
            canJumpFrom { blackMen := s.blackMen &&& ~~~squareBit m.fromSq ||| squareBit landSq,
                          whiteMen := s.whiteMen &&& ~~~squareBit capturedSq,
                          kings := s.kings &&& ~~~squareBit m.fromSq &&& ~~~squareBit capturedSq ||| squareBit landSq,
                          turn := Side.black, midJump := s.midJump, jumperSq := s.jumperSq } landSq = true)
        · rw [if_pos hcont]
          refine ⟨⟨⟨⟨⟨⟨?_,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩
          · simp only [squareBit] at hfromB hlandBlack hfromW hlandW hland hfromOcc hcapW hcapBl hv1 ⊢
            bv_decide
          · rw [hpc]; exact hv2
          · simp only [squareBit] at hpcOpp ⊢; omega
          · simp only [squareBit, testSquare] at hv4 hfromB hlandBlack hfromW hlandW hcapW hcapBl hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hv2 hv3 hv5 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv5 hfromB hlandBlack hcapBl hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromW hlandW hcapW hv2 hv3 hv4 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv6 hfromW hlandW hcapW hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromB hlandBlack hcapBl hv2 hv3 hv4 hv5 hv7 hcont
            bv_decide
          · simp only [squareBit, BoardState.sideOccupancy, testSquare] at ⊢; bv_decide
        · rw [if_neg hcont]
          refine ⟨⟨⟨⟨⟨⟨?_,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩
          · simp only [squareBit] at hfromB hlandBlack hfromW hlandW hland hfromOcc hcapW hcapBl hv1 ⊢
            bv_decide
          · rw [hpc]; exact hv2
          · simp only [squareBit] at hpcOpp ⊢; omega
          · simp only [squareBit, testSquare] at hv4 hfromB hlandBlack hfromW hlandW hcapW hcapBl hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hv2 hv3 hv5 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv5 hfromB hlandBlack hcapBl hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromW hlandW hcapW hv2 hv3 hv4 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv6 hfromW hlandW hcapW hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromB hlandBlack hcapBl hv2 hv3 hv4 hv5 hv7 hcont
            bv_decide
          · simp
      · simp only [hkc, Bool.false_eq_true, if_false] at ⊢
        by_cases hcont : ((!(testSquare (4026531840#32) landSq && !s.isKingAt m.fromSq)) = true ∧
            canJumpFrom { blackMen := s.blackMen &&& ~~~squareBit m.fromSq ||| squareBit landSq,
                          whiteMen := s.whiteMen &&& ~~~squareBit capturedSq,
                          kings := s.kings &&& ~~~squareBit m.fromSq &&& ~~~squareBit capturedSq,
                          turn := Side.black, midJump := s.midJump, jumperSq := s.jumperSq } landSq = true)
        · rw [if_pos hcont]
          refine ⟨⟨⟨⟨⟨⟨?_,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩
          · simp only [squareBit] at hfromB hlandBlack hfromW hlandW hland hfromOcc hcapW hcapBl hv1 ⊢
            bv_decide
          · rw [hpc]; exact hv2
          · simp only [squareBit] at hpcOpp ⊢; omega
          · simp only [squareBit, testSquare] at hv4 hfromB hlandBlack hfromW hlandW hcapW hcapBl hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hv2 hv3 hv5 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv5 hfromB hlandBlack hcapBl hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromW hlandW hcapW hv2 hv3 hv4 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv6 hfromW hlandW hcapW hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromB hlandBlack hcapBl hv2 hv3 hv4 hv5 hv7 hcont
            bv_decide
          · simp only [squareBit, BoardState.sideOccupancy, testSquare] at ⊢; bv_decide
        · rw [if_neg hcont]
          refine ⟨⟨⟨⟨⟨⟨?_,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩
          · simp only [squareBit] at hfromB hlandBlack hfromW hlandW hland hfromOcc hcapW hcapBl hv1 ⊢
            bv_decide
          · rw [hpc]; exact hv2
          · simp only [squareBit] at hpcOpp ⊢; omega
          · simp only [squareBit, testSquare] at hv4 hfromB hlandBlack hfromW hlandW hcapW hcapBl hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hv2 hv3 hv5 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv5 hfromB hlandBlack hcapBl hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromW hlandW hcapW hv2 hv3 hv4 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv6 hfromW hlandW hcapW hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromB hlandBlack hcapBl hv2 hv3 hv4 hv5 hv7 hcont
            bv_decide
          · simp
  case white.true =>
    cases hjt : jumpTarget m.dir m.fromSq with
    | none => simp [hjt] at hl
    | some p =>
      obtain ⟨capturedSq, landSq⟩ := p
      simp only [hjt, Bool.and_eq_true] at hl ⊢
      simp only [ValidState, Bool.and_eq_true, Nat.ble_eq] at ⊢
      have hland : testSquare s.occupied landSq = false := by simpa using hl.2.2
      have hcapBlk : testSquare s.blackMen capturedSq = true := by
        simpa [BoardState.opponentOccupancy, hturn] using hl.2.1
      have hfromWp : testSquare s.whiteMen m.fromSq = true := by
        simpa [BoardState.sideOccupancy, hturn] using hfrom
      have hlandWhite : testSquare s.whiteMen landSq = false := by
        rcases h : testSquare s.whiteMen landSq with _ | _
        · rfl
        · exact absurd hfromOcc (by
            have : testSquare s.occupied landSq = true := by
              unfold BoardState.occupied; unfold testSquare at h ⊢; bv_decide
            simp_all)
      have hne : m.fromSq ≠ landSq := by
        intro heq; rw [heq] at hfromOcc; simp [hland] at hfromOcc
      have hpc : popcount32 (s.whiteMen &&& ~~~(squareBit m.fromSq) ||| squareBit landSq)
          = popcount32 s.whiteMen := popcount32_clear_set s.whiteMen m.fromSq landSq hne hfromWp hlandWhite
      have hpcOpp : popcount32 (s.blackMen &&& ~~~(squareBit capturedSq)) + 1 = popcount32 s.blackMen :=
        popcount32_clear s.blackMen capturedSq hcapBlk
      have hfromBl : testSquare s.blackMen m.fromSq = false := by
        simp only [testSquare] at hfromWp hv1 ⊢; bv_decide
      have hlandBl : testSquare s.blackMen landSq = false := by
        simp only [testSquare, BoardState.occupied] at hland ⊢; bv_decide
      have hcapNotWhite : testSquare s.whiteMen capturedSq = false := by
        simp only [testSquare] at hcapBlk hv1 ⊢; bv_decide
      have hneCapLand : capturedSq ≠ landSq := by
        intro heq
        have hcapOcc : testSquare s.occupied capturedSq = true := by
          simp only [testSquare, BoardState.occupied] at hcapBlk ⊢; bv_decide
        rw [heq] at hcapOcc; simp [hland] at hcapOcc
      simp only [testSquare] at hfromWp hlandWhite hfromBl hlandBl hland hfromOcc hcapBlk hcapNotWhite
      simp only [blackPromotionRank, whitePromotionRank] at hv5 hv6 ⊢
      by_cases hkc : (s.isKingAt m.fromSq || testSquare (15#32) landSq) = true
      · simp only [hkc, Bool.not_eq_true, if_true] at ⊢
        by_cases hcont : ((!(testSquare (15#32) landSq && !s.isKingAt m.fromSq)) = true ∧
            canJumpFrom { blackMen := s.blackMen &&& ~~~squareBit capturedSq,
                          whiteMen := s.whiteMen &&& ~~~squareBit m.fromSq ||| squareBit landSq,
                          kings := s.kings &&& ~~~squareBit m.fromSq &&& ~~~squareBit capturedSq ||| squareBit landSq,
                          turn := Side.white, midJump := s.midJump, jumperSq := s.jumperSq } landSq = true)
        · rw [if_pos hcont]
          refine ⟨⟨⟨⟨⟨⟨?_,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩
          · simp only [squareBit] at hfromWp hlandWhite hfromBl hlandBl hland hfromOcc hcapBlk hcapNotWhite hv1 ⊢
            bv_decide
          · simp only [squareBit] at hpcOpp ⊢; omega
          · rw [hpc]; exact hv3
          · simp only [squareBit, testSquare] at hv4 hfromWp hlandWhite hfromBl hlandBl hcapBlk hcapNotWhite hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hv2 hv3 hv5 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv5 hfromBl hlandBl hcapBlk hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromWp hlandWhite hcapNotWhite hv2 hv3 hv4 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv6 hfromWp hlandWhite hcapNotWhite hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromBl hlandBl hcapBlk hv2 hv3 hv4 hv5 hv7 hcont
            bv_decide
          · simp only [squareBit, BoardState.sideOccupancy, testSquare] at ⊢; bv_decide
        · rw [if_neg hcont]
          refine ⟨⟨⟨⟨⟨⟨?_,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩
          · simp only [squareBit] at hfromWp hlandWhite hfromBl hlandBl hland hfromOcc hcapBlk hcapNotWhite hv1 ⊢
            bv_decide
          · simp only [squareBit] at hpcOpp ⊢; omega
          · rw [hpc]; exact hv3
          · simp only [squareBit, testSquare] at hv4 hfromWp hlandWhite hfromBl hlandBl hcapBlk hcapNotWhite hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hv2 hv3 hv5 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv5 hfromBl hlandBl hcapBlk hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromWp hlandWhite hcapNotWhite hv2 hv3 hv4 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv6 hfromWp hlandWhite hcapNotWhite hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromBl hlandBl hcapBlk hv2 hv3 hv4 hv5 hv7 hcont
            bv_decide
          · simp
      · simp only [hkc, Bool.false_eq_true, if_false] at ⊢
        by_cases hcont : ((!(testSquare (15#32) landSq && !s.isKingAt m.fromSq)) = true ∧
            canJumpFrom { blackMen := s.blackMen &&& ~~~squareBit capturedSq,
                          whiteMen := s.whiteMen &&& ~~~squareBit m.fromSq ||| squareBit landSq,
                          kings := s.kings &&& ~~~squareBit m.fromSq &&& ~~~squareBit capturedSq,
                          turn := Side.white, midJump := s.midJump, jumperSq := s.jumperSq } landSq = true)
        · rw [if_pos hcont]
          refine ⟨⟨⟨⟨⟨⟨?_,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩
          · simp only [squareBit] at hfromWp hlandWhite hfromBl hlandBl hland hfromOcc hcapBlk hcapNotWhite hv1 ⊢
            bv_decide
          · simp only [squareBit] at hpcOpp ⊢; omega
          · rw [hpc]; exact hv3
          · simp only [squareBit, testSquare] at hv4 hfromWp hlandWhite hfromBl hlandBl hcapBlk hcapNotWhite hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hv2 hv3 hv5 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv5 hfromBl hlandBl hcapBlk hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromWp hlandWhite hcapNotWhite hv2 hv3 hv4 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv6 hfromWp hlandWhite hcapNotWhite hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromBl hlandBl hcapBlk hv2 hv3 hv4 hv5 hv7 hcont
            bv_decide
          · simp only [squareBit, BoardState.sideOccupancy, testSquare] at ⊢; bv_decide
        · rw [if_neg hcont]
          refine ⟨⟨⟨⟨⟨⟨?_,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩,?_⟩
          · simp only [squareBit] at hfromWp hlandWhite hfromBl hlandBl hland hfromOcc hcapBlk hcapNotWhite hv1 ⊢
            bv_decide
          · simp only [squareBit] at hpcOpp ⊢; omega
          · rw [hpc]; exact hv3
          · simp only [squareBit, testSquare] at hv4 hfromWp hlandWhite hfromBl hlandBl hcapBlk hcapNotWhite hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hv2 hv3 hv5 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv5 hfromBl hlandBl hcapBlk hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromWp hlandWhite hcapNotWhite hv2 hv3 hv4 hv6 hv7 hcont
            bv_decide
          · simp only [squareBit, testSquare] at hv6 hfromWp hlandWhite hcapNotWhite hkc ⊢
            clear hl hjt hland hpc hpcOpp hfromOcc hfrom hfromBl hlandBl hcapBlk hv2 hv3 hv4 hv5 hv7 hcont
            bv_decide
          · simp

/-!
## Reachability (`docs/process.md` Stratum 4)

One theorem per atomic move kind, each a concrete witness: a `ValidState`
board, a geometrically-legal `AtomicMove` of that kind, the exact `apply`
result, and the resulting state still `ValidState` — tying the preservation
theorem above to an actual reachable instance of each kind rather than
leaving it purely existential. All four close by `decide` over fully
concrete ground terms, matching `Transition.lean`'s own regression-example
style.
-/

/-- A lone Black man at square `9` with no capture available: the quiet
step witness. -/
def quietStepBoard : BoardState :=
  { blackMen := squareBit 9, whiteMen := 0#32, kings := 0#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

/-- Quiet-step reachability: from `quietStepBoard`, the legal quiet step
`9 →(upRight) 14` ends Black's turn and lands on a still-valid state. -/
theorem reachable_quiet_step :
    ValidState quietStepBoard = true
    ∧ isLegal quietStepBoard { fromSq := 9#5, dir := dirUpRight, isJump := false } = true
    ∧ apply quietStepBoard { fromSq := 9#5, dir := dirUpRight, isJump := false }
        = { blackMen := squareBit 14, whiteMen := 0#32, kings := 0#32
          , turn := .white, midJump := false, jumperSq := 0#5 }
    ∧ ValidState (apply quietStepBoard { fromSq := 9#5, dir := dirUpRight, isJump := false }) = true := by
  decide

/-- Single-jump reachability: `Transition.lean`'s `jumpSetupBoard` jump
`9 →(upRight) 18` capturing `14` ends the turn (no further capture from
`18`) and lands on a still-valid state. -/
theorem reachable_single_jump :
    ValidState jumpSetupBoard = true
    ∧ isLegal jumpSetupBoard { fromSq := 9#5, dir := dirUpRight, isJump := true } = true
    ∧ apply jumpSetupBoard { fromSq := 9#5, dir := dirUpRight, isJump := true }
        = { blackMen := squareBit 18, whiteMen := 0#32, kings := 0#32
          , turn := .white, midJump := false, jumperSq := 0#5 }
    ∧ ValidState (apply jumpSetupBoard { fromSq := 9#5, dir := dirUpRight, isJump := true }) = true := by
  decide

/-- Mid-jump continuation reachability: `Transition.lean`'s
`kingContinuesBoard` jump `21 →(upRight) 30` captures `25` and, since the
jumper is already a king, is NOT stopped by promotion-stop — `midJump`
pins the same side to continue from `30`, and the result is still valid. -/
theorem reachable_mid_jump_continuation :
    ValidState kingContinuesBoard = true
    ∧ isLegal kingContinuesBoard { fromSq := 21#5, dir := dirUpRight, isJump := true } = true
    ∧ apply kingContinuesBoard { fromSq := 21#5, dir := dirUpRight, isJump := true }
        = { blackMen := squareBit 30, whiteMen := squareBit 26, kings := squareBit 30
          , turn := .black, midJump := true, jumperSq := 30#5 }
    ∧ (apply kingContinuesBoard { fromSq := 21#5, dir := dirUpRight, isJump := true }).midJump = true
    ∧ ValidState (apply kingContinuesBoard { fromSq := 21#5, dir := dirUpRight, isJump := true }) = true := by
  decide

/-- King-row crowning reachability: `Transition.lean`'s `promotionStopBoard`
jump `21 →(upRight) 30` captures `25` and lands on Black's promotion rank,
crowning the piece (`kings` bit `30` set) and ending the turn immediately
even though a further capture of `26` is geometrically available — and the
crowned result is still valid. -/
theorem reachable_king_row_crowning :
    ValidState promotionStopBoard = true
    ∧ isLegal promotionStopBoard { fromSq := 21#5, dir := dirUpRight, isJump := true } = true
    ∧ apply promotionStopBoard { fromSq := 21#5, dir := dirUpRight, isJump := true }
        = { blackMen := squareBit 30, whiteMen := squareBit 26, kings := squareBit 30
          , turn := .white, midJump := false, jumperSq := 0#5 }
    ∧ testSquare (apply promotionStopBoard { fromSq := 21#5, dir := dirUpRight, isJump := true }).kings 30#5 = true
    ∧ ValidState (apply promotionStopBoard { fromSq := 21#5, dir := dirUpRight, isJump := true }) = true := by
  decide

/-!
## `perft(1..7)` (`docs/process.md` Stratum 2/5)

A reference move generator over `isLegal`/`apply`: `legalMoves` enumerates
every legal atomic move from a state (respecting mandatory capture and the
pinned mid-jump continuation square); `turnStep` threads atomic jumps
through a whole multi-jump turn via `BoardState.midJump` until the turn
ends; `oneTurnStates` is the list of board states reachable after exactly
one full turn; `perftFrontier` iterates that to produce the node count at
each depth (not deduplicated across transpositions — the standard
game-tree perft definition). `initialBoard` is the standard 12-against-12
English draughts starting position.

`perftLevelsEq` checks the resulting depths 1-7 counts against OEIS A133046
(`1, 7, 49, 302, 1469, 7361, 36768, 179740, …`, offset 0 so `a(1)..a(7)` are
exactly these seven depths) — a reference published independently of this
move generator, never a value obtained by running `legalMoves`/`apply`
themselves and pinning the output. `native_decide` compiles the computation
and checks it against that external constant; the kernel-checked proof
term records only the equality, not how it was computed.
-/

/-- Every square index `0`-`31` as a `BitVec 5`. -/
def allSquares : List (BitVec 5) := (List.range 32).map (BitVec.ofNat 5)

/-- The squares a move could possibly originate from this turn: only the
pinned mid-jump continuation square when `s.midJump`, else every square
the side to move occupies. -/
def candidateSquares (s : BoardState) : List (BitVec 5) :=
  if s.midJump then [s.jumperSq]
  else allSquares.filter (testSquare s.sideOccupancy)

/-- Every legal `AtomicMove` out of `s`: one `(square, direction)` candidate
per `candidateSquares`/`dirsFor` pair, tagged jump-or-quiet by the same
mandatory-capture rule `isLegal` itself checks, then filtered through
`isLegal` for the remaining geometric legality. -/
def legalMoves (s : BoardState) : List AtomicMove :=
  let mustJump := s.midJump || hasAnyJump s
  ((candidateSquares s).flatMap (fun sq =>
    (dirsFor s.turn (s.isKingAt sq)).map (fun d => AtomicMove.mk sq d mustJump)))
  |>.filter (isLegal s)

/-- Thread one atomic move at a time through a whole turn: while the
resulting state is still mid-jump (a further capture is pinned), recurse;
once it is not, the turn is over and `s'` is one of the turn's outcomes.
`fuel` bounds the recursion (a multi-jump chain is bounded by the board's
piece count, well under `32`). -/
def turnStep : Nat → BoardState → List BoardState
  | 0, _ => []
  | fuel+1, s =>
      (legalMoves s).flatMap (fun m =>
        let s' := apply s m
        if s'.midJump then turnStep fuel s' else [s'])

/-- Every board state reachable from `s` after exactly one full turn
(possibly several chained atomic jumps). -/
def oneTurnStates (s : BoardState) : List BoardState := turnStep 32 s

/-- Node counts after `1, 2, …, k` full turns from `frontier`, one full
turn's worth of `oneTurnStates` applied at each step; not deduplicated
across transpositions, matching the standard game-tree `perft` definition
(OEIS A133046's own "distinct move sequences", not "distinct positions"
— that is A133047). -/
def perftFrontier : Nat → List BoardState → List Nat
  | 0, _ => []
  | k+1, frontier =>
      let next := frontier.flatMap oneTurnStates
      next.length :: perftFrontier k next

/-- The standard 12-against-12 English draughts starting position: Black's
men on the low 12 squares, White's on the high 12, Black to move. -/
def initialBoard : BoardState :=
  { blackMen := 0x00000FFF#32
  , whiteMen := 0xFFF00000#32
  , kings := 0#32
  , turn := .black
  , midJump := false
  , jumperSq := 0#5 }

/-- `initialBoard` is itself `ValidState`: disjoint occupancy, `12` pieces
per side, no kings yet, and no piece already sitting on the opposing
promotion rank. -/
theorem initialBoard_valid : ValidState initialBoard = true := by decide

/-- `perft(1..7)` from `initialBoard` matches OEIS A133046's published
`a(1)..a(7)`. -/
theorem perftLevelsEq :
    perftFrontier 7 [initialBoard] = [7, 49, 302, 1469, 7361, 36768, 179740] := by
  native_decide

/-!
## Invariant soundness & `Diagonal.shift` geometric equivalence

Proves that `Invariant.lean`'s row-parity edge-masked `Diagonal.shift` matches
`Transition.lean`'s `stepTarget` on every `(Diagonal, square)` pair, that any
blocked Black-turn position with zero legal moves cannot satisfy `BlackClosure`,
and that a non-vacuous satisfiable `BitboardExpr` fortress satisfies `Safety`.
-/

/-- Map `Invariant.lean`'s `Diagonal` enum to `Transition.lean`'s 2-bit
direction code. -/
def Diagonal.toDir : Diagonal → BitVec 2
  | .northWest => dirUpLeft
  | .northEast => dirUpRight
  | .southWest => dirDownLeft
  | .southEast => dirDownRight

/-- Exact geometric equivalence between `Diagonal.shift` (`Invariant.lean`) and
`stepTarget` (`Transition.lean`) across all `4 × 32 = 128` `(d, sq)` pairs. -/
theorem diagonal_shift_eq_stepTarget (d : Diagonal) (sq : BitVec 5) :
    d.shift (squareBit sq) =
      match stepTarget d.toDir sq with
      | none => 0#32
      | some sq' => squareBit sq' := by
  cases d <;> (revert sq; decide)

/-- A blocked (zero-legal-move) Black-turn position cannot satisfy
`BlackClosure` under any step relation — making locked-position "draws"
unprovable by construction. -/
theorem blocked_state_cannot_satisfy_blackClosure
    (h : HybridProof) (Step : StepRel) (s : BoardState)
    (hvalid : ValidState s = true) (hinv : h.invariant s = true)
    (hturn : s.turn = .black) (hblocked : ∀ m s', ¬ Step s m s') :
    ¬ BlackClosure h Step := by
  intro hbc
  obtain ⟨s', hstep, _⟩ := hbc s hvalid hinv hturn
  exact hblocked (h.policy.select s) s' hstep

/-- Concrete non-vacuous `BitboardExpr` fortress satisfied by any valid board
with at least one Black piece. -/
def nonEmptyBlackFortress : BitboardExpr :=
  .notE (.isEmpty .blackMask)

/-- `nonEmptyBlackFortress` is satisfiable on a structurally valid board. -/
theorem nonEmptyBlackFortress_satisfiable :
    ∃ s, ValidState s = true ∧ nonEmptyBlackFortress.eval s = true :=
  ⟨initialBoard, initialBoard_valid, by decide⟩

/-- Every valid Black-turn state satisfying `nonEmptyBlackFortress` is safe
(`isLoss = false`), confirming `Safety` is provable for non-empty
`BitboardExpr` fortresses. -/
theorem nonEmptyBlackFortress_safety (π : PolicyExpr) :
    Safety { fortress := nonEmptyBlackFortress, policy := π, tablebase := fun _ => false } := by
  intro s _hvalid hinv hturn
  simp only [HybridProof.invariant, Bool.or_false, nonEmptyBlackFortress,
    BitboardExpr.eval, MaskExpr.eval, Bool.not_eq_true', beq_eq_false_iff_ne] at hinv
  simp [isLoss, BoardState.sideOccupancy, hturn, hinv]

end CheckersCore

#print axioms CheckersCore.apply_preserves_ValidState
#print axioms CheckersCore.reachable_quiet_step
#print axioms CheckersCore.reachable_single_jump
#print axioms CheckersCore.reachable_mid_jump_continuation
#print axioms CheckersCore.reachable_king_row_crowning
#print axioms CheckersCore.initialBoard_valid
#print axioms CheckersCore.perftLevelsEq
#print axioms CheckersCore.diagonal_shift_eq_stepTarget
#print axioms CheckersCore.blocked_state_cannot_satisfy_blackClosure
#print axioms CheckersCore.nonEmptyBlackFortress_satisfiable
#print axioms CheckersCore.nonEmptyBlackFortress_safety
