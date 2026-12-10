import Std.Tactic.BVDecide
import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant
import CheckersCore.Theorems

/-!
# `CheckersProofs.Full4pcCore`

Core formal machinery for the full 4-piece English draughts certification:

1. **Exact 180-degree board symmetry** (`flipSq`, `flipDir`, `flipMask180`,
   `flipBoard`, `flipMove`) with kernel-checked proofs of involutivity and
   commutation with `ValidState`, `stepTarget`, `jumpTarget`, `isLegal`, and
   `apply`.
2. **`SymmetryDrawTheorem`**: lifts any Black non-loss certificate
   `(I_B, pi_B)` satisfying `Safety ∧ BlackClosure ∧ WhiteClosure` to a
   symmetric White non-loss certificate `(I_W, pi_W)` where
   `I_W s := I_B (flipBoard s)` and `pi_W s := flipMove (pi_B (flipBoard s))`,
   proving that any state satisfying `I_B s = true ∧ I_W s = true` is a
   game-theoretic draw (non-losing for both sides).
3. **Symbolic bitboard shift & outer-rim uncapturability**: `shDir` matching
   `Diagonal.shift` and `dcBoth_uncapturable_sym`, proving via `bv_decide` that
   no White configuration of any piece count can capture any Black piece inside
   `dcBoth = {0, 4, 27, 31}`.
4. **Symbolic 4-piece double-corner fortress `fDc4pc`** (`2K vs ≤2` in
   `dcA + dcB` with at least one double corner free of White pieces, `1K vs 1`
   in `dcA`/`dcB` outside the guard zone, plus post-capture won states) and
   `fDc4pc_nonvacuous` witnessed on a real 4-piece `2K vs 2K` board.
-/

namespace CheckersProofs.Full4pcCore

open CheckersCore

/-!
## 1. Exact 180-degree board symmetry
-/

/-- 180-degree square rotation `(r, c) ↦ (7 - r, 7 - c)` on the 32 dark
squares (`0 ↔ 31`, `4 ↔ 27`, etc.). -/
def flipSq (sq : BitVec 5) : BitVec 5 := 31#5 - sq

/-- 180-degree diagonal direction inversion: `dirUpLeft (0) ↔ dirDownRight (3)`
and `dirUpRight (1) ↔ dirDownLeft (2)`. -/
def flipDir (d : BitVec 2) : BitVec 2 := 3#2 - d

/-- Exact 32-bit reversal (`bit i ↔ bit (31 - i)`), implemented via 5 masked
bit-swap stages so `bv_decide` reduces bitvector identities immediately. -/
def flipMask180 (m : BitVec 32) : BitVec 32 :=
  let m1 := ((m &&& 0x55555555#32) <<< 1) ||| ((m &&& 0xAAAAAAAA#32) >>> 1)
  let m2 := ((m1 &&& 0x33333333#32) <<< 2) ||| ((m1 &&& 0xCCCCCCCC#32) >>> 2)
  let m3 := ((m2 &&& 0x0F0F0F0F#32) <<< 4) ||| ((m2 &&& 0xF0F0F0F0#32) >>> 4)
  let m4 := ((m3 &&& 0x00FF00FF#32) <<< 8) ||| ((m3 &&& 0xFF00FF00#32) >>> 8)
  (m4 <<< 16) ||| (m4 >>> 16)

/-- 180-degree board symmetry swapping Black ↔ White and rotating every square
by `flipMask180`. Preserves canonical `jumperSq = 0#5` when `midJump = false`
so `ValidState` is preserved identically. -/
def flipBoard (s : BoardState) : BoardState :=
  { blackMen := flipMask180 s.whiteMen
  , whiteMen := flipMask180 s.blackMen
  , kings    := flipMask180 s.kings
  , turn     := flipSide s.turn
  , midJump  := s.midJump
  , jumperSq := if s.midJump then flipSq s.jumperSq else s.jumperSq }

/-- 180-degree rotation of an `AtomicMove`. -/
def flipMove (m : AtomicMove) : AtomicMove :=
  { fromSq := flipSq m.fromSq
  , dir    := flipDir m.dir
  , isJump := m.isJump }

private theorem flipSq_involutive (sq : BitVec 5) : flipSq (flipSq sq) = sq := by
  unfold flipSq; bv_decide

private theorem flipDir_involutive (d : BitVec 2) : flipDir (flipDir d) = d := by
  unfold flipDir; bv_decide

private theorem flipSide_involutive (t : Side) : flipSide (flipSide t) = t := by
  cases t <;> rfl

theorem flipMask180_involutive (m : BitVec 32) : flipMask180 (flipMask180 m) = m := by
  unfold flipMask180; bv_decide

theorem flipBoard_involutive (s : BoardState) : flipBoard (flipBoard s) = s := by
  cases s with
  | mk bm wm kg t mj jsq =>
    cases mj <;> simp [flipBoard, flipMask180_involutive, flipSide_involutive, flipSq_involutive]

private theorem flipMask180_and (a b : BitVec 32) :
    flipMask180 (a &&& b) = flipMask180 a &&& flipMask180 b := by
  unfold flipMask180; bv_decide

private theorem flipMask180_or (a b : BitVec 32) :
    flipMask180 (a ||| b) = flipMask180 a ||| flipMask180 b := by
  unfold flipMask180; bv_decide

private theorem flipMask180_not (a : BitVec 32) :
    flipMask180 (~~~a) = ~~~(flipMask180 a) := by
  unfold flipMask180; bv_decide

private theorem flipMask180_eq_zero_iff (a : BitVec 32) :
    (flipMask180 a == 0#32) = (a == 0#32) := by
  unfold flipMask180; bv_decide

private theorem testSquare_blackPromo_flip (sq : BitVec 5) :
    testSquare blackPromotionRank (flipSq sq) = testSquare whitePromotionRank sq := by
  revert sq; decide

private theorem testSquare_whitePromo_flip (sq : BitVec 5) :
    testSquare whitePromotionRank (flipSq sq) = testSquare blackPromotionRank sq := by
  revert sq; decide

private theorem flipMask180_squareBit (sq : BitVec 5) :
    flipMask180 (squareBit sq) = squareBit (flipSq sq) := by
  revert sq; decide

private theorem testSquare_flipMask180 (m : BitVec 32) (sq : BitVec 5) :
    testSquare (flipMask180 m) (flipSq sq) = testSquare m sq := by
  unfold testSquare flipMask180 flipSq; bv_decide

private theorem testSquare_flipMask180_eq (m : BitVec 32) (sq : BitVec 5) :
    testSquare (flipMask180 m) sq = testSquare m (flipSq sq) := by
  unfold testSquare flipMask180 flipSq; bv_decide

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

private theorem getLsb_flipMask180 (m : BitVec 32) (i : Fin 32) :
    (flipMask180 m).getLsb i = m.getLsb ⟨31 - i.val, by omega⟩ := by
  have h1 : (flipMask180 m).getLsb i = testSquare (flipMask180 m) (BitVec.ofNat 5 i.val) := by
    rw [testSquare_eq_getLsbD]
    have hmod : (BitVec.ofNat 5 i.val).toNat = i.val := by
      have hi : i.val < 32 := i.isLt
      simp
    rw [hmod]
    rfl
  have h2 : m.getLsb ⟨31 - i.val, by omega⟩ = testSquare m (flipSq (BitVec.ofNat 5 i.val)) := by
    rw [testSquare_eq_getLsbD]
    have hmod : (flipSq (BitVec.ofNat 5 i.val)).toNat = 31 - i.val := by
      unfold flipSq
      have hi : i.val < 32 := i.isLt
      simp [BitVec.toNat_sub]; omega
    rw [hmod]
    rfl
  rw [h1, h2, testSquare_flipMask180_eq]

private theorem foldl_add_reverse {α : Type} (l : List α) (f : α → Nat) :
    l.reverse.foldl (fun acc x => acc + f x) 0 = l.foldl (fun acc x => acc + f x) 0 := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.reverse_cons, List.foldl_append, List.foldl_cons, List.foldl_nil]
    rw [ih, CheckersCore.List.foldl_add_const xs f (0 + f x)]
    omega

private theorem finRange32_rev_eq :
    (List.finRange 32).map (fun i : Fin 32 => (⟨31 - i.val, by omega⟩ : Fin 32))
      = (List.finRange 32).reverse := by
  decide

private theorem popcount32_flipMask180 (m : BitVec 32) :
    popcount32 (flipMask180 m) = popcount32 m := by
  unfold popcount32
  have hfun :
      (fun acc (i : Fin 32) => acc + if (flipMask180 m).getLsb i then 1 else 0)
        = (fun acc (i : Fin 32) => acc + if m.getLsb ⟨31 - i.val, by omega⟩ then 1 else 0) := by
    funext acc i
    rw [getLsb_flipMask180]
  rw [hfun]
  have hmap :
      (List.finRange 32).foldl
          (fun acc (i : Fin 32) => acc + if m.getLsb ⟨31 - i.val, by omega⟩ then 1 else 0) 0
        = ((List.finRange 32).map (fun i : Fin 32 => (⟨31 - i.val, by omega⟩ : Fin 32))).foldl
            (fun acc (i : Fin 32) => acc + if m.getLsb i then 1 else 0) 0 := by
    rw [List.foldl_map]
  rw [hmap, finRange32_rev_eq, foldl_add_reverse]

private theorem flipBoard_sideOccupancy (s : BoardState) :
    (flipBoard s).sideOccupancy = flipMask180 s.sideOccupancy := by
  cases s with
  | mk bm wm kg t mj jsq =>
    cases t <;> rfl

private theorem flipBoard_opponentOccupancy (s : BoardState) :
    (flipBoard s).opponentOccupancy = flipMask180 s.opponentOccupancy := by
  cases s with
  | mk bm wm kg t mj jsq =>
    cases t <;> rfl

private theorem flipBoard_occupied (s : BoardState) :
    (flipBoard s).occupied = flipMask180 s.occupied := by
  cases s with
  | mk bm wm kg t mj jsq =>
    simp [flipBoard, BoardState.occupied, flipMask180_or, BitVec.or_comm]

private theorem flipBoard_isKingAt (s : BoardState) (sq : BitVec 5) :
    (flipBoard s).isKingAt (flipSq sq) = s.isKingAt sq := by
  simp [BoardState.isKingAt, flipBoard, testSquare_flipMask180]

theorem flipBoard_preserves_ValidState (s : BoardState) :
    ValidState (flipBoard s) = ValidState s := by
  cases s with
  | mk bm wm kg t mj jsq =>
    unfold ValidState
    have hdisj : ((flipMask180 wm &&& flipMask180 bm) == 0#32) = ((bm &&& wm) == 0#32) := by
      unfold flipMask180; bv_decide
    have hkg :
        ((flipMask180 kg &&& ~~~(flipMask180 wm ||| flipMask180 bm)) == 0#32)
          = ((kg &&& ~~~(bm ||| wm)) == 0#32) := by
      unfold flipMask180; bv_decide
    have hbpr :
        (((flipMask180 wm &&& ~~~flipMask180 kg) &&& blackPromotionRank) == 0#32)
          = (((wm &&& ~~~kg) &&& whitePromotionRank) == 0#32) := by
      unfold flipMask180 blackPromotionRank whitePromotionRank; bv_decide
    have hwpr :
        (((flipMask180 bm &&& ~~~flipMask180 kg) &&& whitePromotionRank) == 0#32)
          = (((bm &&& ~~~kg) &&& blackPromotionRank) == 0#32) := by
      unfold flipMask180 blackPromotionRank whitePromotionRank; bv_decide
    have hpcW : popcount32 (flipMask180 wm) = popcount32 wm := popcount32_flipMask180 wm
    have hpcB : popcount32 (flipMask180 bm) = popcount32 bm := popcount32_flipMask180 bm
    have hside :
        testSquare (flipBoard { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := mj, jumperSq := jsq }).sideOccupancy (flipSq jsq)
          = testSquare (BoardState.sideOccupancy { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := mj, jumperSq := jsq }) jsq := by
      rw [flipBoard_sideOccupancy, testSquare_flipMask180]
    cases mj with
    | false =>
      simp only [flipBoard, Bool.false_eq_true, ite_false, hdisj, hkg, hbpr, hwpr, hpcW, hpcB,
        Bool.not_false, Bool.true_or, Bool.false_or, Bool.true_and]
      cases ((bm &&& wm) == 0#32) <;>
        cases (Nat.ble (popcount32 bm) 12) <;>
        cases (Nat.ble (popcount32 wm) 12) <;>
        cases ((kg &&& ~~~(bm ||| wm)) == 0#32) <;>
        cases (((bm &&& ~~~kg) &&& blackPromotionRank) == 0#32) <;>
        cases (((wm &&& ~~~kg) &&& whitePromotionRank) == 0#32) <;>
        cases (jsq == 0#5) <;> rfl
    | true =>
      simp only [flipBoard, ite_true] at hside ⊢
      simp only [hdisj, hkg, hbpr, hwpr, hpcW, hpcB, hside, Bool.not_true, Bool.false_or,
        Bool.true_or, Bool.and_true]
      cases ((bm &&& wm) == 0#32) <;>
        cases (Nat.ble (popcount32 bm) 12) <;>
        cases (Nat.ble (popcount32 wm) 12) <;>
        cases ((kg &&& ~~~(bm ||| wm)) == 0#32) <;>
        cases (((bm &&& ~~~kg) &&& blackPromotionRank) == 0#32) <;>
        cases (((wm &&& ~~~kg) &&& whitePromotionRank) == 0#32) <;>
        cases (testSquare (BoardState.sideOccupancy { blackMen := bm, whiteMen := wm, kings := kg, turn := t, midJump := true, jumperSq := jsq }) jsq) <;>
        rfl

theorem flipBoard_preserves_stepTarget (d : BitVec 2) (sq : BitVec 5) :
    stepTarget (flipDir d) (flipSq sq) = (stepTarget d sq).map flipSq := by
  revert d sq; decide

theorem flipBoard_preserves_jumpTarget (d : BitVec 2) (sq : BitVec 5) :
    jumpTarget (flipDir d) (flipSq sq) =
      (jumpTarget d sq).map (fun p => (flipSq p.1, flipSq p.2)) := by
  revert d sq; decide

private theorem dirsFor_flip_contains (side : Side) (isKing : Bool) (d : BitVec 2) :
    (dirsFor (flipSide side) isKing).contains (flipDir d) = (dirsFor side isKing).contains d := by
  cases side <;> cases isKing <;> (revert d; decide)

private theorem canJumpFrom_flipBoard (s : BoardState) (sq : BitVec 5) :
    canJumpFrom (flipBoard s) (flipSq sq) = canJumpFrom s sq := by
  unfold canJumpFrom
  rw [flipBoard_isKingAt, flipBoard_opponentOccupancy, flipBoard_occupied]
  apply Bool.eq_iff_iff.mpr
  simp only [List.any_eq_true]
  have hmem : ∀ (side : Side) (isKing : Bool) (d : BitVec 2),
      d ∈ dirsFor (flipSide side) isKing ↔ flipDir d ∈ dirsFor side isKing := by
    intro side isKing d
    have hc := dirsFor_flip_contains side isKing (flipDir d)
    rw [flipDir_involutive] at hc
    simpa [List.contains_iff_mem] using hc
  constructor
  · rintro ⟨d, hd, hj⟩
    refine ⟨flipDir d, (hmem s.turn (s.isKingAt sq) d).mp hd, ?_⟩
    have hjt := flipBoard_preserves_jumpTarget (flipDir d) sq
    rw [flipDir_involutive] at hjt
    rw [hjt] at hj
    cases hres : jumpTarget (flipDir d) sq with
    | none => simp [hres] at hj
    | some p =>
      rcases p with ⟨mid, land⟩
      simp only [hres, Option.map_some, testSquare_flipMask180] at hj
      exact hj
  · rintro ⟨d, hd, hj⟩
    refine ⟨flipDir d, ?_, ?_⟩
    · have hturn : (flipBoard s).turn = flipSide s.turn := rfl
      rw [hturn, hmem, flipDir_involutive]
      exact hd
    · rw [flipBoard_preserves_jumpTarget]
      cases hres : jumpTarget d sq with
      | none => simp [hres] at hj
      | some p =>
        rcases p with ⟨mid, land⟩
        simp only [hres, Option.map_some, testSquare_flipMask180] at hj ⊢
        exact hj

private theorem mem_range32_map (sq : BitVec 5) :
    sq ∈ (List.range 32).map (BitVec.ofNat 5) := by
  refine List.mem_map.mpr ⟨sq.toNat, List.mem_range.mpr sq.isLt, ?_⟩
  simp

private theorem hasAnyJump_flipBoard (s : BoardState) :
    hasAnyJump (flipBoard s) = hasAnyJump s := by
  unfold hasAnyJump BoardState.jumperCandidates
  have hmj_flip : (flipBoard s).midJump = s.midJump := rfl
  rw [hmj_flip]
  cases hmj : s.midJump
  · simp only [Bool.false_eq_true, ite_false]
    apply Bool.eq_iff_iff.mpr
    simp only [List.any_eq_true, List.mem_filter]
    constructor
    · rintro ⟨sq, ⟨_, hocc⟩, hcj⟩
      refine ⟨flipSq sq, ⟨mem_range32_map _, ?_⟩, ?_⟩
      · rw [flipBoard_sideOccupancy, testSquare_flipMask180_eq] at hocc
        exact hocc
      · have h := canJumpFrom_flipBoard s (flipSq sq)
        rw [flipSq_involutive] at h
        rwa [← h]
    · rintro ⟨sq, ⟨_, hocc⟩, hcj⟩
      refine ⟨flipSq sq, ⟨mem_range32_map _, ?_⟩, ?_⟩
      · rw [flipBoard_sideOccupancy, testSquare_flipMask180]
        exact hocc
      · rwa [canJumpFrom_flipBoard]
  · simp only [ite_true, List.any_cons, List.any_nil, Bool.or_false]
    have hjsq : (flipBoard s).jumperSq = flipSq s.jumperSq := by
      simp [flipBoard, hmj]
    rw [hjsq, canJumpFrom_flipBoard]

private theorem flipSq_beq (a b : BitVec 5) : (flipSq a == flipSq b) = (a == b) := by
  unfold flipSq; bv_decide

theorem flipBoard_preserves_isLegal (s : BoardState) (m : AtomicMove) :
    isLegal (flipBoard s) (flipMove m) = isLegal s m := by
  cases m with
  | mk fromSq dir isJump =>
    unfold isLegal
    simp only [flipMove]
    rw [flipBoard_sideOccupancy, flipBoard_opponentOccupancy, flipBoard_occupied,
      flipBoard_isKingAt, hasAnyJump_flipBoard, testSquare_flipMask180]
    have hdirs : (dirsFor (flipBoard s).turn (s.isKingAt fromSq)).contains (flipDir dir)
        = (dirsFor s.turn (s.isKingAt fromSq)).contains dir :=
      dirsFor_flip_contains s.turn (s.isKingAt fromSq) dir
    rw [hdirs]
    have hmid :
        (if (flipBoard s).midJump then flipSq fromSq == (flipBoard s).jumperSq && isJump
         else !hasAnyJump s || isJump)
        =
        (if s.midJump then fromSq == s.jumperSq && isJump
         else !hasAnyJump s || isJump) := by
      cases hmj : s.midJump
      · simp [flipBoard, hmj]
      · simp [flipBoard, hmj, flipSq_beq]
    rw [hmid]
    clear hmid
    cases isJump
    · simp only [Bool.false_eq_true, ite_false]
      rw [flipBoard_preserves_stepTarget]
      cases stepTarget dir fromSq with
      | none => rfl
      | some land => simp [testSquare_flipMask180]
    · simp only [ite_true]
      rw [flipBoard_preserves_jumpTarget]
      cases jumpTarget dir fromSq with
      | none => rfl
      | some p =>
        rcases p with ⟨mid, land⟩
        simp [testSquare_flipMask180]

private theorem apply_jump_kings_flip (k : BitVec 32) (f c l : BitVec 5) (cond : Bool) :
    (if cond then
       ((flipMask180 k &&& ~~~squareBit (flipSq f)) &&& ~~~squareBit (flipSq c)) ||| squareBit (flipSq l)
     else
       (flipMask180 k &&& ~~~squareBit (flipSq f)) &&& ~~~squareBit (flipSq c))
    =
    flipMask180
      (if cond then ((k &&& ~~~squareBit f) &&& ~~~squareBit c) ||| squareBit l
       else (k &&& ~~~squareBit f) &&& ~~~squareBit c) := by
  cases cond <;> simp [flipMask180_and, flipMask180_or, flipMask180_not, flipMask180_squareBit]

private theorem apply_jump_cont_flip
    (s1 : BoardState) (landSq : BitVec 5) (justPromoted : Bool) :
    (if !justPromoted && canJumpFrom (flipBoard s1) (flipSq landSq) then
       { flipBoard s1 with midJump := true, jumperSq := flipSq landSq }
     else
       { flipBoard s1 with midJump := false, turn := flipSide (flipBoard s1).turn, jumperSq := 0#5 })
    =
    flipBoard
      (if !justPromoted && canJumpFrom s1 landSq then
         { s1 with midJump := true, jumperSq := landSq }
       else
         { s1 with midJump := false, turn := flipSide s1.turn, jumperSq := 0#5 }) := by
  rw [canJumpFrom_flipBoard]
  cases (!justPromoted && canJumpFrom s1 landSq) <;>
    simp [flipBoard, flipSide_involutive]

theorem flipBoard_preserves_apply (s : BoardState) (m : AtomicMove) :
    apply (flipBoard s) (flipMove m) = flipBoard (apply s m) := by
  cases s with
  | mk bm wm kg t mj jsq =>
    cases m with
    | mk fromSq dir isJump =>
      unfold apply
      simp only [flipMove, flipBoard_isKingAt]
      cases isJump
      · -- quiet move
        simp only [Bool.false_eq_true, ite_false]
        rw [flipBoard_preserves_stepTarget]
        cases stepTarget dir fromSq with
        | none => rfl
        | some landSq =>
          simp only [Option.map_some]
          cases t
          all_goals
            simp only [flipBoard, flipSide,
              testSquare_blackPromo_flip, testSquare_whitePromo_flip]
            split <;>
              simp [flipMask180_and, flipMask180_or, flipMask180_not, flipMask180_squareBit]
      · -- jump move
        simp only [ite_true]
        rw [flipBoard_preserves_jumpTarget]
        cases jumpTarget dir fromSq with
        | none => rfl
        | some p =>
          rcases p with ⟨capturedSq, landSq⟩
          simp only [Option.map_some]
          cases t
          · -- black jump
            dsimp only
            simp only [flipBoard, flipSide, testSquare_whitePromo_flip, apply_jump_kings_flip]
            have hbm_eq :
                flipMask180 wm &&& ~~~squareBit (flipSq capturedSq)
                  = flipMask180 (wm &&& ~~~squareBit capturedSq) := by
              simp [flipMask180_and, flipMask180_not, flipMask180_squareBit]
            have hwm_eq :
                (flipMask180 bm &&& ~~~squareBit (flipSq fromSq)) ||| squareBit (flipSq landSq)
                  = flipMask180 ((bm &&& ~~~squareBit fromSq) ||| squareBit landSq) := by
              simp [flipMask180_and, flipMask180_or, flipMask180_not, flipMask180_squareBit]
            rw [hbm_eq, hwm_eq]
            exact apply_jump_cont_flip
              { blackMen := (bm &&& ~~~squareBit fromSq) ||| squareBit landSq
              , whiteMen := wm &&& ~~~squareBit capturedSq
              , kings := if BoardState.isKingAt { blackMen := bm, whiteMen := wm, kings := kg, turn := .black, midJump := mj, jumperSq := jsq } fromSq || testSquare blackPromotionRank landSq then
                           ((kg &&& ~~~squareBit fromSq) &&& ~~~squareBit capturedSq) ||| squareBit landSq
                         else (kg &&& ~~~squareBit fromSq) &&& ~~~squareBit capturedSq
              , turn := .black, midJump := mj, jumperSq := jsq }
              landSq
              (testSquare blackPromotionRank landSq && !BoardState.isKingAt { blackMen := bm, whiteMen := wm, kings := kg, turn := .black, midJump := mj, jumperSq := jsq } fromSq)
          · -- white jump
            dsimp only
            simp only [flipBoard, flipSide, testSquare_blackPromo_flip, apply_jump_kings_flip]
            have hbm_eq :
                (flipMask180 wm &&& ~~~squareBit (flipSq fromSq)) ||| squareBit (flipSq landSq)
                  = flipMask180 ((wm &&& ~~~squareBit fromSq) ||| squareBit landSq) := by
              simp [flipMask180_and, flipMask180_or, flipMask180_not, flipMask180_squareBit]
            have hwm_eq :
                flipMask180 bm &&& ~~~squareBit (flipSq capturedSq)
                  = flipMask180 (bm &&& ~~~squareBit capturedSq) := by
              simp [flipMask180_and, flipMask180_not, flipMask180_squareBit]
            rw [hbm_eq, hwm_eq]
            exact apply_jump_cont_flip
              { blackMen := bm &&& ~~~squareBit capturedSq
              , whiteMen := (wm &&& ~~~squareBit fromSq) ||| squareBit landSq
              , kings := if BoardState.isKingAt { blackMen := bm, whiteMen := wm, kings := kg, turn := .white, midJump := mj, jumperSq := jsq } fromSq || testSquare whitePromotionRank landSq then
                           ((kg &&& ~~~squareBit fromSq) &&& ~~~squareBit capturedSq) ||| squareBit landSq
                         else (kg &&& ~~~squareBit fromSq) &&& ~~~squareBit capturedSq
              , turn := .white, midJump := mj, jumperSq := jsq }
              landSq
              (testSquare whitePromotionRank landSq && !BoardState.isKingAt { blackMen := bm, whiteMen := wm, kings := kg, turn := .white, midJump := mj, jumperSq := jsq } fromSq)

/-!
## 2. `SymmetryDrawTheorem`
-/

/-- Concrete one-ply step relation over `CheckersCore.Transition`. -/
def ConcreteStep : StepRel := fun s m s' => isLegal s m = true ∧ apply s m = s'

/-- Mirror an invariant `I` across the 180-degree board symmetry. -/
def flipInvariant (I : BoardState → Bool) : BoardState → Bool :=
  fun s => I (flipBoard s)

/-- Mirror a Skolem move-selector `pi` across the 180-degree board symmetry. -/
def flipPolicy (pi : BoardState → AtomicMove) : BoardState → AtomicMove :=
  fun s => flipMove (pi (flipBoard s))

/-- Black non-loss certificate (`Safety ∧ BlackClosure ∧ WhiteClosure`) for an
arbitrary predicate `I : BoardState → Bool` and Skolem selector
`pi : BoardState → AtomicMove` over `ConcreteStep`. -/
def BlackNonLoss (I : BoardState → Bool) (pi : BoardState → AtomicMove) : Prop :=
  (∀ s, ValidState s = true → (s.midJump = true → ∃ m s', ConcreteStep s m s') →
    I s = true → s.turn = .black →
    ¬ isLoss s = true ∧ ∃ m s', ConcreteStep s m s')
  ∧
  (∀ s, ValidState s = true → (s.midJump = true → ∃ m s', ConcreteStep s m s') →
    I s = true → s.turn = .black →
    ∃ s', ConcreteStep s (pi s) s' ∧ I s' = true)
  ∧
  (∀ s m s', ValidState s = true → (s.midJump = true → ∃ m s', ConcreteStep s m s') →
    I s = true → s.turn = .white →
    ConcreteStep s m s' → I s' = true)

/-- Symmetric White non-loss certificate for `(I, pi)` over `ConcreteStep`:
White-turn safety, existential White Skolem closure, and universal Black reply
closure. -/
def WhiteNonLoss (I : BoardState → Bool) (pi : BoardState → AtomicMove) : Prop :=
  (∀ s, ValidState s = true → (s.midJump = true → ∃ m s', ConcreteStep s m s') →
    I s = true → s.turn = .white →
    ¬ isLoss s = true ∧ ∃ m s', ConcreteStep s m s')
  ∧
  (∀ s, ValidState s = true → (s.midJump = true → ∃ m s', ConcreteStep s m s') →
    I s = true → s.turn = .white →
    ∃ s', ConcreteStep s (pi s) s' ∧ I s' = true)
  ∧
  (∀ s m s', ValidState s = true → (s.midJump = true → ∃ m s', ConcreteStep s m s') →
    I s = true → s.turn = .black →
    ConcreteStep s m s' → I s' = true)

/-- Any `HybridProof` satisfying `CheckersCore.Invariant`'s `Safety`,
`BlackClosure`, and `WhiteClosure` induces a `BlackNonLoss` certificate. -/
theorem blackNonLoss_of_hybridProof (h : HybridProof)
    (hsafe : Safety h ConcreteStep)
    (hbc : BlackClosure h ConcreteStep isLegal)
    (hwc : WhiteClosure h ConcreteStep) :
    BlackNonLoss h.invariant (h.policy.select isLegal) :=
  ⟨hsafe, hbc, hwc⟩

/-- A board state `s` is a proven game-theoretic draw when both Black and White
possess verified non-loss certificates containing `s`. -/
def IsProvenDraw (s : BoardState) : Prop :=
  ∃ (I_B : BoardState → Bool) (pi_B : BoardState → AtomicMove)
    (I_W : BoardState → Bool) (pi_W : BoardState → AtomicMove),
    BlackNonLoss I_B pi_B ∧ WhiteNonLoss I_W pi_W ∧
    I_B s = true ∧ I_W s = true

private theorem flipBoard_preserves_isLoss (s : BoardState) :
    isLoss (flipBoard s) = isLoss s := by
  unfold isLoss
  rw [flipBoard_sideOccupancy, flipMask180_eq_zero_iff]

private theorem flipBoard_preserves_ConcreteStep (s : BoardState) (m : AtomicMove) (s' : BoardState) :
    ConcreteStep (flipBoard s) (flipMove m) (flipBoard s') ↔ ConcreteStep s m s' := by
  unfold ConcreteStep
  rw [flipBoard_preserves_isLegal, flipBoard_preserves_apply]
  constructor
  · rintro ⟨hl, ha⟩
    refine ⟨hl, ?_⟩
    have := congrArg flipBoard ha
    simpa [flipBoard_involutive] using this
  · rintro ⟨hl, ha⟩
    exact ⟨hl, by rw [ha]⟩

private theorem flipBoard_midJumpGuard (s : BoardState)
    (h : s.midJump = true → ∃ m s', ConcreteStep s m s') :
    (flipBoard s).midJump = true → ∃ m s', ConcreteStep (flipBoard s) m s' := by
  intro hmj
  have hmj' : s.midJump = true := hmj
  obtain ⟨m, s', hstep⟩ := h hmj'
  exact ⟨flipMove m, flipBoard s', (flipBoard_preserves_ConcreteStep s m s').mpr hstep⟩

/-- `SymmetryDrawTheorem`: given any `I_B` and `pi_B` proving `BlackNonLoss`,
`I_W s := I_B (flipBoard s)` and `pi_W s := flipMove (pi_B (flipBoard s))`
satisfy symmetric `WhiteNonLoss`, so every state with `I_B s = true ∧ I_W s = true`
is a proven game-theoretic draw (`IsProvenDraw s`). -/
theorem SymmetryDrawTheorem
    (I_B : BoardState → Bool) (pi_B : BoardState → AtomicMove)
    (hB : BlackNonLoss I_B pi_B) :
    WhiteNonLoss (flipInvariant I_B) (flipPolicy pi_B) ∧
    (∀ s, I_B s = true → flipInvariant I_B s = true → IsProvenDraw s) := by
  obtain ⟨hSafeB, hBlackB, hWhiteB⟩ := hB
  have hW : WhiteNonLoss (flipInvariant I_B) (flipPolicy pi_B) := by
    refine ⟨?_, ?_, ?_⟩
    · -- Symmetric White safety
      intro s hv hmj hinv ht
      have hv' : ValidState (flipBoard s) = true := by
        rwa [flipBoard_preserves_ValidState]
      have hmj' := flipBoard_midJumpGuard s hmj
      have ht' : (flipBoard s).turn = .black := by
        simp [flipBoard, ht, flipSide]
      obtain ⟨hnotloss, m, s', hstep⟩ := hSafeB (flipBoard s) hv' hmj' hinv ht'
      refine ⟨?_, flipMove m, flipBoard s', ?_⟩
      · rwa [← flipBoard_preserves_isLoss]
      · have hstep' := (flipBoard_preserves_ConcreteStep (flipBoard s) m s').mpr hstep
        simpa [flipBoard_involutive] using hstep'
    · -- Symmetric White Skolem closure
      intro s hv hmj hinv ht
      have hv' : ValidState (flipBoard s) = true := by
        rwa [flipBoard_preserves_ValidState]
      have hmj' := flipBoard_midJumpGuard s hmj
      have ht' : (flipBoard s).turn = .black := by
        simp [flipBoard, ht, flipSide]
      obtain ⟨s', hstep, hinv'⟩ := hBlackB (flipBoard s) hv' hmj' hinv ht'
      refine ⟨flipBoard s', ?_, ?_⟩
      · have hstep' := (flipBoard_preserves_ConcreteStep (flipBoard s) (pi_B (flipBoard s)) s').mpr hstep
        simpa [flipBoard_involutive, flipPolicy] using hstep'
      · simpa [flipInvariant, flipBoard_involutive] using hinv'
    · -- Symmetric Black reply closure
      intro s m s' hv hmj hinv ht hstep
      have hv' : ValidState (flipBoard s) = true := by
        rwa [flipBoard_preserves_ValidState]
      have hmj' := flipBoard_midJumpGuard s hmj
      have ht' : (flipBoard s).turn = .white := by
        simp [flipBoard, ht, flipSide]
      have hstep' : ConcreteStep (flipBoard s) (flipMove m) (flipBoard s') :=
        (flipBoard_preserves_ConcreteStep s m s').mpr hstep
      exact hWhiteB (flipBoard s) (flipMove m) (flipBoard s') hv' hmj' hinv ht' hstep'
  refine ⟨hW, ?_⟩
  intro s hIB hIW
  exact ⟨I_B, pi_B, flipInvariant I_B, flipPolicy pi_B, ⟨hSafeB, hBlackB, hWhiteB⟩, hW, hIB, hIW⟩

/-!
## 3. Symbolic bitboard shift `shDir` and outer-rim uncapturability
-/

/-- Double-corner A (`{0, 4}`). -/
def dcA : BitVec 32 := squareBit 0 ||| squareBit 4

/-- Double-corner B (`{27, 31}`). -/
def dcB : BitVec 32 := squareBit 27 ||| squareBit 31

/-- Both double corners combined (`{0, 4, 27, 31}`). -/
def dcBoth : BitVec 32 := dcA ||| dcB

/-- Guard zone around `dcA`: `dcA` plus its 1-step neighbors `{5, 8}` and
2-step jump-landing squares `{9, 13}`. -/
def dcAGuard : BitVec 32 :=
  dcA ||| squareBit 5 ||| squareBit 8 ||| squareBit 9 ||| squareBit 13

/-- Guard zone around `dcB`: exact 180-degree flip of `dcAGuard`
(`{27, 31, 26, 23, 22, 18}`). -/
def dcBGuard : BitVec 32 :=
  dcB ||| squareBit 26 ||| squareBit 23 ||| squareBit 22 ||| squareBit 18

/-- Direction-indexed edge-masked diagonal bitboard shift matching
`CheckersCore.Diagonal.shift` (`0=NW, 1=NE, 2=SW, 3=SE`). -/
def shDir (d : BitVec 2) (b : BitVec 32) : BitVec 32 :=
  if d == 0#2 then
    ((b &&& 0x0F0F0F0F#32) <<< 4) ||| ((b &&& 0x00E0E0E0#32) <<< 3)
  else if d == 1#2 then
    ((b &&& 0x07070707#32) <<< 5) ||| ((b &&& 0x00F0F0F0#32) <<< 4)
  else if d == 2#2 then
    ((b &&& 0x0F0F0F00#32) >>> 4) ||| ((b &&& 0xE0E0E0E0#32) >>> 5)
  else
    ((b &&& 0x07070700#32) >>> 3) ||| ((b &&& 0xF0F0F0F0#32) >>> 4)

/-- Exact equality between `shDir` and `CheckersCore.Diagonal.shift`. -/
theorem shDir_eq_diagonal_shift (d : Diagonal) (b : BitVec 32) :
    shDir d.toDir b = d.shift b := by
  cases d <;> rfl

/-- `shDir` commutes with 180-degree board rotation. -/
theorem shDir_flipMask180 (d : BitVec 2) (b : BitVec 32) :
    shDir (flipDir d) (flipMask180 b) = flipMask180 (shDir d b) := by
  unfold shDir flipDir flipMask180; bv_decide

/-- Symbolic outer-rim uncapturability: for every diagonal direction `d` and
arbitrary White/Black bitboards `wm`/`bm` (any piece count, 0 to 32), no White
piece can jump over any Black piece inside `dcBoth = {0, 4, 27, 31}`. -/
theorem dcBoth_uncapturable_sym (d : BitVec 2) (wm bm : BitVec 32) :
    shDir d ((shDir d wm) &&& (bm &&& dcBoth)) &&& ~~~(bm ||| wm) = 0#32 := by
  unfold shDir dcBoth dcA dcB squareBit; bv_decide

/-!
## 4. Symbolic 4-piece double-corner fortress `fDc4pc`
-/

/-- Active `2K vs ≤2` double-corner fortress (`dcA + dcB` with at least one
double corner free of White pieces). -/
def fDc2kVs2 : BitboardExpr :=
  .andE (.notE .isMidJump)
    (.andE (.isSubset .blackMask .kingsMask)
      (.andE (.isSubset .blackMask (.const dcBoth))
        (.andE (.popcountAtMost 2#6 .blackMask)
          (.andE (.notE (.isEmpty (.and .blackMask (.const dcA))))
            (.andE (.notE (.isEmpty (.and .blackMask (.const dcB))))
              (.andE (.popcountAtMost 2#6 .whiteMask)
                (.orE (.isEmpty (.and .whiteMask (.const dcA)))
                      (.isEmpty (.and .whiteMask (.const dcB))))))))))

/-- Single-king `1K vs 1` double-corner fortress (`dcA` or `dcB`, with White's
sole piece outside the corresponding guard zone). -/
def fDc1kVs1 : BitboardExpr :=
  .andE (.notE .isMidJump)
    (.andE (.isSubset .blackMask .kingsMask)
      (.andE (.popcountAtMost 1#6 .blackMask)
        (.andE (.popcountAtMost 1#6 .whiteMask)
          (.andE (.notE (.isEmpty .whiteMask))
            (.orE (.andE (.notE (.isEmpty (.and .blackMask (.const dcA))))
                         (.isEmpty (.and .whiteMask (.const dcAGuard))))
                  (.andE (.notE (.isEmpty (.and .blackMask (.const dcB))))
                         (.isEmpty (.and .whiteMask (.const dcBGuard)))))))))

/-- Post-capture won states (`whiteMen = 0`, 1 or 2 Black kings on the board). -/
def fDcWon : BitboardExpr :=
  .andE (.notE .isMidJump)
    (.andE (.isEmpty .whiteMask)
      (.andE (.isSubset .blackMask .kingsMask)
        (.andE (.popcountAtMost 2#6 .blackMask)
          (.notE (.isEmpty .blackMask)))))

/-- Full symbolic 4-piece double-corner fortress `BitboardExpr`. -/
def fDc4pc : BitboardExpr :=
  .orE fDc2kVs2 (.orE fDc1kVs1 fDcWon)

/-- Concrete 4-piece `2K vs 2K` witness board inside `fDc4pc`: Black kings at
`0` (`dcA`) and `27` (`dcB`), White kings at central squares `14` and `17`. -/
def fDc4pcWitnessBoard : BoardState :=
  { blackMen := squareBit 0 ||| squareBit 27
  , whiteMen := squareBit 14 ||| squareBit 17
  , kings    := squareBit 0 ||| squareBit 27 ||| squareBit 14 ||| squareBit 17
  , turn     := .black
  , midJump  := false
  , jumperSq := 0#5 }

/-- `fDc4pc` is non-vacuous, witnessed by a structurally valid 4-piece
`2K vs 2K` position. -/
theorem fDc4pc_nonvacuous :
    ∃ s, ValidState s = true
      ∧ popcount32 s.blackMen = 2
      ∧ popcount32 s.whiteMen = 2
      ∧ ((s.blackMen ||| s.whiteMen) &&& ~~~s.kings) = 0#32
      ∧ fDc4pc.eval s = true :=
  ⟨fDc4pcWitnessBoard, by decide, by decide, by decide, by decide, by decide⟩

end CheckersProofs.Full4pcCore

#print axioms CheckersProofs.Full4pcCore.flipMask180_involutive
#print axioms CheckersProofs.Full4pcCore.flipBoard_involutive
#print axioms CheckersProofs.Full4pcCore.flipBoard_preserves_ValidState
#print axioms CheckersProofs.Full4pcCore.flipBoard_preserves_stepTarget
#print axioms CheckersProofs.Full4pcCore.flipBoard_preserves_jumpTarget
#print axioms CheckersProofs.Full4pcCore.flipBoard_preserves_isLegal
#print axioms CheckersProofs.Full4pcCore.flipBoard_preserves_apply
#print axioms CheckersProofs.Full4pcCore.blackNonLoss_of_hybridProof
#print axioms CheckersProofs.Full4pcCore.SymmetryDrawTheorem
#print axioms CheckersProofs.Full4pcCore.shDir_eq_diagonal_shift
#print axioms CheckersProofs.Full4pcCore.shDir_flipMask180
#print axioms CheckersProofs.Full4pcCore.dcBoth_uncapturable_sym
#print axioms CheckersProofs.Full4pcCore.fDc4pc_nonvacuous
