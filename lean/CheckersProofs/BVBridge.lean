import Std.Tactic.BVDecide
import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant
import CheckersCore.Theorems

/-!
# `CheckersProofs.BVBridge`

Pure-`BitVec` equivalence bridge (`docs/process.md` Stratum 2, pebble
`chk-5be`): proves `CheckersProofs.Spec.bvBridge_sound`, packaging two
closed, zero-`sorry`/zero-`native_decide` facts into one theorem —

* `popcount32BV`, a classic SWAR (SIMD-within-a-register) masked-add
  parallel bit count, equals `CheckersCore.State.popcount32` (the `Nat`
  `List.finRange`-fold reference definition `ValidState`'s piece-count
  obligation is stated against) on every `BitVec 32`, bridged through
  Lean core's own `BitVec.cpop` primitive (`bv_decide` already bitblasts
  `cpop` natively, so `popcount32BV_cpop` closes by `bv_decide` alone; the
  Nat-valued side is bridged separately via `BitVec.cpopNatRec`).
* `hasAnyJumpBV`, a bit-parallel "shift-and-mask" mandatory-capture check
  (the same `generate captures` algorithm real checkers bitboard engines
  use: shift the mover's occupancy once to find opponent-held mid
  squares, shift again to find empty landing squares), equals
  `CheckersCore.Transition.hasAnyJump` (the per-square `jumperCandidates`/
  `canJumpFrom`/`dirsFor` scan) on every `BoardState`, mid-jump or not,
  either side to move.

Both equivalences factor through a shared `testSquare`-indexed
OR-decomposition toolkit (`mask_eq_foldl_squareBit`,
`testSquare_shift_iff`): any `BitVec 32` mask rebuilds from the bitwise-OR
of `squareBit sq` over its set squares, and `Diagonal.shift`'s bit-parallel
diagonal step distributes linearly over that decomposition, so a
multi-bit bitboard identity reduces to the already-proved single-square
correspondence (`CheckersCore.Theorems.diagonal_shift_eq_stepTarget`)
plus finite list algebra — never `bv_decide` asked to reason about an
unbounded `List.foldl`/`List.any` directly (out of its supported
fragment), and never a 2^32-case `decide` enumeration.
-/

namespace CheckersProofs
namespace Spec

open CheckersCore

/-- Classic SWAR (masked-add tree) 32-bit population count: the same
shape `CheckersCore.Codegen.lean`'s `popcount32DefineFun`/
`checkers_popcount32` would compile to a pure-`BitVec` term, proved sound
against the `Nat`-valued spec definition below. -/
def popcount32BV (b : BitVec 32) : BitVec 32 :=
  let m1  : BitVec 32 := 0x55555555#32
  let m2  : BitVec 32 := 0x33333333#32
  let m4  : BitVec 32 := 0x0F0F0F0F#32
  let h01 : BitVec 32 := 0x01010101#32
  let b1 := b - ((b >>> 1) &&& m1)
  let b2 := (b1 &&& m2) + ((b1 >>> 2) &&& m2)
  let b3 := (b2 + (b2 >>> 4)) &&& m4
  (b3 * h01) >>> 24

/-- `popcount32BV` equals Lean core's own `BitVec.cpop` primitive
population count: a pure bitvector identity over 32 free bits, closed by
`bv_decide` alone (`cpop`'s bitblaster is already part of core's
supported fragment, `Init.Data.BitVec.Bitblast`'s `cpop_eq_cpopRec` tree
reduction). -/
theorem popcount32BV_cpop (b : BitVec 32) : popcount32BV b = b.cpop := by
  unfold popcount32BV
  bv_decide


private theorem range_foldl_getLsbD_eq_cpopNatRec (b : BitVec 32) :
    ∀ n, n ≤ 32 →
      (List.range n).foldl (fun acc i => acc + if b.getLsbD i then 1 else 0) 0
        = b.cpopNatRec n 0 := by
  intro n
  induction n with
  | zero => intro _; simp
  | succ n ih =>
    intro hn
    rw [List.range_succ, List.foldl_append, ih (by omega), List.foldl_cons, List.foldl_nil,
        BitVec.cpopNatRec_succ]
    cases b.getLsbD n with
    | false => simp
    | true =>
      have h1 := BitVec.cpopNatRec_eq (x := b) (n := n) (acc := 1)
      simp only [ite_true, Bool.toNat_true, Nat.zero_add]
      exact h1.symm

private theorem finRange_map_val (n : Nat) : (List.finRange n).map Fin.val = List.range n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.finRange_succ_last, List.range_succ, List.map_append, List.map_map,
        show (Fin.val ∘ Fin.castSucc : Fin n → Nat) = Fin.val from funext fun i => rfl, ih]
    simp

theorem popcount32_eq_range_fold (b : BitVec 32) :
    CheckersCore.popcount32 b
      = (List.range 32).foldl (fun acc i => acc + if b.getLsbD i then 1 else 0) 0 := by
  unfold CheckersCore.popcount32
  rw [← finRange_map_val 32, List.foldl_map]
  rfl

theorem popcount32_eq_cpop_toNat (b : BitVec 32) : CheckersCore.popcount32 b = b.cpop.toNat := by
  rw [BitVec.toNat_cpop, popcount32_eq_range_fold, range_foldl_getLsbD_eq_cpopNatRec b 32 (by omega)]


private theorem testSquare_or (a b : BitVec 32) (sq : BitVec 5) :
    testSquare (a ||| b) sq = (testSquare a sq || testSquare b sq) := by
  unfold testSquare; bv_decide

private theorem testSquare_foldl_or {α} (l : List α) (f : α → BitVec 32) (init : BitVec 32) (sq : BitVec 5) :
    testSquare (l.foldl (fun acc x => acc ||| f x) init) sq
      = (testSquare init sq || l.any (fun x => testSquare (f x) sq)) := by
  induction l generalizing init with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl_cons, ih, testSquare_or]
    simp [Bool.or_assoc]

private theorem testSquare_squareBit_eq (sq sq' : BitVec 5) :
    testSquare (squareBit sq) sq' = (sq == sq') := by
  revert sq sq'; decide

private theorem testSquare_eq_getLsbD (b : BitVec 32) (sq : BitVec 5) :
    testSquare b sq = b.getLsbD sq.toNat := by
  unfold testSquare; bv_decide

private theorem testSquare_ext (a b : BitVec 32)
    (h : ∀ sq : BitVec 5, testSquare a sq = testSquare b sq) : a = b := by
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  have hsq := h (BitVec.ofNat 5 i)
  rw [testSquare_eq_getLsbD, testSquare_eq_getLsbD] at hsq
  simpa [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hi] using hsq

private theorem filter_any_beq {α} [DecidableEq α] (l : List α) (p : α → Bool) (sq : α)
    (hmem : sq ∈ l) : l.any (fun a => p a && a == sq) = p sq := by
  induction l with
  | nil => simp at hmem
  | cons x xs ih =>
    simp only [List.mem_cons] at hmem
    simp only [List.any_cons]
    rcases hmem with h | h
    · subst h; simp
    · rw [ih h]
      by_cases hxs : x == sq <;> simp_all

private theorem mem_allSquares (sq : BitVec 5) : sq ∈ allSquares := by
  revert sq; decide

/-- Any `BitVec 32` mask decomposes into the bitwise-OR of `squareBit sq`
over exactly its set squares (`allSquares.filter (testSquare m)`): the
"OR-decomposition" every bit-parallel aggregate check below rebuilds a
multi-bit mask from. -/
theorem mask_eq_foldl_squareBit (m : BitVec 32) :
    m = (allSquares.filter (testSquare m)).foldl (fun acc sq => acc ||| squareBit sq) 0#32 := by
  apply testSquare_ext
  intro sq
  rw [testSquare_foldl_or]
  have hz : testSquare (0#32 : BitVec 32) sq = false := by unfold testSquare; bv_decide
  rw [hz, Bool.false_or]
  simp only [testSquare_squareBit_eq]
  rw [List.any_filter]
  exact (filter_any_beq allSquares (testSquare m) sq (mem_allSquares sq)).symm

private theorem shift_or (d : Diagonal) (a b : BitVec 32) :
    d.shift (a ||| b) = d.shift a ||| d.shift b := by
  cases d <;> (unfold Diagonal.shift; bv_decide)

private theorem shift_foldl_or (d : Diagonal) {α} (l : List α) (f : α → BitVec 32) (init : BitVec 32) :
    d.shift (l.foldl (fun acc x => acc ||| f x) init)
      = l.foldl (fun acc x => acc ||| d.shift (f x)) (d.shift init) := by
  induction l generalizing init with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl_cons, List.foldl_cons, ih, shift_or]

theorem testSquare_shift_iff (m : BitVec 32) (d : Diagonal) (sq' : BitVec 5) :
    testSquare (d.shift m) sq' = true
      ↔ ∃ sq, testSquare m sq = true ∧ stepTarget d.toDir sq = some sq' := by
  conv => lhs; rw [mask_eq_foldl_squareBit m, shift_foldl_or, testSquare_foldl_or]
  rw [Bool.or_eq_true, List.any_eq_true]
  constructor
  · rintro (h | ⟨sq, hmem, hts⟩)
    · exfalso
      have : d.shift (0#32) = 0#32 := by cases d <;> (unfold Diagonal.shift; bv_decide)
      rw [this] at h
      have : testSquare (0#32 : BitVec 32) sq' = false := by unfold testSquare; bv_decide
      simp_all
    · simp only [List.mem_filter] at hmem
      rw [diagonal_shift_eq_stepTarget] at hts
      cases hcase : stepTarget d.toDir sq with
      | none => rw [hcase] at hts; simp [testSquare] at hts
      | some t =>
        rw [hcase] at hts
        rw [testSquare_squareBit_eq] at hts
        refine ⟨sq, hmem.2, ?_⟩
        have : t = sq' := by simpa using hts
        rw [← this]; exact hcase
  · rintro ⟨sq, hmemsq, hts⟩
    right
    refine ⟨sq, ?_, ?_⟩
    · simp only [List.mem_filter]; exact ⟨mem_allSquares sq, hmemsq⟩
    · rw [diagonal_shift_eq_stepTarget, hts]
      simp [testSquare_squareBit_eq]

private theorem testSquare_and (a b : BitVec 32) (sq : BitVec 5) :
    testSquare (a &&& b) sq = (testSquare a sq && testSquare b sq) := by
  unfold testSquare; bv_decide

private theorem testSquare_not (a : BitVec 32) (sq : BitVec 5) :
    testSquare (~~~a) sq = !testSquare a sq := by
  unfold testSquare; bv_decide

private theorem ne_zero_iff_exists_testSquare (b : BitVec 32) :
    b ≠ 0#32 ↔ ∃ sq : BitVec 5, testSquare b sq = true := by
  constructor
  · intro hne
    by_cases h : ∃ sq, testSquare b sq = true
    · exact h
    · exfalso
      apply hne
      apply testSquare_ext
      intro sq
      cases hb : testSquare b sq with
      | false => symm; unfold testSquare; bv_decide
      | true => exact absurd ⟨sq, hb⟩ h
  · rintro ⟨sq, hsq⟩ hz
    rw [hz] at hsq
    unfold testSquare at hsq
    simp at hsq

/-- Bit-parallel "does `src` have any piece that can jump a piece in `opp`
and land on a square empty in `occ`, moving in direction `d`" check: shift
`src` once to find candidate captured (`mid`) squares actually held by
`opp`, then shift those candidates again to find candidate landing
squares, and test that at least one such landing square is empty in
`occ` (the board's FULL occupancy — always `own ||| opp`, independent of
whatever subset of `own` is used as `src`: a king-only backward jump still
needs the landing square clear of every piece, not just of kings/`opp`).
Mirrors the real checkers-engine bitboard "generate jumps" algorithm;
`jumpPossibleDir_iff` below proves it exactly matches
`CheckersCore.Transition.jumpTarget`'s per-square Option-match
semantics. -/
def jumpPossibleDir (src opp occ : BitVec 32) (d : Diagonal) : Bool :=
  let mids := d.shift src &&& opp
  (d.shift mids) &&& ~~~occ ≠ 0#32

private theorem jumpPossibleDir_iff (src opp occ : BitVec 32) (d : Diagonal) :
    jumpPossibleDir src opp occ d = true
      ↔ ∃ sq, testSquare src sq = true ∧
          match jumpTarget d.toDir sq with
          | none => False
          | some (mid, land) => testSquare opp mid = true ∧ testSquare occ land = false := by
  unfold jumpPossibleDir
  rw [decide_eq_true_eq, ne_zero_iff_exists_testSquare]
  constructor
  · rintro ⟨land, hland⟩
    rw [testSquare_and, Bool.and_eq_true] at hland
    obtain ⟨hshift2, hnotocc⟩ := hland
    rw [testSquare_shift_iff] at hshift2
    obtain ⟨mid, hmid, hmidland⟩ := hshift2
    rw [testSquare_and, Bool.and_eq_true] at hmid
    obtain ⟨hshift1, hopp⟩ := hmid
    rw [testSquare_shift_iff] at hshift1
    obtain ⟨sq, hsrc, hsqmid⟩ := hshift1
    refine ⟨sq, hsrc, ?_⟩
    unfold jumpTarget
    simp only [hsqmid, hmidland]
    rw [testSquare_not] at hnotocc
    simp only [Bool.not_eq_eq_eq_not, Bool.not_true] at hnotocc
    exact ⟨hopp, hnotocc⟩
  · rintro ⟨sq, hsrc, hjt⟩
    unfold jumpTarget at hjt
    cases hcase1 : stepTarget d.toDir sq with
    | none => simp only [hcase1] at hjt
    | some mid =>
      simp only [hcase1] at hjt
      cases hcase2 : stepTarget d.toDir mid with
      | none => simp only [hcase2] at hjt
      | some land =>
        simp only [hcase2] at hjt
        obtain ⟨hopp, hnotocc⟩ := hjt
        refine ⟨land, ?_⟩
        rw [testSquare_and, Bool.and_eq_true]
        refine ⟨?_, ?_⟩
        · rw [testSquare_shift_iff]
          refine ⟨mid, ?_, hcase2⟩
          rw [testSquare_and, Bool.and_eq_true]
          refine ⟨?_, hopp⟩
          rw [testSquare_shift_iff]
          exact ⟨sq, hsrc, hcase1⟩
        · rw [testSquare_not]
          simp only [hnotocc, Bool.not_false]

/-- The two forward (always-available) diagonals for `side`, matching
`CheckersCore.Transition.forwardDirsFor` under `Diagonal.toDir`
(`northWest ↦ dirUpLeft`, `northEast ↦ dirUpRight`, `southWest ↦
dirDownLeft`, `southEast ↦ dirDownRight`). -/
def forwardDiagsFor : Side → List Diagonal
  | .black => [.northWest, .northEast]
  | .white => [.southWest, .southEast]

/-- The two backward (king-only) diagonals for `side`: the complement of
`forwardDiagsFor side` in the four diagonals. -/
def backwardDiagsFor : Side → List Diagonal
  | .black => [.southWest, .southEast]
  | .white => [.northWest, .northEast]

/-- Bit-parallel mandatory-capture check: `own`'s forward-direction jump
candidates are checked board-wide (every piece, king or not, may jump
forward), and `kingsOwn`'s backward-direction jump candidates are checked
separately (only kings may jump backward) — the aggregate bitboard
analogue of `CheckersCore.Transition.hasAnyJump`'s per-square
`dirsFor`/`canJumpFrom` scan. -/
def hasAnyJumpBV (side : Side) (own opp occ kings : BitVec 32) : Bool :=
  let kingsOwn := own &&& kings
  (forwardDiagsFor side).any (jumpPossibleDir own opp occ)
    || (backwardDiagsFor side).any (jumpPossibleDir kingsOwn opp occ)

/-- Per-square jump-legality check, parameterized over raw `own`/`opp`/
`kings` masks and `side` rather than a full `BoardState` — the spec-level
restatement of `CheckersCore.Transition.canJumpFrom` (which reads these
same four quantities off `s`). -/
def canJumpFromSpec (side : Side) (opp kings : BitVec 32) (occ : BitVec 32) (sq : BitVec 5) : Bool :=
  (dirsFor side (testSquare kings sq)).any fun d =>
    match jumpTarget d sq with
    | none => false
    | some (mid, land) => testSquare opp mid && !testSquare occ land

private theorem canJumpFromSpec_iff (side : Side) (opp kings occ : BitVec 32) (sq : BitVec 5) :
    canJumpFromSpec side opp kings occ sq = true
      ↔ ∃ d ∈ dirsFor side (testSquare kings sq),
          match jumpTarget d sq with
          | none => False
          | some (mid, land) => testSquare opp mid = true ∧ testSquare occ land = false := by
  unfold canJumpFromSpec
  rw [List.any_eq_true]
  constructor
  · rintro ⟨d, hmem, hd⟩
    refine ⟨d, hmem, ?_⟩
    cases hcase : jumpTarget d sq with
    | none => rw [hcase] at hd; simp at hd
    | some p =>
      obtain ⟨mid, land⟩ := p
      rw [hcase] at hd
      simp only [Bool.and_eq_true] at hd
      exact ⟨hd.1, by simpa using hd.2⟩
  · rintro ⟨d, hmem, hd⟩
    refine ⟨d, hmem, ?_⟩
    cases hcase : jumpTarget d sq with
    | none => rw [hcase] at hd; exact absurd hd (by simp)
    | some p =>
      obtain ⟨mid, land⟩ := p
      rw [hcase] at hd
      obtain ⟨hopp, hnotocc⟩ := hd
      simp [hopp, hnotocc]

private theorem dirsFor_mem_iff (side : Side) (isKing : Bool) (d : BitVec 2) :
    d ∈ dirsFor side isKing
      ↔ d ∈ (forwardDiagsFor side).map Diagonal.toDir
          ∨ (isKing = true ∧ d ∈ (backwardDiagsFor side).map Diagonal.toDir) := by
  unfold dirsFor forwardDirsFor allDirs forwardDiagsFor backwardDiagsFor Diagonal.toDir
  revert d
  cases side <;> cases isKing <;> decide

theorem hasAnyJumpBV_eq_filter (side : Side) (own opp occ kings : BitVec 32) :
    hasAnyJumpBV side own opp occ kings = true
      ↔ (allSquares.filter (testSquare own)).any (canJumpFromSpec side opp kings occ) = true := by
  unfold hasAnyJumpBV
  rw [Bool.or_eq_true, List.any_eq_true, List.any_eq_true, List.any_eq_true]
  constructor
  · rintro (⟨d, hdmem, hjp⟩ | ⟨d, hdmem, hjp⟩)
    · rw [jumpPossibleDir_iff] at hjp
      obtain ⟨sq, hown, hjt⟩ := hjp
      refine ⟨sq, ?_, ?_⟩
      · simp only [List.mem_filter]; exact ⟨mem_allSquares sq, hown⟩
      · rw [canJumpFromSpec_iff]
        refine ⟨d.toDir, ?_, hjt⟩
        exact (dirsFor_mem_iff side (testSquare kings sq) d.toDir).mpr
          (Or.inl (List.mem_map_of_mem hdmem))
    · rw [jumpPossibleDir_iff] at hjp
      obtain ⟨sq, hownk, hjt⟩ := hjp
      rw [testSquare_and, Bool.and_eq_true] at hownk
      obtain ⟨hown, hking⟩ := hownk
      refine ⟨sq, ?_, ?_⟩
      · simp only [List.mem_filter]; exact ⟨mem_allSquares sq, hown⟩
      · rw [canJumpFromSpec_iff]
        refine ⟨d.toDir, ?_, hjt⟩
        exact (dirsFor_mem_iff side (testSquare kings sq) d.toDir).mpr
          (Or.inr ⟨hking, List.mem_map_of_mem hdmem⟩)
  · rintro ⟨sq, hmemsq, hcj⟩
    simp only [List.mem_filter] at hmemsq
    obtain ⟨_, hown⟩ := hmemsq
    rw [canJumpFromSpec_iff] at hcj
    obtain ⟨d, hdmem, hjt⟩ := hcj
    rw [dirsFor_mem_iff] at hdmem
    rcases hdmem with hfwd | ⟨hking, hbwd⟩
    · obtain ⟨d0, hd0mem, hd0eq⟩ := List.mem_map.mp hfwd
      exact Or.inl ⟨d0, hd0mem, by
        rw [jumpPossibleDir_iff]; refine ⟨sq, hown, ?_⟩; rw [hd0eq]; exact hjt⟩
    · obtain ⟨d0, hd0mem, hd0eq⟩ := List.mem_map.mp hbwd
      refine Or.inr ⟨d0, hd0mem, ?_⟩
      rw [jumpPossibleDir_iff]
      refine ⟨sq, ?_, ?_⟩
      · rw [testSquare_and, Bool.and_eq_true]; exact ⟨hown, hking⟩
      · rw [hd0eq]; exact hjt

/-- The effective jump-source mask `hasAnyJump` actually scans: the pinned
mid-jump continuation square alone when `s.midJump`, else the whole side
occupancy — the `BitVec 32` mask form of `BoardState.jumperCandidates`'s
list. -/
def effectiveOwn (s : BoardState) : BitVec 32 :=
  if s.midJump then squareBit s.jumperSq else s.sideOccupancy

private theorem filter_squareBit_eq (sq0 : BitVec 5) :
    allSquares.filter (testSquare (squareBit sq0)) = [sq0] := by
  revert sq0; decide

private theorem jumperCandidates_eq_filter (s : BoardState) :
    s.jumperCandidates = allSquares.filter (testSquare (effectiveOwn s)) := by
  unfold BoardState.jumperCandidates effectiveOwn allSquares
  by_cases h : s.midJump
  · simp only [h, ite_true]
    exact (filter_squareBit_eq s.jumperSq).symm
  · simp only [h, Bool.false_eq_true, ite_false]

private theorem canJumpFrom_eq_spec (s : BoardState) (sq : BitVec 5) :
    canJumpFrom s sq = canJumpFromSpec s.turn s.opponentOccupancy s.kings s.occupied sq := by
  unfold canJumpFrom canJumpFromSpec BoardState.isKingAt
  rfl

/-- `hasAnyJumpBV`'s combined popcount/jump packaging target: the
bit-parallel aggregate mandatory-capture check equals
`CheckersCore.Transition.hasAnyJump` on every `BoardState`, for either
side, mid-jump or not. -/
theorem hasAnyJumpBV_eq (s : BoardState) :
    hasAnyJumpBV s.turn (effectiveOwn s) s.opponentOccupancy s.occupied s.kings = hasAnyJump s := by
  apply Bool.eq_iff_iff.mpr
  rw [hasAnyJumpBV_eq_filter]
  unfold hasAnyJump
  rw [jumperCandidates_eq_filter, List.any_eq_true, List.any_eq_true]
  constructor
  · rintro ⟨sq, hmem, hcj⟩
    exact ⟨sq, hmem, by rw [canJumpFrom_eq_spec]; exact hcj⟩
  · rintro ⟨sq, hmem, hcj⟩
    exact ⟨sq, hmem, by rw [canJumpFrom_eq_spec] at hcj; exact hcj⟩

/-- `popcount32BV`'s `.toNat` equals `CheckersCore.State.popcount32`'s
`Nat`-valued `List.finRange`-fold reference count, on every `BitVec 32`:
chains `popcount32BV_cpop` (SWAR = `cpop`) with `popcount32_eq_cpop_toNat`
(`cpop.toNat` = the `List.finRange`-fold `Nat` popcount). -/
theorem popcount32BV_eq (b : BitVec 32) :
    (popcount32BV b).toNat = CheckersCore.popcount32 b := by
  rw [popcount32BV_cpop, popcount32_eq_cpop_toNat]

/-- `CheckersProofs.Spec.bvBridge_sound` (pebble `chk-5be`): the single
combined theorem packaging both pure-`BitVec` equivalences — SWAR
`popcount32BV_eq` and bit-parallel `hasAnyJumpBV_eq` — this file exists to
establish, each independently a real, non-vacuous, zero-`sorry`,
zero-`native_decide` equivalence with `CheckersCore`'s reference
`Nat`/`List`-based definitions. -/
theorem bvBridge_sound :
    (∀ b : BitVec 32, (popcount32BV b).toNat = CheckersCore.popcount32 b)
      ∧ (∀ s : BoardState,
          hasAnyJumpBV s.turn (effectiveOwn s) s.opponentOccupancy s.occupied s.kings
            = CheckersCore.hasAnyJump s) :=
  ⟨popcount32BV_eq, hasAnyJumpBV_eq⟩

end Spec
end CheckersProofs
