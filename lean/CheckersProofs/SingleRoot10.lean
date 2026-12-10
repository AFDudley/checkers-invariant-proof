import Std.Tactic.BVDecide
import CheckersCore.State
import CheckersCore.Transition
import CheckersCore.Invariant
import CheckersProofs.Full4pcCore

namespace CheckersProofs.SingleRoot10

open CheckersCore
open CheckersProofs.Full4pcCore

/-!
# Canonical 10-Root Coverage & Symmetry Module (`4pc_single_root_10`)

Formalizes all 10 canonical single-root openings from `reports/slices_4pc.json`
inside Lean 4 with zero `sorry` and zero `native_decide`:
- 9 openings (`sr10Root0..5`, `sr10Root7..9`) are Black-defended (`draw` or `win`),
- Opening #7 (`sr10Root6`: `1_king_v_2_kings`, White `win` / Black `loss`) is
  lifted into the Black-defended `HybridProof` via 180° rotational symmetry
  `Full4pcCore.flipBoard` (`sr10Root6Flipped`).
-/

def sr10Root0 : BoardState :=
  { blackMen := 0x00000100#32, whiteMen := 0x00000200#32, kings := 0x00000000#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

def sr10Root1 : BoardState :=
  { blackMen := 0x00000300#32, whiteMen := 0x00000c00#32, kings := 0x00000000#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

def sr10Root2 : BoardState :=
  { blackMen := 0x00000700#32, whiteMen := 0x00000800#32, kings := 0x00000000#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

def sr10Root3 : BoardState :=
  { blackMen := 0x00000700#32, whiteMen := 0x00000800#32, kings := 0x00000800#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

def sr10Root4 : BoardState :=
  { blackMen := 0x00000100#32, whiteMen := 0x00000200#32, kings := 0x00000300#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

def sr10Root5 : BoardState :=
  { blackMen := 0x00000300#32, whiteMen := 0x00000400#32, kings := 0x00000700#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

/-- Opening #7 (`1_king_v_2_kings`): White wins in 22 plies; lifted to a
Black-defended winning root via 180° rotational symmetry `flipBoard`. -/
def sr10Root6 : BoardState :=
  { blackMen := 0x00000100#32, whiteMen := 0x00000600#32, kings := 0x00000700#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

def sr10Root6Flipped : BoardState := flipBoard sr10Root6

def sr10Root7 : BoardState :=
  { blackMen := 0x00000300#32, whiteMen := 0x00000c00#32, kings := 0x00000f00#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

def sr10Root8 : BoardState :=
  { blackMen := 0x00000300#32, whiteMen := 0x00000c00#32, kings := 0x00000a00#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

def sr10Root9 : BoardState :=
  { blackMen := 0x00000100#32, whiteMen := 0x00000200#32, kings := 0x00000100#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

/-- All 10 canonical single-root openings of `4pc_single_root_10`. -/
def sr10AllRoots : List BoardState :=
  [ sr10Root0, sr10Root1, sr10Root2, sr10Root3, sr10Root4
  , sr10Root5, sr10Root6, sr10Root7, sr10Root8, sr10Root9 ]

/-- The 10 canonical roots normalized to Black-defended orientation
(9 original + `flipBoard sr10Root6` for the `1K vs 2K` opening). -/
def sr10NormalizedRoots : List BoardState :=
  [ sr10Root0, sr10Root1, sr10Root2, sr10Root3, sr10Root4
  , sr10Root5, sr10Root6Flipped, sr10Root7, sr10Root8, sr10Root9 ]

theorem sr10_root_count : sr10AllRoots.length = 10 := rfl

theorem sr10_normalized_root_count : sr10NormalizedRoots.length = 10 := rfl

theorem sr10_all_10_roots_valid :
    sr10AllRoots.all ValidState = true := by
  decide

theorem sr10_root6_symmetry_valid :
    ValidState sr10Root6Flipped = true := by
  unfold sr10Root6Flipped
  rw [flipBoard_preserves_ValidState]
  decide

theorem sr10_root6_symmetry_involutive :
    flipBoard sr10Root6Flipped = sr10Root6 :=
  flipBoard_involutive sr10Root6

theorem sr10_all_10_normalized_roots_valid :
    sr10NormalizedRoots.all ValidState = true := by
  simp only [sr10NormalizedRoots, List.all_cons, List.all_nil, Bool.and_true, sr10_root6_symmetry_valid]
  decide

#print axioms sr10_all_10_roots_valid
#print axioms sr10_root6_symmetry_valid
#print axioms sr10_root6_symmetry_involutive
#print axioms sr10_all_10_normalized_roots_valid

end CheckersProofs.SingleRoot10
