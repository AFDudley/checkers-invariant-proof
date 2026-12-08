/-!
# `CheckersCore.State`

Closed domain types for English draughts (checkers): the two-player `Side`
enum, the bitboard `BoardState` record with atomic mid-jump factoring, the
single-step/single-jump `AtomicMove` record, the `ValidState` structural
validity predicate, and the `isLoss` terminal-loss predicate.

Every public type here maps to a `glossary.md` entry (`docs/process.md`
Stratum 0): `checkers-core`, `side`, `board-state`, `atomic-move`, and
`valid-state`. No raw `Nat`/`String` board encodings: all board data lives in
`BitVec` masks and the closed `Side` enum; `Nat` appears only as an internal
piece-count accumulator inside `ValidState`, never as a structure field.

Square numbering: the 32 playable dark squares are indexed by bit position
`0`-`31`. Black's starting rows occupy the low bits, White's the high bits;
Black promotes to king on reaching White's back rank (bits `28`-`31`), White
promotes on reaching Black's back rank (bits `0`-`3`).
-/

namespace CheckersCore

/-- The side to move: `black` or `white` (`glossary.md` `side`). -/
inductive Side where
  | black
  | white
deriving DecidableEq, BEq, Repr

/--
Closed bitboard board state over the 32 playable dark squares
(`glossary.md` `board-state`): disjoint `blackMen`/`whiteMen` occupancy
masks, a `kings` mask marking which occupied squares hold a promoted piece,
the `turn` to move, and atomic mid-jump factoring (`midJump`, `jumperSq`)
that pins a forced-continuation jumper between single-jump steps of one
multi-jump turn.
-/
structure BoardState where
  blackMen : BitVec 32
  whiteMen : BitVec 32
  kings    : BitVec 32
  turn     : Side
  midJump  : Bool
  jumperSq : BitVec 5
deriving DecidableEq, BEq, Repr

/--
Closed single-step or single-jump atomic move record (`glossary.md`
`atomic-move`): the source square, a 2-bit diagonal direction code, and
whether this atomic step is a jump (capture) or a quiet step. Multi-jump
turns are factored into a sequence of these `O(1)` bitvector transitions via
`BoardState.midJump`/`jumperSq`, never represented as a single compound move.
-/
structure AtomicMove where
  fromSq : BitVec 5
  dir    : BitVec 2
  isJump : Bool
deriving DecidableEq, BEq, Repr

/-- Black's promotion rank: White's back row, bits `28`-`31`. -/
def blackPromotionRank : BitVec 32 := 0xF0000000#32

/-- White's promotion rank: Black's back row, bits `0`-`3`. -/
def whitePromotionRank : BitVec 32 := 0x0000000F#32

/-- Number of set bits in a 32-bit mask, used only inside `ValidState`'s
piece-count obligation — never a `BoardState` field. -/
def popcount32 (b : BitVec 32) : Nat :=
  (List.finRange 32).foldl (fun acc i => acc + (if b.getLsb i then 1 else 0)) 0

/-- Whether bit `sq` is set in `board`. -/
def testSquare (board : BitVec 32) (sq : BitVec 5) : Bool :=
  ((board >>> sq.toNat) &&& 1#32) == 1#32

/-- Bit mask with only square `sq` set. -/
def squareBit (sq : BitVec 5) : BitVec 32 := (1#32) <<< sq.toNat

/-- Every square index `0`-`31` as a `BitVec 5`, in ascending order: the
canonical finite enumeration shared by `Invariant.lean`'s Skolem
move-selection combinators and `Theorems.lean`'s reference move generator. -/
def allSquares : List (BitVec 5) := (List.range 32).map (BitVec.ofNat 5)

/-- Occupancy mask of the side currently to move. -/
def BoardState.sideOccupancy (s : BoardState) : BitVec 32 :=
  match s.turn with
  | .black => s.blackMen
  | .white => s.whiteMen

/--
Closed structural validity predicate (`glossary.md` `valid-state`): Black
and White occupancy are disjoint, each side holds at most 12 pieces, every
king sits on an occupied square, no unpromoted man sits on its own
promotion rank, and — when a multi-jump turn is mid-sequence — `jumperSq`
names a square actually occupied by the side to move. Canonical when not
mid-jump: `jumperSq` is forced to `0#5` whenever `midJump` is `false`, so
every `ValidState` board has exactly one bit pattern per actual game state
(no phantom stale-`jumperSq` duplicates of an otherwise-identical board).
-/
def ValidState (s : BoardState) : Bool :=
  (s.blackMen &&& s.whiteMen == 0#32)
  && Nat.ble (popcount32 s.blackMen) 12
  && Nat.ble (popcount32 s.whiteMen) 12
  && (s.kings &&& ~~~(s.blackMen ||| s.whiteMen) == 0#32)
  && ((s.blackMen &&& ~~~s.kings) &&& blackPromotionRank == 0#32)
  && ((s.whiteMen &&& ~~~s.kings) &&& whitePromotionRank == 0#32)
  && ((!s.midJump || testSquare s.sideOccupancy s.jumperSq)
      && (s.midJump || s.jumperSq == 0#5))

/--
Terminal-loss predicate: the side to move has no pieces left on the board
and so has lost. Defined purely from `BoardState` data (no move generation,
which belongs to `CheckersCore.Transition`): the side-to-move's occupancy
mask is empty.
-/
def isLoss (s : BoardState) : Bool :=
  s.sideOccupancy == 0#32

end CheckersCore
