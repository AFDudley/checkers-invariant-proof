import CheckersCore.State

/-!
# `CheckersCore.Transition`

Atomic English draughts transition relation over the closed `BoardState` /
`AtomicMove` types from `CheckersCore.State`: odd/even-row diagonal step
masks over the 32 playable squares, the mandatory-capture check
`hasAnyJump`, the single-atomic-move legality predicate `isLegal`, and the
pure transition function `apply` (`glossary.md` `checkers-core`,
`docs/process.md` Stratum 3).

Square geometry (matches `CheckersCore.State`'s numbering: squares `0`-`31`,
row `r := sq / 4`, in-row index `k := sq % 4`, Black's low rows promoting at
`blackPromotionRank` and White's high rows promoting at
`whitePromotionRank`): row `r`'s four playable columns are `2k+1` when `r`
is even and `2k` when `r` is odd. Diagonal step size is therefore
row-parity-dependent — `evenRowMask`/`oddRowMask` select the two row
parities and `col0Mask`/`col3Mask` flag the in-row edge columns where a
diagonal step would otherwise land on a nonexistent neighbor. A multi-jump
turn is factored atomically: `apply` pins the forced-continuation jumper via
`BoardState.midJump`/`jumperSq` and never represents a compound move, and a
man that reaches its king row stops its turn immediately (the king-row
promotion-stop rule) even when a further capture is geometrically
available.
-/

namespace CheckersCore

/-- Forward-left: increasing square index, decreasing in-row column. -/
def dirUpLeft : BitVec 2 := 0#2

/-- Forward-right: increasing square index, increasing in-row column. -/
def dirUpRight : BitVec 2 := 1#2

/-- Backward-left: decreasing square index, decreasing in-row column. -/
def dirDownLeft : BitVec 2 := 2#2

/-- Backward-right: decreasing square index, increasing in-row column. -/
def dirDownRight : BitVec 2 := 3#2

/-- Mask selecting the even-parity rows (`0`, `2`, `4`, `6`): bits
`0`-`3`, `8`-`11`, `16`-`19`, `24`-`27`. -/
def evenRowMask : BitVec 32 := 0x0F0F0F0F#32

/-- Mask selecting the odd-parity rows (`1`, `3`, `5`, `7`): bits `4`-`7`,
`12`-`15`, `20`-`23`, `28`-`31`. -/
def oddRowMask : BitVec 32 := 0xF0F0F0F0#32

/-- Mask selecting the leftmost in-row column (`k = 0`) of every row. -/
def col0Mask : BitVec 32 := 0x11111111#32

/-- Mask selecting the rightmost in-row column (`k = 3`) of every row. -/
def col3Mask : BitVec 32 := 0x88888888#32

/-- A diagonal left-step (`dirUpLeft`/`dirDownLeft`) has no playable
neighbor when `sq` sits in an odd row at in-row column `0`. -/
def colBlockedLeft (sq : BitVec 5) : Bool :=
  testSquare oddRowMask sq && testSquare col0Mask sq

/-- A diagonal right-step (`dirUpRight`/`dirDownRight`) has no playable
neighbor when `sq` sits in an even row at in-row column `3`. -/
def colBlockedRight (sq : BitVec 5) : Bool :=
  testSquare evenRowMask sq && testSquare col3Mask sq

/-- No forward (`dirUpLeft`/`dirUpRight`) step exists past Black's
promotion rank (the board's top row). -/
def rowBlockedForward (sq : BitVec 5) : Bool :=
  testSquare blackPromotionRank sq

/-- No backward (`dirDownLeft`/`dirDownRight`) step exists past White's
promotion rank (the board's bottom row). -/
def rowBlockedBackward (sq : BitVec 5) : Bool :=
  testSquare whitePromotionRank sq

/--
Single diagonal step from `sq` in direction `dir`, or `none` when `sq` sits
on the board edge the direction steps off of. The step size is `3`, `4`, or
`5` depending on the source row's parity and the step direction, per the
geometry documented above.
-/
def stepTarget (dir : BitVec 2) (sq : BitVec 5) : Option (BitVec 5) :=
  let oddRow := testSquare oddRowMask sq
  let isFwd := dir == dirUpLeft || dir == dirUpRight
  let isLeft := dir == dirUpLeft || dir == dirDownLeft
  let rowBlocked := if isFwd then rowBlockedForward sq else rowBlockedBackward sq
  let colBlocked := if isLeft then colBlockedLeft sq else colBlockedRight sq
  if rowBlocked || colBlocked then
    none
  else
    let n := sq.toNat
    let n' :=
      if isFwd then
        if isLeft then (if oddRow then n + 3 else n + 4)
        else (if oddRow then n + 4 else n + 5)
      else
        if isLeft then (if oddRow then n - 5 else n - 4)
        else (if oddRow then n - 4 else n - 3)
    some (BitVec.ofNat 5 n')

/--
Two-square jump from `sq` in direction `dir`: the captured (middle) square
and the landing square, or `none` when either single step would run off the
board.
-/
def jumpTarget (dir : BitVec 2) (sq : BitVec 5) : Option (BitVec 5 × BitVec 5) :=
  match stepTarget dir sq with
  | none => none
  | some mid =>
    match stepTarget dir mid with
    | none => none
    | some land => some (mid, land)

/-- Bit mask with only square `sq` set. -/
def squareBit (sq : BitVec 5) : BitVec 32 := (1#32) <<< sq.toNat

/-- Whether the side to move's occupied square `sq` holds a king. -/
def BoardState.isKingAt (s : BoardState) (sq : BitVec 5) : Bool :=
  testSquare s.kings sq

/-- Occupancy mask of the side NOT to move. -/
def BoardState.opponentOccupancy (s : BoardState) : BitVec 32 :=
  match s.turn with
  | .black => s.whiteMen
  | .white => s.blackMen

/-- Occupancy mask of every piece on the board, either side. -/
def BoardState.occupied (s : BoardState) : BitVec 32 :=
  s.blackMen ||| s.whiteMen

/-- The forward-only diagonal directions a non-king piece of `side` may
step or jump in. -/
def forwardDirsFor (side : Side) : List (BitVec 2) :=
  match side with
  | .black => [dirUpLeft, dirUpRight]
  | .white => [dirDownLeft, dirDownRight]

/-- All four diagonal directions, available to a king of either side. -/
def allDirs : List (BitVec 2) := [dirUpLeft, dirUpRight, dirDownLeft, dirDownRight]

/-- The diagonal directions a piece of `side`, king or not, may move in. -/
def dirsFor (side : Side) (isKing : Bool) : List (BitVec 2) :=
  if isKing then allDirs else forwardDirsFor side

/-- The side to move's squares that must be checked for an available jump:
only the pinned mid-jump continuation square when `s.midJump`, else every
square the side occupies. -/
def BoardState.jumperCandidates (s : BoardState) : List (BitVec 5) :=
  if s.midJump then
    [s.jumperSq]
  else
    (List.range 32).map (BitVec.ofNat 5) |>.filter (testSquare s.sideOccupancy)

/-- Whether the piece on `sq` (which must belong to the side to move) has a
legal jump available: some direction it may move in captures an
opponent-occupied square and lands on an empty one. -/
def canJumpFrom (s : BoardState) (sq : BitVec 5) : Bool :=
  (dirsFor s.turn (s.isKingAt sq)).any fun d =>
    match jumpTarget d sq with
    | none => false
    | some (mid, land) =>
      testSquare s.opponentOccupancy mid && !testSquare s.occupied land

/--
Mandatory-capture check (`glossary.md` `checkers-core`): whether the side to
move has any legal jump available from any of its `jumperCandidates`. When
`true`, `isLegal` refuses every non-jump `AtomicMove` for this `BoardState`.
-/
def hasAnyJump (s : BoardState) : Bool :=
  (s.jumperCandidates).any (canJumpFrom s)

/--
Whether atomic move `m` is a legal transition out of `s`: `m.fromSq` must
belong to the side to move; mid-jump, only the pinned `jumperSq` may move
and only via a further jump; otherwise a quiet step is refused whenever
`hasAnyJump` holds (mandatory capture); `m.dir` must be one this piece (king
or not) may move in; and the jump or quiet step itself must be geometrically
legal (an opponent on the captured square and an empty landing square, or
simply an empty landing square for a quiet step).
-/
def isLegal (s : BoardState) (m : AtomicMove) : Bool :=
  testSquare s.sideOccupancy m.fromSq
  && (if s.midJump then
        m.fromSq == s.jumperSq && m.isJump
      else
        !hasAnyJump s || m.isJump)
  && (dirsFor s.turn (s.isKingAt m.fromSq)).contains m.dir
  && (if m.isJump then
        match jumpTarget m.dir m.fromSq with
        | none => false
        | some (mid, land) =>
          testSquare s.opponentOccupancy mid && !testSquare s.occupied land
      else
        match stepTarget m.dir m.fromSq with
        | none => false
        | some land => !testSquare s.occupied land)

/-- The other side to move. -/
def flipSide : Side → Side
  | .black => .white
  | .white => .black

/--
Apply atomic move `m` to `s`, assumed `isLegal s m`. A jump clears the
captured piece; either kind of move clears the mover from `fromSq` and sets
it on the landing square, promoting to king when the landing square is the
mover's promotion rank. A jump that did not just promote and that has a
further jump available from the landing square pins `midJump`/`jumperSq`
there and leaves the turn with the same side; every other move ends the
turn (king-row promotion-stop rule: promoting always ends the turn, even
with a further jump geometrically available).
-/
def apply (s : BoardState) (m : AtomicMove) : BoardState :=
  let wasKing := s.isKingAt m.fromSq
  if m.isJump then
    match jumpTarget m.dir m.fromSq with
    | none => s
    | some (capturedSq, landSq) =>
      let promotes :=
        match s.turn with
        | .black => testSquare blackPromotionRank landSq
        | .white => testSquare whitePromotionRank landSq
      let (blackMen', whiteMen') :=
        match s.turn with
        | .black =>
          ( (s.blackMen &&& ~~~(squareBit m.fromSq)) ||| squareBit landSq
          , s.whiteMen &&& ~~~(squareBit capturedSq) )
        | .white =>
          ( s.blackMen &&& ~~~(squareBit capturedSq)
          , (s.whiteMen &&& ~~~(squareBit m.fromSq)) ||| squareBit landSq )
      let kingsCleared := (s.kings &&& ~~~(squareBit m.fromSq)) &&& ~~~(squareBit capturedSq)
      let kings' := if wasKing || promotes then kingsCleared ||| squareBit landSq else kingsCleared
      let s1 : BoardState := { s with blackMen := blackMen', whiteMen := whiteMen', kings := kings' }
      let justPromoted := promotes && !wasKing
      if !justPromoted && canJumpFrom s1 landSq then
        { s1 with midJump := true, jumperSq := landSq }
      else
        { s1 with midJump := false, turn := flipSide s.turn, jumperSq := 0#5 }
  else
    match stepTarget m.dir m.fromSq with
    | none => s
    | some landSq =>
      let promotes :=
        match s.turn with
        | .black => testSquare blackPromotionRank landSq
        | .white => testSquare whitePromotionRank landSq
      let (blackMen', whiteMen') :=
        match s.turn with
        | .black => ((s.blackMen &&& ~~~(squareBit m.fromSq)) ||| squareBit landSq, s.whiteMen)
        | .white => (s.blackMen, (s.whiteMen &&& ~~~(squareBit m.fromSq)) ||| squareBit landSq)
      let kingsCleared := s.kings &&& ~~~(squareBit m.fromSq)
      let kings' := if wasKing || promotes then kingsCleared ||| squareBit landSq else kingsCleared
      { s with
        blackMen := blackMen', whiteMen := whiteMen', kings := kings'
        midJump := false, turn := flipSide s.turn, jumperSq := 0#5 }

/-!
## Regression examples

Hand-computed from the square geometry documented above (never from running
`apply`/`isLegal` themselves), checked by `decide` at `lake build` time so a
regression fails compilation rather than merely a later test run.
-/

/-- Board with a lone Black man at square `9` able to jump a lone White man
at square `14`, landing on empty square `18`. -/
def jumpSetupBoard : BoardState :=
  { blackMen := squareBit 9, whiteMen := squareBit 14, kings := 0#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

/-- Mandatory capture: `hasAnyJump` holds for `jumpSetupBoard`. -/
example : hasAnyJump jumpSetupBoard = true := by decide

/-- Mandatory capture refuses a quiet move from the jumper while a jump is
available, even though the quiet step itself is geometrically legal. -/
example : isLegal jumpSetupBoard { fromSq := 9#5, dir := dirUpLeft, isJump := false } = false := by decide

/-- The single available jump is legal. -/
example : isLegal jumpSetupBoard { fromSq := 9#5, dir := dirUpRight, isJump := true } = true := by decide

/-- Applying the jump captures square `14`, lands on `18`, and ends the
turn (no further jump available from `18`). -/
example :
    apply jumpSetupBoard { fromSq := 9#5, dir := dirUpRight, isJump := true }
      = { blackMen := squareBit 18, whiteMen := 0#32, kings := 0#32
        , turn := .white, midJump := false, jumperSq := 0#5 } := by decide

/-- Board with a lone Black man at square `21` and two White men at `25`
and `26`: jumping `21 → 25 → 30` (dir `upRight`) lands on Black's promotion
rank (`30 ∈ [28, 31]`) with a further capture of `26` geometrically
available from `30`. -/
def promotionStopBoard : BoardState :=
  { blackMen := squareBit 21, whiteMen := squareBit 25 ||| squareBit 26, kings := 0#32
  , turn := .black, midJump := false, jumperSq := 0#5 }

/-- King-row promotion-stop rule: promoting ends the turn even though
`canJumpFrom` would say a further capture is available. -/
example :
    apply promotionStopBoard { fromSq := 21#5, dir := dirUpRight, isJump := true }
      = { blackMen := squareBit 30, whiteMen := squareBit 26, kings := squareBit 30
        , turn := .white, midJump := false, jumperSq := 0#5 } := by decide

/-- Same geometry, but the jumper is already a king before the jump: an
already-promoted piece passing through the promotion rank is NOT stopped by
the promotion-stop rule, so the multi-jump continues. -/
def kingContinuesBoard : BoardState :=
  { blackMen := squareBit 21, whiteMen := squareBit 25 ||| squareBit 26
  , kings := squareBit 21, turn := .black, midJump := false, jumperSq := 0#5 }

example :
    apply kingContinuesBoard { fromSq := 21#5, dir := dirUpRight, isJump := true }
      = { blackMen := squareBit 30, whiteMen := squareBit 26, kings := squareBit 30
        , turn := .black, midJump := true, jumperSq := 30#5 } := by decide

end CheckersCore
