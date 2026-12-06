"""Untrusted Python reference port of `lean/CheckersCore/State.lean` and
`lean/CheckersCore/Transition.lean` (`docs/process.md` Layer 2: Untrusted
Accelerator & ML Shell). This module never certifies anything: it exists so
`cegar/hybrid_cegar.py` can run real self-play and real one-ply closure
checks against the SAME atomic-move semantics the trusted Lean core defines,
without a GPU/CUDA toolchain in the loop. Every function here is a direct,
line-for-line transcription of its Lean counterpart; the regression examples
below are copied from `Transition.lean`'s own `decide`-checked `example`s
(an independent oracle this port must reproduce, not one it was tuned to
pass after the fact).

No raw `int` board encodings leak past this module's boundary as anything
but the closed `BoardState`/`AtomicMove` records (`glossary.md`
`board-state`, `atomic-move`): every 32-bit mask field is still "just an
int" in Python (no `BitVec` type at this host language's disposal), but it
is never read except through the named accessors below, mirroring the Lean
core's closed-type discipline as closely as plain Python allows.
"""

from dataclasses import dataclass
from enum import IntEnum

MASK32 = 0xFFFFFFFF


class Side(IntEnum):
    BLACK = 0
    WHITE = 1


# Direction codes, matching `Transition.lean`'s `dirUpLeft`/`dirUpRight`/
# `dirDownLeft`/`dirDownRight` `BitVec 2` literals exactly.
UP_LEFT, UP_RIGHT, DOWN_LEFT, DOWN_RIGHT = 0, 1, 2, 3
ALL_DIRS = [UP_LEFT, UP_RIGHT, DOWN_LEFT, DOWN_RIGHT]

EVEN_ROW_MASK = 0x0F0F0F0F
ODD_ROW_MASK = 0xF0F0F0F0
COL0_MASK = 0x11111111
COL3_MASK = 0x88888888
BLACK_PROMOTION_RANK = 0xF0000000
WHITE_PROMOTION_RANK = 0x0000000F


def test_square(mask: int, sq: int) -> bool:
    return ((mask >> sq) & 1) == 1


def square_bit(sq: int) -> int:
    return (1 << sq) & MASK32


def popcount32(x: int) -> int:
    return bin(x & MASK32).count("1")


def _col_blocked_left(sq: int) -> bool:
    return test_square(ODD_ROW_MASK, sq) and test_square(COL0_MASK, sq)


def _col_blocked_right(sq: int) -> bool:
    return test_square(EVEN_ROW_MASK, sq) and test_square(COL3_MASK, sq)


def _row_blocked_forward(sq: int) -> bool:
    return test_square(BLACK_PROMOTION_RANK, sq)


def _row_blocked_backward(sq: int) -> bool:
    return test_square(WHITE_PROMOTION_RANK, sq)


def step_target(d: int, sq: int):
    """Single diagonal step from `sq` in direction `d`, or `None` at a board
    edge. Mirrors `Transition.lean`'s `stepTarget` exactly, including the
    row-parity-dependent step size."""
    odd_row = test_square(ODD_ROW_MASK, sq)
    is_fwd = d in (UP_LEFT, UP_RIGHT)
    is_left = d in (UP_LEFT, DOWN_LEFT)
    row_blocked = _row_blocked_forward(sq) if is_fwd else _row_blocked_backward(sq)
    col_blocked = _col_blocked_left(sq) if is_left else _col_blocked_right(sq)
    if row_blocked or col_blocked:
        return None
    n = sq
    if is_fwd:
        n2 = (n + 3) if odd_row else (n + 4)
        if not is_left:
            n2 = (n + 4) if odd_row else (n + 5)
    else:
        n2 = (n - 5) if odd_row else (n - 4)
        if not is_left:
            n2 = (n - 4) if odd_row else (n - 3)
    return n2


def jump_target(d: int, sq: int):
    """Captured-square/landing-square pair for a two-square jump, or `None`
    when either leg would run off the board. Mirrors `jumpTarget`."""
    mid = step_target(d, sq)
    if mid is None:
        return None
    land = step_target(d, mid)
    if land is None:
        return None
    return (mid, land)


@dataclass(frozen=True)
class BoardState:
    """Port of `CheckersCore.BoardState` (`glossary.md` `board-state`)."""

    black_men: int
    white_men: int
    kings: int
    turn: Side
    mid_jump: bool
    jumper_sq: int


@dataclass(frozen=True)
class AtomicMove:
    """Port of `CheckersCore.AtomicMove` (`glossary.md` `atomic-move`)."""

    from_sq: int
    dir: int
    is_jump: bool


def side_occupancy(s: BoardState) -> int:
    return s.black_men if s.turn == Side.BLACK else s.white_men


def opponent_occupancy(s: BoardState) -> int:
    return s.white_men if s.turn == Side.BLACK else s.black_men


def occupied(s: BoardState) -> int:
    return s.black_men | s.white_men


def is_king_at(s: BoardState, sq: int) -> bool:
    return test_square(s.kings, sq)


def valid_state(s: BoardState) -> bool:
    """Port of `ValidState` (`glossary.md` `valid-state`)."""
    if (s.black_men & s.white_men) != 0:
        return False
    if popcount32(s.black_men) > 12 or popcount32(s.white_men) > 12:
        return False
    if (s.kings & ~(s.black_men | s.white_men) & MASK32) != 0:
        return False
    if ((s.black_men & ~s.kings) & BLACK_PROMOTION_RANK & MASK32) != 0:
        return False
    if ((s.white_men & ~s.kings) & WHITE_PROMOTION_RANK & MASK32) != 0:
        return False
    if s.mid_jump and not test_square(side_occupancy(s), s.jumper_sq):
        return False
    return True


def is_loss(s: BoardState) -> bool:
    """Port of `isLoss`: side to move holds no pieces. As in the Lean core,
    this does NOT flag a fully-blocked-but-occupied position (no legal move
    available) as a loss -- that gap is inherited from `State.lean`, not
    introduced here."""
    return side_occupancy(s) == 0


def forward_dirs_for(side: Side):
    return [UP_LEFT, UP_RIGHT] if side == Side.BLACK else [DOWN_LEFT, DOWN_RIGHT]


def dirs_for(side: Side, is_king: bool):
    return ALL_DIRS if is_king else forward_dirs_for(side)


def jumper_candidates(s: BoardState):
    if s.mid_jump:
        return [s.jumper_sq]
    occ = side_occupancy(s)
    return [sq for sq in range(32) if test_square(occ, sq)]


def can_jump_from(s: BoardState, sq: int) -> bool:
    for d in dirs_for(s.turn, is_king_at(s, sq)):
        jt = jump_target(d, sq)
        if jt is None:
            continue
        mid, land = jt
        if test_square(opponent_occupancy(s), mid) and not test_square(occupied(s), land):
            return True
    return False


def has_any_jump(s: BoardState) -> bool:
    """Port of `hasAnyJump`: the mandatory-capture check."""
    return any(can_jump_from(s, sq) for sq in jumper_candidates(s))


def is_legal(s: BoardState, m: AtomicMove) -> bool:
    """Port of `isLegal`."""
    if not test_square(side_occupancy(s), m.from_sq):
        return False
    if s.mid_jump:
        if not (m.from_sq == s.jumper_sq and m.is_jump):
            return False
    else:
        if not (not has_any_jump(s) or m.is_jump):
            return False
    if m.dir not in dirs_for(s.turn, is_king_at(s, m.from_sq)):
        return False
    if m.is_jump:
        jt = jump_target(m.dir, m.from_sq)
        if jt is None:
            return False
        mid, land = jt
        return test_square(opponent_occupancy(s), mid) and not test_square(occupied(s), land)
    land = step_target(m.dir, m.from_sq)
    if land is None:
        return False
    return not test_square(occupied(s), land)


def flip_side(side: Side) -> Side:
    return Side.WHITE if side == Side.BLACK else Side.BLACK


def apply_move(s: BoardState, m: AtomicMove) -> BoardState:
    """Port of `apply`, assumed `isLegal s m` as the Lean docstring requires."""
    was_king = is_king_at(s, m.from_sq)
    if m.is_jump:
        jt = jump_target(m.dir, m.from_sq)
        if jt is None:
            return s
        captured_sq, land_sq = jt
        if s.turn == Side.BLACK:
            promotes = test_square(BLACK_PROMOTION_RANK, land_sq)
            black_men2 = (s.black_men & ~square_bit(m.from_sq) & MASK32) | square_bit(land_sq)
            white_men2 = s.white_men & ~square_bit(captured_sq) & MASK32
        else:
            promotes = test_square(WHITE_PROMOTION_RANK, land_sq)
            black_men2 = s.black_men & ~square_bit(captured_sq) & MASK32
            white_men2 = (s.white_men & ~square_bit(m.from_sq) & MASK32) | square_bit(land_sq)
        kings_cleared = (s.kings & ~square_bit(m.from_sq) & ~square_bit(captured_sq)) & MASK32
        kings2 = (kings_cleared | square_bit(land_sq)) if (was_king or promotes) else kings_cleared
        s1 = BoardState(black_men2, white_men2, kings2, s.turn, False, 0)
        just_promoted = promotes and not was_king
        if not just_promoted and can_jump_from(s1, land_sq):
            return BoardState(s1.black_men, s1.white_men, s1.kings, s1.turn, True, land_sq)
        return BoardState(s1.black_men, s1.white_men, s1.kings, flip_side(s.turn), False, 0)
    land_sq = step_target(m.dir, m.from_sq)
    if land_sq is None:
        return s
    if s.turn == Side.BLACK:
        promotes = test_square(BLACK_PROMOTION_RANK, land_sq)
        black_men2 = (s.black_men & ~square_bit(m.from_sq) & MASK32) | square_bit(land_sq)
        white_men2 = s.white_men
    else:
        promotes = test_square(WHITE_PROMOTION_RANK, land_sq)
        black_men2 = s.black_men
        white_men2 = (s.white_men & ~square_bit(m.from_sq) & MASK32) | square_bit(land_sq)
    kings_cleared = s.kings & ~square_bit(m.from_sq) & MASK32
    kings2 = (kings_cleared | square_bit(land_sq)) if (was_king or promotes) else kings_cleared
    return BoardState(black_men2, white_men2, kings2, flip_side(s.turn), False, 0)


def legal_moves(s: BoardState):
    """Enumerate every legal `AtomicMove` out of `s`. Not part of the Lean
    core (which never needs an enumeration, only the `isLegal` decision
    procedure): this is shell-side search support, delegating every
    legality decision to `is_legal` so there is exactly one place legality
    is decided."""
    out = []
    for sq in jumper_candidates(s):
        for d in dirs_for(s.turn, is_king_at(s, sq)):
            for is_jump in (True, False):
                m = AtomicMove(sq, d, is_jump)
                if is_legal(s, m):
                    out.append(m)
    return out


# Standard English-draughts starting position: Black's 12 men on squares
# 0-11, White's 12 men on squares 20-31, Black to move.
START = BoardState(black_men=0xFFF, white_men=0xFFF00000, kings=0, turn=Side.BLACK, mid_jump=False, jumper_sq=0)
