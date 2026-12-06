"""Python mirror of `CheckersCore.MaskExpr`/`BitboardExpr`
(`lean/CheckersCore/Invariant.lean`, `glossary.md` `bitboard-expr`): a
strict typed AST, one class per Lean constructor, each owning only the
fields that constructor carries -- no tagged-untyped payload, no raw
`int`/`str` board encoding escapes as anything but one of these node types.
`eval` is a direct transcription of `MaskExpr.eval`/`BitboardExpr.eval`;
`size` (an AST node count, not present in the Lean source) is this module's
own addition, used by `cegar/hybrid_cegar.py` as the `AST(F)` term of
`process.md`'s `AST(F) + AST(π) + |T|` proof-size metric.
"""

from dataclasses import dataclass
from enum import IntEnum
from typing import Union

from cegar.board import MASK32, BoardState, popcount32


class Diagonal(IntEnum):
    NORTH_EAST = 0
    NORTH_WEST = 1
    SOUTH_EAST = 2
    SOUTH_WEST = 3


def diagonal_shift(d: Diagonal, b: int) -> int:
    """Port of `Diagonal.shift`."""
    if d == Diagonal.NORTH_EAST:
        return (b << 4) & MASK32
    if d == Diagonal.NORTH_WEST:
        return (b << 3) & MASK32
    if d == Diagonal.SOUTH_EAST:
        return (b >> 3) & MASK32
    return (b >> 4) & MASK32


# --- MaskExpr: one class per `CheckersCore.MaskExpr` constructor ------------


@dataclass(frozen=True)
class BlackMask:
    def eval(self, s: BoardState) -> int:
        return s.black_men

    def size(self) -> int:
        return 1


@dataclass(frozen=True)
class WhiteMask:
    def eval(self, s: BoardState) -> int:
        return s.white_men

    def size(self) -> int:
        return 1


@dataclass(frozen=True)
class KingsMask:
    def eval(self, s: BoardState) -> int:
        return s.kings

    def size(self) -> int:
        return 1


@dataclass(frozen=True)
class ConstMask:
    m: int

    def eval(self, s: BoardState) -> int:
        return self.m

    def size(self) -> int:
        return 1


@dataclass(frozen=True)
class AndMask:
    l: "MaskExpr"
    r: "MaskExpr"

    def eval(self, s: BoardState) -> int:
        return self.l.eval(s) & self.r.eval(s)

    def size(self) -> int:
        return 1 + self.l.size() + self.r.size()


@dataclass(frozen=True)
class OrMask:
    l: "MaskExpr"
    r: "MaskExpr"

    def eval(self, s: BoardState) -> int:
        return self.l.eval(s) | self.r.eval(s)

    def size(self) -> int:
        return 1 + self.l.size() + self.r.size()


@dataclass(frozen=True)
class NotMask:
    e: "MaskExpr"

    def eval(self, s: BoardState) -> int:
        return (~self.e.eval(s)) & MASK32

    def size(self) -> int:
        return 1 + self.e.size()


@dataclass(frozen=True)
class ShiftMask:
    d: Diagonal
    e: "MaskExpr"

    def eval(self, s: BoardState) -> int:
        return diagonal_shift(self.d, self.e.eval(s))

    def size(self) -> int:
        return 1 + self.e.size()


MaskExpr = Union[BlackMask, WhiteMask, KingsMask, ConstMask, AndMask, OrMask, NotMask, ShiftMask]


# --- BitboardExpr: one class per `CheckersCore.BitboardExpr` constructor ----


@dataclass(frozen=True)
class IsEmpty:
    e: MaskExpr

    def eval(self, s: BoardState) -> bool:
        return self.e.eval(s) == 0

    def size(self) -> int:
        return 1 + self.e.size()


@dataclass(frozen=True)
class IsSubset:
    l: MaskExpr
    r: MaskExpr

    def eval(self, s: BoardState) -> bool:
        return (self.l.eval(s) & ~self.r.eval(s) & MASK32) == 0

    def size(self) -> int:
        return 1 + self.l.size() + self.r.size()


@dataclass(frozen=True)
class PopcountAtMost:
    bound: int
    e: MaskExpr

    def eval(self, s: BoardState) -> bool:
        return popcount32(self.e.eval(s)) <= self.bound

    def size(self) -> int:
        return 1 + self.e.size()


@dataclass(frozen=True)
class Adjacent:
    d: Diagonal
    from_: MaskExpr
    to: MaskExpr

    def eval(self, s: BoardState) -> bool:
        return (diagonal_shift(self.d, self.from_.eval(s)) & self.to.eval(s)) != 0

    def size(self) -> int:
        return 1 + self.from_.size() + self.to.size()


@dataclass(frozen=True)
class AndE:
    l: "BitboardExpr"
    r: "BitboardExpr"

    def eval(self, s: BoardState) -> bool:
        return self.l.eval(s) and self.r.eval(s)

    def size(self) -> int:
        return 1 + self.l.size() + self.r.size()


@dataclass(frozen=True)
class OrE:
    l: "BitboardExpr"
    r: "BitboardExpr"

    def eval(self, s: BoardState) -> bool:
        return self.l.eval(s) or self.r.eval(s)

    def size(self) -> int:
        return 1 + self.l.size() + self.r.size()


@dataclass(frozen=True)
class NotE:
    e: "BitboardExpr"

    def eval(self, s: BoardState) -> bool:
        return not self.e.eval(s)

    def size(self) -> int:
        return 1 + self.e.size()


@dataclass(frozen=True)
class Quiesce:
    fuel: int
    e: "BitboardExpr"

    def eval(self, s: BoardState) -> bool:
        return self.e.eval(s)

    def size(self) -> int:
        return 1 + self.e.size()


BitboardExpr = Union[IsEmpty, IsSubset, PopcountAtMost, Adjacent, AndE, OrE, NotE, Quiesce]


def men_mask(side_mask: MaskExpr) -> MaskExpr:
    return AndMask(side_mask, NotMask(KingsMask()))


def king_mask(side_mask: MaskExpr) -> MaskExpr:
    return AndMask(side_mask, KingsMask())
