"""`cegar/bitboard_expr.py` node-by-node `eval`/`size` correctness. The
oracle is arithmetic: each assertion's expected value is computed from the
plain bitmask semantics the node claims to implement, not pinned from a run
of the code under test."""

from cegar.bitboard_expr import (
    AndE,
    AndMask,
    BlackMask,
    ConstMask,
    Diagonal,
    IsEmpty,
    IsSubset,
    KingsMask,
    NotE,
    NotMask,
    OrE,
    PopcountAtMost,
    WhiteMask,
    diagonal_shift,
    king_mask,
    men_mask,
)
from cegar.board import BoardState, Side, square_bit


def _state(black=0, white=0, kings=0):
    return BoardState(black, white, kings, Side.BLACK, False, 0)


def test_mask_leaves_read_the_named_field():
    s = _state(black=square_bit(3), white=square_bit(9), kings=square_bit(9))
    assert BlackMask().eval(s) == square_bit(3)
    assert WhiteMask().eval(s) == square_bit(9)
    assert KingsMask().eval(s) == square_bit(9)
    assert ConstMask(0x0F).eval(s) == 0x0F


def test_and_or_not_mask_combinators():
    s = _state(black=0b1100, white=0b0110)
    assert AndMask(BlackMask(), WhiteMask()).eval(s) == 0b0100
    assert (NotMask(ConstMask(0)).eval(s) & 0xFFFFFFFF) == 0xFFFFFFFF


def test_diagonal_shift_matches_lean_shift_amounts():
    b = 1  # bit 0
    assert diagonal_shift(Diagonal.NORTH_EAST, b) == (1 << 4)
    assert diagonal_shift(Diagonal.NORTH_WEST, b) == (1 << 3)
    assert diagonal_shift(Diagonal.SOUTH_EAST, 1 << 5) == (1 << 2)
    assert diagonal_shift(Diagonal.SOUTH_WEST, 1 << 5) == (1 << 1)


def test_is_empty_and_is_subset():
    s = _state(black=square_bit(5))
    assert IsEmpty(ConstMask(0)).eval(s) is True
    assert IsEmpty(BlackMask()).eval(s) is False
    assert IsSubset(ConstMask(0), BlackMask()).eval(s) is True
    assert IsSubset(BlackMask(), ConstMask(0)).eval(s) is False


def test_popcount_at_most():
    s = _state(black=square_bit(0) | square_bit(1) | square_bit(2))
    assert PopcountAtMost(3, BlackMask()).eval(s) is True
    assert PopcountAtMost(2, BlackMask()).eval(s) is False


def test_men_mask_and_king_mask_split_by_kings_field():
    s = _state(black=square_bit(1) | square_bit(2), kings=square_bit(1))
    assert men_mask(BlackMask()).eval(s) == square_bit(2)
    assert king_mask(BlackMask()).eval(s) == square_bit(1)


def test_and_e_or_e_not_e_short_circuit_semantics():
    s = _state(black=square_bit(0))
    true_expr = IsEmpty(ConstMask(0))
    false_expr = IsEmpty(BlackMask())
    assert AndE(true_expr, false_expr).eval(s) is False
    assert OrE(true_expr, false_expr).eval(s) is True
    assert NotE(false_expr).eval(s) is True


def test_ast_size_counts_every_node():
    # IsEmpty(AndMask(BlackMask(), WhiteMask())): 1 (IsEmpty) + 1 (AndMask) + 1 + 1 = 4
    expr = IsEmpty(AndMask(BlackMask(), WhiteMask()))
    assert expr.size() == 4
    assert PopcountAtMost(2, BlackMask()).size() == 2
