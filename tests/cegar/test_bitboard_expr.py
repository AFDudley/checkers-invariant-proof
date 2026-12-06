"""`cegar/bitboard_expr.py` node-by-node `eval`/`size` correctness. The
oracle is arithmetic: each assertion's expected value is computed from the
plain bitmask semantics the node claims to implement, not pinned from a run
of the code under test."""

import unittest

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


class BitboardExprTest(unittest.TestCase):
    def test_mask_leaves_read_the_named_field(self) -> None:
        s = _state(black=square_bit(3), white=square_bit(9), kings=square_bit(9))
        self.assertEqual(BlackMask().eval(s), square_bit(3))
        self.assertEqual(WhiteMask().eval(s), square_bit(9))
        self.assertEqual(KingsMask().eval(s), square_bit(9))
        self.assertEqual(ConstMask(0x0F).eval(s), 0x0F)

    def test_and_or_not_mask_combinators(self) -> None:
        s = _state(black=0b1100, white=0b0110)
        self.assertEqual(AndMask(BlackMask(), WhiteMask()).eval(s), 0b0100)
        self.assertEqual(NotMask(ConstMask(0)).eval(s) & 0xFFFFFFFF, 0xFFFFFFFF)

    def test_diagonal_shift_matches_lean_shift_amounts(self) -> None:
        b = 1  # bit 0
        self.assertEqual(diagonal_shift(Diagonal.NORTH_EAST, b), (1 << 4))
        self.assertEqual(diagonal_shift(Diagonal.NORTH_WEST, b), (1 << 3))
        self.assertEqual(diagonal_shift(Diagonal.SOUTH_EAST, 1 << 5), (1 << 2))
        self.assertEqual(diagonal_shift(Diagonal.SOUTH_WEST, 1 << 5), (1 << 1))

    def test_is_empty_and_is_subset(self) -> None:
        s = _state(black=square_bit(5))
        self.assertIs(IsEmpty(ConstMask(0)).eval(s), True)
        self.assertIs(IsEmpty(BlackMask()).eval(s), False)
        self.assertIs(IsSubset(ConstMask(0), BlackMask()).eval(s), True)
        self.assertIs(IsSubset(BlackMask(), ConstMask(0)).eval(s), False)

    def test_popcount_at_most(self) -> None:
        s = _state(black=square_bit(0) | square_bit(1) | square_bit(2))
        self.assertIs(PopcountAtMost(3, BlackMask()).eval(s), True)
        self.assertIs(PopcountAtMost(2, BlackMask()).eval(s), False)

    def test_men_mask_and_king_mask_split_by_kings_field(self) -> None:
        s = _state(black=square_bit(1) | square_bit(2), kings=square_bit(1))
        self.assertEqual(men_mask(BlackMask()).eval(s), square_bit(2))
        self.assertEqual(king_mask(BlackMask()).eval(s), square_bit(1))

    def test_and_e_or_e_not_e_short_circuit_semantics(self) -> None:
        s = _state(black=square_bit(0))
        true_expr = IsEmpty(ConstMask(0))
        false_expr = IsEmpty(BlackMask())
        self.assertIs(AndE(true_expr, false_expr).eval(s), False)
        self.assertIs(OrE(true_expr, false_expr).eval(s), True)
        self.assertIs(NotE(false_expr).eval(s), True)

    def test_ast_size_counts_every_node(self) -> None:
        # IsEmpty(AndMask(BlackMask(), WhiteMask())): 1 (IsEmpty) + 1 (AndMask) + 1 + 1 = 4
        expr = IsEmpty(AndMask(BlackMask(), WhiteMask()))
        self.assertEqual(expr.size(), 4)
        self.assertEqual(PopcountAtMost(2, BlackMask()).size(), 2)


if __name__ == "__main__":
    unittest.main()
