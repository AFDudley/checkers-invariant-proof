"""Tests for baselines/explicit_baseline.py's exact state count + compression."""

from __future__ import annotations

import lzma
import math
import unittest

from baselines.explicit_baseline import representative_board, run_explicit, state_count
from baselines.slices import BOARD_SQUARES, MaterialSlice


class ExplicitBaselineTest(unittest.TestCase):
    def test_state_count_matches_independent_multinomial_formula(self) -> None:
        s = MaterialSlice(white_men=2, white_kings=1, black_men=3, black_kings=2)
        # Independent oracle: direct multinomial-coefficient arithmetic via
        # math.comb, computed without calling state_count.
        expected = (
            math.comb(32, 2)
            * math.comb(30, 1)
            * math.comb(29, 3)
            * math.comb(26, 2)
        )
        self.assertEqual(state_count(s), expected)

    def test_representative_board_has_the_right_piece_counts(self) -> None:
        s = MaterialSlice(white_men=1, white_kings=2, black_men=3, black_kings=2)
        board = representative_board(s)
        self.assertEqual(len(board), BOARD_SQUARES)
        self.assertEqual(board.count(1), 1)  # WHITE_MAN
        self.assertEqual(board.count(2), 2)  # WHITE_KING
        self.assertEqual(board.count(3), 3)  # BLACK_MAN
        self.assertEqual(board.count(4), 2)  # BLACK_KING
        self.assertEqual(board.count(0), BOARD_SQUARES - 8)

    def test_compressed_bytes_is_a_real_lzma_measurement(self) -> None:
        s = MaterialSlice(white_men=4, white_kings=0, black_men=4, black_kings=0)
        result = run_explicit(s)
        # Independent oracle: recompress the same representative board via a
        # direct lzma.compress call (not through run_explicit) and compare.
        expected_len = len(lzma.compress(representative_board(s), preset=6))
        self.assertEqual(result.compressed_bytes, expected_len)
        self.assertEqual(result.representative_bytes, BOARD_SQUARES)


if __name__ == "__main__":
    unittest.main()
