"""Tests for baselines/threshold_bdd.py's canonical counting ROBDD.

Oracle: brute-force enumeration over a small board (n=8, tractable to
enumerate exhaustively) independently counts satisfying assignments via
`sum(bits) == k`, not via the BDD under test -- a mismatch means the ROBDD
construction is wrong, not merely different.
"""

from __future__ import annotations

import itertools
import unittest

from baselines.threshold_bdd import TERMINAL_0, TERMINAL_1, build_material_slice_bdd

N = 8  # small enough to brute-force 2**(2*8) = 65536 assignments quickly


def _brute_force_satisfying_count(white_total: int, black_total: int) -> int:
    count = 0
    for w_bits in itertools.product((False, True), repeat=N):
        if sum(w_bits) != white_total:
            continue
        for b_bits in itertools.product((False, True), repeat=N):
            if sum(b_bits) == black_total:
                count += 1
    return count


class ThresholdBddTest(unittest.TestCase):
    def test_satisfying_count_matches_brute_force(self) -> None:
        for white_total, black_total in [(1, 7), (4, 4), (3, 5), (0, 0), (8, 8)]:
            with self.subTest(white_total=white_total, black_total=black_total):
                bdd = build_material_slice_bdd(white_total, black_total, N)
                satisfying = 0
                for w_bits in itertools.product((False, True), repeat=N):
                    if sum(w_bits) != white_total:
                        continue
                    for b_bits in itertools.product((False, True), repeat=N):
                        assignment = {f"w{i}": v for i, v in enumerate(w_bits)}
                        assignment.update({f"b{i}": v for i, v in enumerate(b_bits)})
                        if bdd.evaluate(assignment):
                            satisfying += 1
                self.assertEqual(
                    satisfying, _brute_force_satisfying_count(white_total, black_total)
                )

    def test_unreachable_count_is_the_constant_false_function(self) -> None:
        # Independent oracle: more pieces than squares can never be placed.
        bdd = build_material_slice_bdd(white_total=N + 1, black_total=0, board_squares=N)
        self.assertEqual(bdd.root, TERMINAL_0)

    def test_node_count_matches_known_closed_form_structure(self) -> None:
        # For exactly-k-of-n, every reachable node is some (i, r) pair with
        # i in 0..n and r in 0..k, so (n+1)*(k+1) bounds one sub-automaton's
        # node count by construction -- two chained sub-automata (white then
        # black) bound the combined total the same way.
        white_total = black_total = 4
        bdd = build_material_slice_bdd(white_total, black_total, N)
        bound = (N + 1) * (white_total + 1) + (N + 1) * (black_total + 1)
        self.assertLessEqual(bdd.node_count(), bound)
        self.assertGreater(bdd.node_count(), 0)

    def test_all_true_satisfies_full_board_slice(self) -> None:
        bdd = build_material_slice_bdd(N, 0, N)
        assignment = {f"w{i}": True for i in range(N)} | {f"b{i}": False for i in range(N)}
        self.assertTrue(bdd.evaluate(assignment))

    def test_zero_sized_board_is_trivially_true(self) -> None:
        bdd = build_material_slice_bdd(0, 0, board_squares=0)
        self.assertEqual(bdd.root, TERMINAL_1)
        self.assertEqual(bdd.node_count(), 0)


if __name__ == "__main__":
    unittest.main()
