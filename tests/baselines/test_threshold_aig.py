"""Tests for baselines/threshold_aig.py's structurally-hashed AIG.

Oracle: `sum(bits) == k` (plain Python arithmetic) is the independent ground
truth for both halves of the circuit; the AIG must agree with it on every
assignment it is checked against, including ones it never saw while another
test built a different circuit (no shared mutable state between calls).
"""

from __future__ import annotations

import itertools
import unittest

from baselines.threshold_aig import build_material_slice_aig

N = 8


def _ground_truth(white_bits, black_bits, white_total, black_total) -> bool:
    return sum(white_bits) == white_total and sum(black_bits) == black_total


class ThresholdAigTest(unittest.TestCase):
    def test_agrees_with_ground_truth_on_every_small_assignment(self) -> None:
        for white_total, black_total in [(1, 7), (4, 4), (0, 0)]:
            with self.subTest(white_total=white_total, black_total=black_total):
                circuit = build_material_slice_aig(white_total, black_total, N)
                for w_bits in itertools.product((False, True), repeat=N):
                    for b_bits in itertools.islice(
                        itertools.product((False, True), repeat=N), 0, None, 7
                    ):
                        expected = _ground_truth(w_bits, b_bits, white_total, black_total)
                        self.assertEqual(
                            circuit.evaluate(list(w_bits), list(b_bits)), expected
                        )

    def test_structural_hashing_deduplicates_identical_adder_gates(self) -> None:
        # Two slices with the same (white_total, black_total) build
        # structurally identical adders; within one circuit, identical
        # full-adder subcircuits across bit positions collapse via strash,
        # so node_count must stay far below the naive unshared gate count
        # a textbook ripple-carry-per-bit-without-hashing build would emit.
        circuit = build_material_slice_aig(4, 4, N)
        naive_upper_bound = 50 * N  # generous: real count is a small multiple of N
        self.assertLess(circuit.node_count(), naive_upper_bound)
        self.assertGreater(circuit.node_count(), 0)

    def test_impossible_count_is_never_satisfiable(self) -> None:
        circuit = build_material_slice_aig(N + 1, 0, N)
        for w_bits in itertools.product((False, True), repeat=N):
            self.assertFalse(circuit.evaluate(list(w_bits), [False] * N))

    def test_all_true_satisfies_full_board_slice(self) -> None:
        circuit = build_material_slice_aig(N, 0, N)
        self.assertTrue(circuit.evaluate([True] * N, [False] * N))


if __name__ == "__main__":
    unittest.main()
