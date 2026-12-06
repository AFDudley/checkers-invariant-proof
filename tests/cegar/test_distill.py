"""`cegar/distill.py` candidate-family shape tests: parameter ranges,
tagging, and AST-size relationships that must hold by construction."""

import unittest

from cegar.board import BoardState, Side, square_bit
from cegar.distill import material_candidates, region_candidates, region_king_candidates


class DistillTest(unittest.TestCase):
    def test_material_candidates_respect_the_piece_ceiling(self) -> None:
        cands = material_candidates(max_pieces=6)
        for c in cands:
            self.assertLessEqual(c["params"]["men_bound"] + c["params"]["king_bound"], 6)
            self.assertEqual(c["family"], "material")

    def test_region_candidate_confines_each_side_to_its_own_back_rank(self) -> None:
        (cand,) = [c for c in region_candidates([4]) if c["params"]["region_size"] == 4]
        expr = cand["expr"]
        # Black man on square 2 (inside region 0..3): satisfies the Black half.
        inside = BoardState(square_bit(2), 0, 0, Side.BLACK, False, 0)
        self.assertIs(expr.eval(inside), True)
        # Black man on square 10 (outside region 0..3): violates the Black half.
        outside = BoardState(square_bit(10), 0, 0, Side.BLACK, False, 0)
        self.assertIs(expr.eval(outside), False)

    def test_region_king_candidates_add_exactly_an_and_e_and_a_popcount_node(self) -> None:
        """`region_king`'s expr is `AndE(region_only_expr, PopcountAtMost(kb,
        KingsMask()))`: exactly 3 nodes larger than the bare `region` expr (the
        new `AndE` plus the new `PopcountAtMost` plus its `KingsMask` leaf)."""
        region_only = region_candidates([8])[0]["expr"]
        region_king = region_king_candidates([8], [0])[0]["expr"]
        self.assertEqual(region_king.size() - region_only.size(), 3)


if __name__ == "__main__":
    unittest.main()
