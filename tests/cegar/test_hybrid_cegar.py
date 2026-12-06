"""`cegar/hybrid_cegar.py`: `closure_search`'s three outcomes against small,
hand-built `BoardState` fixtures where the right answer is checkable by
inspection, plus `pareto_frontier_of`'s non-domination filter against
synthetic points whose dominance relation is plain arithmetic."""

import unittest

from cegar.bitboard_expr import AndE, ConstMask, IsEmpty, IsSubset, NotE, WhiteMask
from cegar.board import BoardState, Side, square_bit
from cegar.hybrid_cegar import _dominates, closure_search, pareto_frontier_of
from cegar.policy import make_policy

ALWAYS_TRUE = IsEmpty(ConstMask(0))


class HybridCegarTest(unittest.TestCase):
    def test_closed_when_no_root_satisfies_the_fortress(self) -> None:
        never_true = NotE(ALWAYS_TRUE)
        root = BoardState(square_bit(9), square_bit(14), 0, Side.BLACK, False, 0)
        status, tablebase, checked = closure_search(never_true, make_policy(0), [root])
        self.assertEqual(status, "closed")
        self.assertEqual(tablebase, set())
        self.assertEqual(checked, 0)

    def test_closed_when_blacks_policy_move_has_no_legal_jump_to_continue(self) -> None:
        """Black man pinned mid-jump at square 18 with no White piece adjacent:
        `is_legal` refuses every move (mid-jump demands a further jump), so the
        policy returns `None` and the BFS ends with an empty tablebase."""
        root = BoardState(black_men=square_bit(18), white_men=0, kings=0, turn=Side.BLACK, mid_jump=True, jumper_sq=18)
        status, tablebase, checked = closure_search(ALWAYS_TRUE, make_policy(0), [root])
        self.assertEqual(status, "closed")
        self.assertEqual(tablebase, set())
        self.assertEqual(checked, 1)

    def test_closed_when_white_has_no_legal_move(self) -> None:
        """Mirror of the above on White's turn: `WhiteClosure` enumerates every
        legal move, and there are none."""
        root = BoardState(black_men=0, white_men=square_bit(13), kings=0, turn=Side.WHITE, mid_jump=True, jumper_sq=13)
        status, tablebase, checked = closure_search(ALWAYS_TRUE, make_policy(0), [root])
        self.assertEqual(status, "closed")
        self.assertEqual(tablebase, set())
        self.assertEqual(checked, 1)

    def test_rejected_when_the_fortress_itself_covers_a_lost_state(self) -> None:
        root = BoardState(black_men=0, white_men=square_bit(14), kings=0, turn=Side.BLACK, mid_jump=False, jumper_sq=0)
        status, witness, checked = closure_search(ALWAYS_TRUE, make_policy(0), [root])
        self.assertEqual(status, "rejected")
        self.assertEqual(witness, root)
        self.assertEqual(checked, 1)

    def test_rejected_when_an_exit_boundary_state_is_itself_a_loss(self) -> None:
        """Black jumps White's only man at 9->14->18: White is left with zero
        pieces, so White is immediately lost on the very next turn. A fortress
        that is true at the root but false at that landing state cannot absorb
        the landing state into T (T must satisfy Safety too), so the candidate
        is rejected rather than silently certified."""
        root = BoardState(square_bit(9), square_bit(14), 0, Side.BLACK, False, 0)
        # True only while White still holds exactly square 14.
        fortress = AndE(IsSubset(WhiteMask(), ConstMask(square_bit(14))), NotE(IsEmpty(WhiteMask())))
        status, witness, checked = closure_search(fortress, make_policy(0), [root])
        self.assertEqual(status, "rejected")
        self.assertEqual(witness.white_men, 0)

    def test_capped_when_the_search_budget_is_exhausted_before_closure(self) -> None:
        root = BoardState(square_bit(9), square_bit(14), 0, Side.BLACK, False, 0)
        status, tablebase, checked = closure_search(ALWAYS_TRUE, make_policy(0), [root], cap=0)
        self.assertEqual(status, "capped")
        self.assertEqual(checked, 1)

    def test_pareto_frontier_drops_dominated_points(self) -> None:
        a = {"ast_size": 7, "tablebase_size": 10}
        b = {"ast_size": 10, "tablebase_size": 3}
        dominated = {"ast_size": 10, "tablebase_size": 10}  # worse than both a and b
        tied = {"ast_size": 7, "tablebase_size": 10}  # same as a, not strictly dominated
        frontier = pareto_frontier_of([a, b, dominated, tied])
        self.assertNotIn(dominated, frontier)
        self.assertIn(a, frontier)
        self.assertIn(b, frontier)

    def test_dominates_requires_at_least_one_strict_improvement(self) -> None:
        p = {"ast_size": 5, "tablebase_size": 5}
        self.assertIs(_dominates(p, dict(p)), False)
        self.assertIs(_dominates({"ast_size": 4, "tablebase_size": 5}, p), True)
        self.assertIs(_dominates({"ast_size": 6, "tablebase_size": 5}, p), False)


if __name__ == "__main__":
    unittest.main()
