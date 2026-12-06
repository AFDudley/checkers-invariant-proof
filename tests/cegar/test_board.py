"""Fidelity tests for `cegar/board.py` against `lean/CheckersCore/
Transition.lean`'s own `decide`-checked `example`s -- an oracle independent
of this Python port: these boards and expected outcomes are copied from the
Lean source's hand-computed regression examples, not derived by running the
Python code itself."""

import random
import unittest

from cegar.board import (
    DOWN_LEFT,
    START,
    UP_LEFT,
    UP_RIGHT,
    AtomicMove,
    BoardState,
    Side,
    apply_move,
    has_any_jump,
    is_legal,
    legal_moves,
    square_bit,
    valid_state,
)


class BoardTest(unittest.TestCase):
    def test_jump_setup_board_mandatory_capture(self) -> None:
        """`Transition.lean`'s `jumpSetupBoard`: lone Black man at 9, lone White
        man at 14. `hasAnyJump` holds."""
        board = BoardState(square_bit(9), square_bit(14), 0, Side.BLACK, False, 0)
        self.assertIs(has_any_jump(board), True)

    def test_jump_setup_board_refuses_quiet_move_under_mandatory_capture(self) -> None:
        board = BoardState(square_bit(9), square_bit(14), 0, Side.BLACK, False, 0)
        self.assertIs(is_legal(board, AtomicMove(9, UP_LEFT, False)), False)

    def test_jump_setup_board_accepts_the_only_jump(self) -> None:
        board = BoardState(square_bit(9), square_bit(14), 0, Side.BLACK, False, 0)
        self.assertIs(is_legal(board, AtomicMove(9, UP_RIGHT, True)), True)

    def test_jump_setup_board_apply_captures_and_ends_turn(self) -> None:
        board = BoardState(square_bit(9), square_bit(14), 0, Side.BLACK, False, 0)
        result = apply_move(board, AtomicMove(9, UP_RIGHT, True))
        self.assertEqual(result, BoardState(square_bit(18), 0, 0, Side.WHITE, False, 0))

    def test_promotion_stop_board_ends_turn_despite_further_jump_available(self) -> None:
        """`Transition.lean`'s `promotionStopBoard`: king-row promotion-stop
        rule -- promoting ends the turn even with a further capture
        geometrically available."""
        board = BoardState(square_bit(21), square_bit(25) | square_bit(26), 0, Side.BLACK, False, 0)
        result = apply_move(board, AtomicMove(21, UP_RIGHT, True))
        expected = BoardState(square_bit(30), square_bit(26), square_bit(30), Side.WHITE, False, 0)
        self.assertEqual(result, expected)

    def test_valid_start_position(self) -> None:
        self.assertTrue(valid_state(START))

    def test_apply_move_preserves_validity_across_one_real_game(self) -> None:
        """A real, bounded game from `START`: every `apply_move` of a move
        `legal_moves` itself offered must land back in a `valid_state` -- the
        transition relation never produces a structurally invalid board."""
        rng = random.Random(0)
        s = START
        for _ in range(200):
            moves = legal_moves(s)
            if not moves:
                break
            s = apply_move(s, rng.choice(moves))
            self.assertTrue(valid_state(s))

    def test_black_men_never_move_backward(self) -> None:
        """A non-king Black man's quiet step is always `UP_LEFT`/`UP_RIGHT`
        (`forward_dirs_for`), never `DOWN_LEFT`/`DOWN_RIGHT`: `legal_moves`
        never offers a backward quiet step to a non-king piece."""
        board = BoardState(square_bit(9), square_bit(14) | square_bit(30), 0, Side.BLACK, False, 0)
        moves = legal_moves(board)
        self.assertTrue(all(m.dir in (UP_LEFT, UP_RIGHT) for m in moves if not m.is_jump))
        self.assertNotIn(DOWN_LEFT, [m.dir for m in moves if not m.is_jump])


if __name__ == "__main__":
    unittest.main()
