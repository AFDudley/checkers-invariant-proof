"""`cegar/policy.py`: `material_eval` arithmetic and `make_policy`'s move
selection on small hand-built boards where the correct move is obvious by
inspection (the oracle is "which move wins material," independent of the
minimax implementation's internals)."""

from cegar.board import BoardState, Side, square_bit
from cegar.policy import make_policy, material_eval


def test_material_eval_counts_men_and_weights_kings():
    s = BoardState(square_bit(0), square_bit(1) | square_bit(2), square_bit(1), Side.BLACK, False, 0)
    # Black: 1 man = 1.0. White: 1 king (1.5) + 1 man (1.0) = 2.5.
    assert material_eval(s, Side.BLACK) == 1.0 - 2.5
    assert material_eval(s, Side.WHITE) == 2.5 - 1.0


def test_depth0_policy_prefers_the_capture_that_wins_material():
    """Black man at 9 can either jump White's man at 14 (winning a piece)
    or step quietly elsewhere -- but the mandatory-capture rule means only
    the jump is even legal here, so depth-0 greedy selection must return
    it."""
    board = BoardState(square_bit(9), square_bit(14), 0, Side.BLACK, False, 0)
    policy = make_policy(0)
    move = policy(board)
    assert move is not None
    assert move.is_jump is True
    assert move.from_sq == 9


def test_policy_returns_none_with_no_legal_moves():
    # Black has no pieces at all: no legal move exists.
    board = BoardState(0, square_bit(14), 0, Side.BLACK, False, 0)
    policy = make_policy(2)
    assert policy(board) is None


def test_policy_raises_on_whites_turn():
    board = BoardState(square_bit(9), square_bit(14), 0, Side.WHITE, False, 0)
    policy = make_policy(0)
    try:
        policy(board)
        assert False, "expected ValueError selecting a move on White's turn"
    except ValueError:
        pass
