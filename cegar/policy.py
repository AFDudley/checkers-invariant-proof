"""Black's `PolicyExpr.select` counterpart (`glossary.md` `policy-expr`): a
deterministic Skolem move selector `BoardState -> AtomicMove`. Implemented
as a bounded-depth minimax search over a material-plus-king evaluation
rather than reified as a literal `PolicyExpr` `ite`-tree -- synthesizing a
single closed-form decision tree that reproduces a depth-`d` minimax
oracle over every reachable state is a distinct, much harder distillation
problem this pebble does not attempt. `cegar/hybrid_cegar.py` therefore
counts only the `BitboardExpr` fortress toward `AST(F)` in its proof-size
metric and documents the omitted `AST(π)` term rather than inventing a
number for it.
"""

from cegar.board import BoardState, Side, apply_move, is_loss, legal_moves, popcount32

NEG_INF = float("-inf")


def material_eval(s: BoardState, perspective: Side) -> float:
    """Men count one point, kings 1.5, from `perspective`'s side."""

    def score(men: int, kings: int) -> float:
        return popcount32(men & ~kings & 0xFFFFFFFF) + 1.5 * popcount32(men & kings & 0xFFFFFFFF)

    black_score = score(s.black_men, s.kings)
    white_score = score(s.white_men, s.kings)
    return (black_score - white_score) if perspective == Side.BLACK else (white_score - black_score)


def minimax(s: BoardState, depth: int, perspective: Side) -> float:
    """`perspective` maximizes on its own turn and minimizes on the
    opponent's; a state with no legal move is scored as a loss for the
    side to move (even though `is_loss` itself is occupancy-only, per
    `board.py`'s documented gap) since no legal move is losing in real
    English draughts and a move-selecting policy must treat it as such."""
    if is_loss(s):
        return NEG_INF if s.turn == perspective else -NEG_INF
    moves = legal_moves(s)
    if not moves:
        return NEG_INF if s.turn == perspective else -NEG_INF
    if depth == 0:
        return material_eval(s, perspective)
    values = [minimax(apply_move(s, m), depth - 1, perspective) for m in moves]
    return max(values) if s.turn == perspective else min(values)


def make_policy(depth: int):
    """Build Black's depth-`depth` lookahead policy. `depth=0` picks the
    move with the best immediate resulting material (no further search);
    `depth=d>0` runs a `d`-ply minimax one level deeper than that at the
    root (the root move enumeration plus `depth - 1` further plies),
    matching the pebble's `d`-ply lookahead-depth parameter. Move ties are
    broken by a fixed `AtomicMove` field order so the policy is
    deterministic, as `PolicyExpr.select` must be."""

    def policy(s: BoardState):
        if s.turn != Side.BLACK:
            raise ValueError("make_policy only selects Black's move")
        moves = legal_moves(s)
        if not moves:
            return None
        if depth == 0:
            return max(
                moves,
                key=lambda m: (material_eval(apply_move(s, m), Side.BLACK), -m.from_sq, -m.dir, m.is_jump),
            )
        best_value = None
        best_move = None
        for m in moves:
            value = minimax(apply_move(s, m), depth - 1, Side.BLACK)
            if best_value is None or value > best_value:
                best_value = value
                best_move = m
        return best_move

    return policy
