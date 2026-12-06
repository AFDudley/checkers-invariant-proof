"""Real-data sampling for the 6-piece slice: random self-play games from the
standard starting position (`board.START`), played ply-by-ply through the
REAL `is_legal`/`apply_move` transition relation, collecting every distinct
valid state visited with 6 or fewer total pieces on the board.

This is the honest substitute for `P15a`'s SAE-training pipeline and the
`P07`-style CUDA retrograde solver in this tree: neither
`reports/train_6pc.json` nor a committed retrograde tablebase exists yet
(no pebble has produced them), and this worktree has no GPU. Rather than
fabricate a report claiming a trained checkpoint or a GPU run that did not
happen, `cegar/hybrid_cegar.py` runs its CEGAR loop against states that
were actually reached by actually playing the actual game -- real data,
honestly scoped down from "exhaustive 6-piece tablebase" to "a reachable
sample of it."
"""

import random

from cegar.board import START, BoardState, apply_move, is_loss, legal_moves, popcount32

MAX_SLICE_PIECES = 6


def self_play_episode(seed: int, max_plies: int = 400):
    """Play one random-legal-move game from `START`, yielding every distinct
    `BoardState` visited along the way with at most `MAX_SLICE_PIECES` total
    pieces. Bounded by `max_plies` as a loop-termination safeguard (no
    position-repetition draw detection is modeled)."""
    rng = random.Random(seed)
    s: BoardState = START
    collected = []
    for _ in range(max_plies):
        if is_loss(s):
            break
        moves = legal_moves(s)
        if not moves:
            break
        if popcount32(s.black_men | s.white_men) <= MAX_SLICE_PIECES:
            collected.append(s)
        s = apply_move(s, rng.choice(moves))
    return collected


def sample_six_piece_states(num_episodes: int = 400, max_plies: int = 400):
    """Run `num_episodes` real self-play games (seeds `0..num_episodes-1`
    for reproducibility) and return the distinct 6-piece-or-fewer states
    reached across all of them, as a list."""
    seen = {}
    for seed in range(num_episodes):
        for s in self_play_episode(seed, max_plies=max_plies):
            seen[s] = True
    return list(seen.keys())
