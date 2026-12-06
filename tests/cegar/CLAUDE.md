# `tests/cegar/` — Tests for `cegar/`

One `test_<module>.py` per `cegar/<module>.py`, each oracle independent of
the implementation under test: `test_board.py`'s expected boards and
outcomes are copied from `lean/CheckersCore/Transition.lean`'s own
`decide`-checked `example`s, not derived by running the Python port;
`test_bitboard_expr.py`/`test_distill.py`/`test_hybrid_cegar.py`/
`test_policy.py`/`test_sampling.py` check plain bitmask/minimax/dominance
arithmetic or hand-built fixtures where the right answer is checkable by
inspection. Run with `python3 -m unittest discover -s tests/cegar -v` from
the repo root with `PYTHONPATH=.` set (no `pytest`, no installed package
manifest in this sandbox).
