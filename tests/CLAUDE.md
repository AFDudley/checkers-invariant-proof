# `tests/` — Untrusted-Shell Pytest Suite

Pytest coverage for `cegar/` (`docs/process.md` Layer 2). Mirrors that
directory's module layout 1:1 (`tests/cegar/test_<module>.py`). Oracles are
either `lean/CheckersCore/Transition.lean`'s own `decide`-checked regression
examples (independent of this Python port) or plain arithmetic/definitional
checks on the function under test's own stated contract -- never a value
pinned by running the implementation. `conftest.py` (repo root) puts the
repo root on `sys.path` so these import `cegar.*` with no packaging config.
