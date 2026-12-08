# `cpp/retrograde/` — CUDA Retrograde WLD Solver

`board_rank.hpp` owns the untrusted-shell move generator (`docs/process.md`
Layer 2, pebble P07): a dense combinatorial ranking of every `<=4`-piece
board and both an untagged and an origin-tagged full-turn move generator
(`generateFullTurnSuccessors`/`generateFullTurnSuccessorsTagged`) ported once
from `lean/CheckersCore/Transition.lean`. Every function is a composition of
`cpp/generated/checkers_ir.cuh`'s Lean-generated atomic transition
primitives — never a second copy of board geometry or move legality. It is
the **only** hand-written move generator in the tree, and it has exactly
three consumers, all of which `#include` it rather than reimplementing it:
`solve_tb.cu` (the retrograde solve below), `baselines/ckr_bridge.cpp` (the
ctypes bridge `baselines/run_baselines.py`, P08, binds Python feature
extraction against), and `cpp/cegar/cegar_close.cpp` (P11's exit-boundary
closure kernel, the only consumer of the tagged generator).

`solve_tb.cu` is the retrograde tablebase solver: pins `board_rank.hpp`'s
generated transition kernel against two differential regression examples
committed in `Transition.lean`, then runs a Win/Loss/Draw retrograde
backward-induction fixpoint. Two interchangeable backends (`#ifdef
__CUDACC__` CUDA device sweep for kelce's RTX 5090; a host CPU
predecessor-BFS fallback for every `nvcc`-less build) share every
`board_rank.hpp` geometry/move-generation function. Writes
`reports/slices_4pc.json`.

An optional 3rd CLI arg (`solve_tb <ir> <json-out> [dump-path]`) additionally
writes a flat binary dump of every board and its exact WLD classification
(`writeStateDump`) — the full retrograde oracle both `cegar/hybrid_cegar.py`
(P11) and `baselines/run_baselines.py` (P08) recompile, rerun, and consume,
never a second computation of the WLD fixpoint above. The default 2-arg
invocation is unchanged.
