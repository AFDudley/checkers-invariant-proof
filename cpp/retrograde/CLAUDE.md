# `cpp/retrograde/` — CUDA Retrograde WLD Solver

`board_rank.hpp` owns the untrusted-shell move generator (`docs/process.md`
Layer 2, pebble P07): a MATERIAL-SLICED combinatorial ranking of every
non-degenerate (`black_total >= 1 && white_total >= 1`) `<=CKR_MAX_PIECES`-
piece board (`rankSlice`/`unrankSlice`, one exact combinatorial-number-system
per `(bm, bk, wm, wk)` material class, offset into a single dense
`uint64_t` index by `encodeFull`/`unrankFull`), and both an untagged and an
origin-tagged full-turn move generator
(`generateFullTurnSuccessors`/`generateFullTurnSuccessorsTagged`) ported once
from `lean/CheckersCore/Transition.lean`. Degenerate (one side at zero
pieces) boards are never part of the reported manifest, but DO still have an
index (an appended slice range past every non-degenerate one) so a move
that captures the opponent's last piece can still be ranked -- it lands on
a genuine graph leaf (zero legal moves, an immediate loss for whoever is
now on move), never on an assertion failure. Every function is a
composition of `cpp/generated/checkers_ir.cuh`'s Lean-generated atomic
transition primitives — never a second copy of board geometry or move
legality. It is the **only** hand-written move generator in the tree, and
it has exactly three consumers, all of which `#include` it rather than
reimplementing it: `solve_tb.cu` (the retrograde solve below),
`baselines/ckr_bridge.cpp` (the ctypes bridge `baselines/run_baselines.py`,
P08, binds Python feature extraction against), and `cpp/cegar/cegar_close.cpp`
(P11's exit-boundary closure kernel, the only consumer of the tagged
generator — it treats a tagged edge landing on a degenerate leaf as the
`CKR_CEGAR_TERMINAL_WIN` sentinel: an outright win, never an out-of-bounds
lookup into its own non-degenerate-only board arrays).

`solve_tb.cu` is the retrograde tablebase solver: pins `board_rank.hpp`'s
generated transition kernel against two differential regression examples
committed in `Transition.lean`, then runs a Win/Loss/Draw retrograde
backward-induction fixpoint over the FULL address space (non-degenerate
boards plus the degenerate leaves their winning captures land on), but
reports (`reports/slices_4pc.json`, the state dump) only the non-degenerate
prefix. Two interchangeable backends (`#ifdef __CUDACC__` a
DOUBLE-BUFFERED — `dClsIn`/`dClsOut`, `dDistIn`/`dDistOut`, swapped every
sweep so no thread ever reads a sibling's in-progress write — CUDA device
sweep for kelce's RTX 5090; a host CPU predecessor-BFS fallback for every
`nvcc`-less build) share every `board_rank.hpp` geometry/move-generation
function. WLD classification packs into a `uint8_t` (`CLS_UNKNOWN=0`,
`CLS_WIN=1`, `CLS_LOSS=2` — only 2 of its 8 bits ever used) alongside a
separate `uint8_t` `distance_plies`, `0xFF` reserved to mean unset/draw.
`--max-pieces {4,6,8}` parameterizes the slice (default 4); `piece_count` in
the JSON output always reflects the value actually solved.

An optional 3rd CLI arg (`solve_tb <ir> <json-out> [dump-path]`) additionally
writes a flat binary dump of every non-degenerate board and its exact WLD
classification (`writeStateDump`) — the full retrograde oracle both
`cegar/hybrid_cegar.py` (P11) and `baselines/run_baselines.py` (P08)
recompile, rerun, and consume, never a second computation of the WLD
fixpoint above. The default 2-arg invocation is unchanged.

