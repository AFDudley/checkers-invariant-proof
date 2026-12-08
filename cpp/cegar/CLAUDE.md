# `cpp/cegar/` — P11 Exit-Boundary Closure Kernel

`cegar_close.cpp` is the only consumer of
`cpp/retrograde/board_rank.hpp`'s origin-tagged full-turn move generator
(`generateFullTurnSuccessorsTagged`) — zero Python-side move generation
exists anywhere in `cegar/hybrid_cegar.py` (P11). It reads
`cpp/retrograde/solve_tb.cu`'s `tb_dump.bin` (the same dump P08's
`baselines/run_baselines.py` also reads), builds a flat tagged CSR edge list
over every one of the 12,817,672 non-degenerate `(board, turn)` states
exactly ONCE (the only place move generation itself happens), then runs
every P10 candidate's bidirectional CEGAR exit-boundary fixpoint — TRUE
LOSS exclusion, White's forced-loss obligation, Black's policy
repair/close/weaken obligation — as pure array arithmetic over that one
CSR, exhaustively over the candidate's ENTIRE surviving board set (never a
bounded sample). A tagged edge whose move captures the opponent's LAST
piece lands on a board `board_rank.hpp`'s material-sliced engine ranks
(chk-909) but that is outside this file's own non-degenerate-only
`d.numBoards` arrays; `buildTaggedEdges` encodes such an edge's `child` as
the `CKR_CEGAR_TERMINAL_WIN` sentinel instead of an out-of-range board
index, and every consumer below branches on it as "this move wins
outright" rather than indexing `F`/`d.cls` out of bounds.

Input/output are both flat binary/JSON files (`argv[1..3]`): a candidates
file of per-candidate `F` membership + `pi`'s chosen `(fromSq, dir, isJump)`
arrays (one `uint8` per board each), and a JSON array of per-candidate
closure counts `cegar/hybrid_cegar.py` folds into `reports/cegar_4pc.json`'s
Pareto points. The per-candidate pass bound (`boardsInFInitial + 2`) is
proven sufficient — not a guessed cap — because each pass that changes
anything excludes at least one previously-surviving board and exclusions
never un-happen; exceeding it aborts with a fatal error, never a silent
truncation.
