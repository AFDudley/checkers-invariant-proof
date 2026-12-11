# `cegar/` — Bidirectional Hybrid CEGAR (P11)

`cegar/hybrid_cegar.py` is the P11 CEGAR loop X1: it recompiles and reruns
`cpp/retrograde/solve_tb.cu`'s real host-backend retrograde solve (asserting
the re-solve reproduces the committed `reports/slices_4pc.json` exactly),
loads every P10 `distilled_latent_*` candidate's real `BitboardExpr`
`F`/`PolicyExpr` pi AST dicts directly from `reports/distill_4pc.json`
(`lean/CheckersSynth/Emit.lean`'s `bitboardExprToAstJson`/
`policyExprToAstJson`, loaded via plain `json.loads` -- no Python AST
reconstruction of either), and CEGAR-refines each against the exact
retrograde oracle.

All full-turn move generation lives in `cpp/cegar/cegar_close.cpp` (compiled
and run once per `hybrid_cegar.py` invocation): it builds a flat origin-tagged
CSR edge list over every one of the 14,722,182 `(board, turn)` states via
`cpp/retrograde/board_rank.hpp`'s `generateFullTurnSuccessorsTagged` (the
compiled, Lean-generated kernel), then runs every candidate's bidirectional
CEGAR fixpoint as pure array arithmetic over that one CSR -- zero Python-side
move generation anywhere in this pipeline. `hybrid_cegar.py`'s own job is
strictly to evaluate each candidate's real `BitboardExpr`/`PolicyExpr` (the
thing under test) over every board via a vectorized interpreter
(`eval_bexpr_vec`/`select_vec`, cross-checked against the REAL Lean
`CheckersCore.BitboardExpr.eval`/`PolicyExpr.select` via
`lake exe synth_cli --eval-check` on a real random sample every run) and hand
the resulting membership/move arrays to `cegar_close`.

- **True loss** (`F` claims a board safe but a real state on it is a forced
  loss for Black) strengthens `F` by excluding the board — exhaustive and
  exact over all 7,361,091 boards, pure array ops, no move generation.
- **Child false negative** (a real White move, or Black's `pi`-chosen real
  move, leaves `F`) repairs `pi` via the tagged CSR's real successors, falls
  back to closing the exit into `T` once the oracle confirms the landing
  state is safe, and only weakens `F` when neither repair exists.

Every candidate converges to a closed `(F, pi, T)` with zero unresolved exits
over its ENTIRE surviving board set — never a bounded sample. The
per-candidate pass bound (`boards_in_F_initial + 2`) is a proven sufficient
bound (each pass that changes anything excludes at least one previously
surviving board, and exclusions never un-happen), not a guessed cap;
exceeding it is a fatal error in `cegar_close`, never a silent truncation.
`states_checked` in the written report names the full 14,722,182-state
oracle sweep; `exit_boundary_states_examined` per Pareto point names the full
exhaustive re-verification sweep over that candidate's own final surviving
boards (`exit_boundary_states_examined >= boards_in_F_final` always).
Writes `reports/cegar_4pc.json`'s `pareto_frontier` — the non-dominated
`(proof_size, fortress_coverage)` points across all 8 P10 candidates, plus
`relational_atoms_enabled` (the CEGIS atom library's relational `diagRay`
long-diagonal-reach and `popcountOdd` opposition-parity atom families
**actually selected** during this run's CEGIS refinement -- never a static
existence check against the atom library -- cross-checked scalar vs.
vectorized; CEGAR-refinement atoms are otherwise derived strictly from this
candidate's own distilled `grounded_concepts`, never a hand-authored
board-geometry region/rank/col/corner table or per-square exclusion -- see
`build_stratum_atoms`) and
`nn_distill_sourced` (echoing `reports/distill_4pc.json`'s own
`nn_policy_distilled`, asserted true at load time). The gate
`bash scripts/gate.sh --check p11` exits 0 with `ok=true` once the two
required files exist, no `exit_boundary_sample_cap` key is present, every
Pareto point's exit-boundary search is exhaustive and its `unresolved_exits
== 0`, `unclosed_exits == 0`, and `states_checked >= 100000`.
`bash scripts/gate.sh --check sfe-cegar` additionally requires
`relational_atoms_enabled == true`, `nn_distill_sourced == true`,
`excluded_boards == 0`, and `witness_piece_count == 4`.

