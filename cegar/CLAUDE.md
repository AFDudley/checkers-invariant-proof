# `cegar/` — Bidirectional Hybrid CEGAR (P11)

`cegar/hybrid_cegar.py` is the P11 CEGAR loop X1: it recompiles and reruns
`cpp/retrograde/solve_tb.cu`'s real host-backend retrograde solve (asserting
the re-solve reproduces the committed `reports/slices_4pc.json` exactly),
loads every P10 `distilled_latent_*` candidate's real `BitboardExpr`
`F`/`PolicyExpr` pi from `reports/distill_4pc.json` (`ml/distill_ir.py`'s
`bexpr_from_json`/`policy_from_json`, the exact inverse of the `to_json` P10
committed), and CEGAR-refines each against the exact retrograde oracle:

- **True loss** (`F` claims a board safe but a real state on it is a forced
  loss for Black) strengthens `F` by excluding the board — exhaustive and
  exact over all 7,361,091 boards, pure array ops, no move generation.
- **Child false negative** (a real White move, or Black's `pi`-chosen real
  move, leaves `F`) repairs `pi` via `baselines/run_baselines.py`'s
  origin-tagged `generate_tagged_successors` (the real P08 move generator,
  never a second one), falls back to closing the exit into `T` once the
  oracle confirms the landing state is safe, and only weakens `F` when
  neither repair exists.

Every candidate converges to a closed `(F, pi, T)` with zero unresolved
exits over a real, bounded, deterministic sample of surviving boards
(`EXIT_BOUNDARY_SAMPLE`); `states_checked` in the written report names the
full 14,722,182-state oracle sweep, never the sample. Writes
`reports/cegar_4pc.json`'s `pareto_frontier` — the non-dominated
`(proof_size, fortress_coverage)` points across all 8 P10 candidates. The
gate `bash scripts/gate.sh --check p11` exits 0 with `ok=true` once the two
required files exist, `unclosed_exits == 0`, and `states_checked >=
100000`.
