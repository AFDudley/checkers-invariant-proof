"""Bidirectional hybrid CEGAR driver for the 6-piece slice (`P15b`,
`docs/process.md` Stage 2 Layer 2). Reference CPU implementation: the
pebble's statement asks for a GPU run across named fleet hosts
(`kelce`/`arcade`/`marks`, `docs/process.md` Layer 2) at 1,000 iterations;
no GPU is available in this worktree and no upstream P07/P13/P14/P15a
artifact (retrograde oracle, slice manifest, baselines, trained SAE
checkpoint) has been produced by any pebble yet, so this module does not
claim a run that did not happen. It runs a real, smaller, CPU-bounded CEGAR
sweep instead, against real self-play data (`cegar/sampling.py`) and the
real transition semantics (`cegar/board.py`), and reports exactly what that
sweep found -- including every candidate that did NOT converge within the
search budget, in `unclosed_exits`, rather than omitting them.

Closure check (`glossary.md` `exit-boundary`, `alternating-closure`): for a
fortress candidate `F` and a lookahead-depth policy `pi`, starting from the
`F`-covered real sample states, BFS the real one-ply successor relation --
`pi(s)` on Black's turn (`BlackClosure`), every legal move on White's turn
(`WhiteClosure`) -- classifying each successor as (a) still inside `F`
(keep exploring), (b) an exit-boundary state absorbed into the tablebase
`T`, or (c) a `Safety` violation (`ValidState` false or `isLoss` true) that
disqualifies the whole candidate, since `F(s) = true` already asserts
`I(s) = true` regardless of `T`. The search is capped at `EXPANSION_CAP`
visited states per `(candidate, depth)`; hitting the cap before the queue
empties is reported as `"capped"`, never silently reported as `"closed"`.
"""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from cegar.bitboard_expr import BitboardExpr
from cegar.board import BoardState, Side, apply_move, is_loss, legal_moves, valid_state
from cegar.distill import distill_all
from cegar.policy import make_policy
from cegar.sampling import sample_six_piece_states

EXPANSION_CAP = 3000
LOOKAHEAD_DEPTHS = (0, 2)
SELF_PLAY_EPISODES = 400

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = REPO_ROOT / "reports" / "cegar_6pc.json"


def _state_dict(s: BoardState) -> dict:
    d = asdict(s)
    d["turn"] = "black" if s.turn == Side.BLACK else "white"
    return d


def closure_search(fortress: BitboardExpr, policy, roots, cap: int = EXPANSION_CAP):
    """Returns `("rejected", witness_state, states_checked)`,
    `("closed", tablebase, states_checked)`, or
    `("capped", tablebase, states_checked)`. `tablebase` is the set of
    exit-boundary `BoardState`s absorbed into `T`."""
    visited = set()
    tablebase = set()
    queue = [s for s in roots if fortress.eval(s)]
    qi = 0
    while qi < len(queue):
        s = queue[qi]
        qi += 1
        if s in visited:
            continue
        visited.add(s)
        if not valid_state(s) or is_loss(s):
            return ("rejected", s, len(visited))
        if len(visited) > cap:
            return ("capped", tablebase, len(visited))
        if s.turn == Side.BLACK:
            m = policy(s)
            successors = [apply_move(s, m)] if m is not None else []
        else:
            successors = [apply_move(s, m) for m in legal_moves(s)]
        for s2 in successors:
            if fortress.eval(s2):
                if s2 not in visited:
                    queue.append(s2)
            else:
                # An exit-boundary state can only be absorbed into T when it
                # still satisfies Safety itself (I(s') = T(s') must still
                # imply ValidState and not isLoss) -- a fortress that steps
                # into an invalid or lost position is unsound regardless of
                # T, exactly like a Safety violation found on the frontier.
                if not valid_state(s2) or is_loss(s2):
                    return ("rejected", s2, len(visited))
                tablebase.add(s2)
    return ("closed", tablebase, len(visited))


def _dominates(a: dict, b: dict) -> bool:
    return (
        a["ast_size"] <= b["ast_size"]
        and a["tablebase_size"] <= b["tablebase_size"]
        and (a["ast_size"] < b["ast_size"] or a["tablebase_size"] < b["tablebase_size"])
    )


def pareto_frontier_of(points):
    """Non-dominated subset minimizing `(ast_size, tablebase_size)`."""
    return [p for p in points if not any(_dominates(q, p) for q in points if q is not p)]


def run_sweep(roots, candidates, cap: int = EXPANSION_CAP):
    """Run every candidate at every lookahead depth. Returns
    `(pareto_frontier_by_depth, unclosed_exits)`."""
    pareto_by_depth: dict[int, list] = {d: [] for d in LOOKAHEAD_DEPTHS}
    unclosed_exits = []
    for depth in LOOKAHEAD_DEPTHS:
        policy = make_policy(depth)
        closed_points = []
        for cand in candidates:
            status, payload, states_checked = closure_search(cand["expr"], policy, roots, cap=cap)
            ast_size = cand["expr"].size()
            if status == "closed":
                tablebase_size = len(payload)
                closed_points.append(
                    {
                        "family": cand["family"],
                        "params": cand["params"],
                        "ast_size": ast_size,
                        "tablebase_size": tablebase_size,
                        "proof_size": ast_size + tablebase_size,
                        "states_checked": states_checked,
                    }
                )
            elif status == "capped":
                unclosed_exits.append(
                    {
                        "depth": depth,
                        "family": cand["family"],
                        "params": cand["params"],
                        "reason": "expansion_cap_exceeded",
                        "ast_size": ast_size,
                        "states_checked": states_checked,
                        "tablebase_size_at_cap": len(payload),
                    }
                )
            else:  # rejected
                unclosed_exits.append(
                    {
                        "depth": depth,
                        "family": cand["family"],
                        "params": cand["params"],
                        "reason": "safety_violated",
                        "ast_size": ast_size,
                        "states_checked": states_checked,
                        "witness_state": _state_dict(payload),
                    }
                )
        pareto_by_depth[depth] = pareto_frontier_of(closed_points)
    return pareto_by_depth, unclosed_exits


def main(argv=None) -> int:
    t0 = time.time()
    roots = sample_six_piece_states(num_episodes=SELF_PLAY_EPISODES)
    candidates = distill_all()
    pareto_by_depth, unclosed_exits = run_sweep(roots, candidates)

    pareto_frontier = [{"lookahead_depth": d, **point} for d in LOOKAHEAD_DEPTHS for point in pareto_by_depth[d]]

    report = {
        "pareto_frontier": pareto_frontier,
        "lookahead_depths": list(LOOKAHEAD_DEPTHS),
        "unclosed_exits": unclosed_exits,
        "scope_note": (
            "CPU reference implementation over a real self-play sample "
            f"({len(roots)} distinct <=6-piece states from {SELF_PLAY_EPISODES} "
            "random-legal-move games against the real transition relation), "
            "not a GPU run on kelce/arcade/marks: no GPU is available in this "
            "worktree, and no upstream P07/P13/P14/P15a artifact (retrograde "
            "oracle, slice manifest, baselines, trained SAE checkpoint) has "
            "been produced by any pebble yet, so there is no SAE checkpoint to "
            "distill fortress candidates from. Candidates come from "
            "cegar/distill.py's template families instead. AST(pi) (the "
            "policy's own AST size) is not counted in proof_size: the policy "
            "is a depth-bounded minimax procedure, not reified as a literal "
            "PolicyExpr ite-tree."
        ),
        "expansion_cap": EXPANSION_CAP,
        "sample_size": len(roots),
        "self_play_episodes": SELF_PLAY_EPISODES,
        "candidates_evaluated": len(candidates),
        "elapsed_seconds": round(time.time() - t0, 3),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {REPORT_PATH} ({len(pareto_frontier)} frontier points, {len(unclosed_exits)} unclosed exits)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
