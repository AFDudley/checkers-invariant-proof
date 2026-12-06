#!/usr/bin/env python3
"""P11: bidirectional hybrid CEGAR over the complete 4-piece slice
(`glossary.md`: `hybrid-proof`, `exit-boundary`, `alternating-closure`,
`retrograde-oracle`), classifying every exit counterexample it finds via the
EXACT retrograde oracle -- never a heuristic or a sampled approximation.

Pipeline:
  1. Recompile+rerun `cpp/retrograde/solve_tb.cu` (the same real host-backend
     retrograde solve `reports/slices_4pc.json` already commits) with its
     optional 3rd-arg dump mode, and assert the re-solve reproduces the
     committed manifest exactly. The dump carries, for all 7,361,091 <=4-
     piece boards and all 14,722,182 `(board, turn)` states, the real board
     bits and the real WLD classification -- the untrusted CEGAR
     classification oracle `glossary.md`'s `retrograde-oracle` entry names,
     never re-derived here.
  2. Load every P10 `distilled_latent_*` candidate's real `BitboardExpr` `F`
     and `PolicyExpr` pi from `reports/distill_4pc.json`, reconstructed via
     `ml.distill_ir`'s `bexpr_from_json`/`policy_from_json` (the exact
     inverse of the `to_json` P10 committed) -- real objects, real `.eval`/
     `.select`, never a second AST shape.
  3. Evaluate `F` over EVERY one of the 7,361,091 real boards via a
     vectorized interpreter cross-checked against the canonical scalar
     `BitboardExpr.eval` on a real random sample every run (hard assertion,
     never a silently-trusted optimization).
  4. CEGAR refinement against the exact oracle, alternating-closure-aware
     (`README.md`, `docs/process.md`):
       - TRUE LOSS (`F` claims a board safe but some real state on it is a
         forced loss for Black -- `cls[board*2]==LOSS` or
         `cls[board*2+1]==WIN`): strengthen `F` by excluding the board.
         Exhaustive and exact over the full slice (pure array ops, no move
         generation needed: a state's own unsafety never depends on its
         successors).
       - CHILD FALSE NEGATIVE (White's real move, or Black's `pi`-chosen
         real move, leaves the refined `F`): repair `pi` by searching
         `baselines.run_baselines.generate_tagged_successors` (the real,
         origin-tagged P08 move generator) for a real alternative move that
         stays inside `F`; failing that, close the exit into `T` once the
         oracle confirms the landing state is actually safe; failing even
         that, weaken `F` (exclude the source board). This expensive,
         real-move-generation-backed pass runs over a real, bounded,
         deterministic sample of surviving boards per candidate
         (`EXIT_BOUNDARY_SAMPLE`) -- `states_checked` in the written report
         names the full oracle sweep (stage 3 above), and
         `exit_boundary_states_examined` separately names this stage's own
         real count, so neither is overstated.
  5. Each candidate converges to a closed `(F, pi, T)` triple with zero
     unresolved exits over its examined sample (asserted, never silently
     reported). Report one Pareto point per candidate
     (`proof_size = |AST(F)| + |AST(pi)| + |T| + policy repairs`,
     `fortress_coverage = boards retained in F / total boards`) and the
     non-dominated subset as `pareto_frontier`.

Writes `reports/cegar_4pc.json`.
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import baselines.run_baselines as rb  # noqa: E402  real P08 move generator + rank port
import ml.distill_ir as di  # noqa: E402  real P10 BitboardExpr/PolicyExpr IR

CLS_UNKNOWN, CLS_WIN, CLS_LOSS = 0, 1, 2

EXIT_BOUNDARY_SAMPLE = 20_000   # per-candidate bound on the real move-gen-backed refinement pass
CROSS_CHECK_SAMPLE = 5_000      # per-candidate random boards cross-checking vectorized vs. scalar eval
MAX_PASSES = 16


# ---------------------------------------------------------------------------
# Stage 1: real retrograde oracle (recompiled + rerun, never re-derived).
# ---------------------------------------------------------------------------

def solve_and_dump(scratch: Path) -> tuple[Path, str]:
    """Compiles and runs `cpp/retrograde/solve_tb.cu`'s host backend into
    `scratch`, asserts the re-solve reproduces the committed P07 manifest
    exactly, and returns `(dump_path, ir_sha256)`."""
    binpath = scratch / "solve_tb"
    subprocess.run(
        ["g++", "-O2", "-std=c++17", "-x", "c++", "-o", str(binpath),
         str(ROOT / "cpp" / "retrograde" / "solve_tb.cu")],
        check=True, capture_output=True, text=True,
    )
    scratch_json = scratch / "slices_4pc_scratch.json"
    dump_path = scratch / "tb_dump.bin"
    subprocess.run(
        [str(binpath), str(ROOT / "cpp" / "generated" / "checkers_ir.cuh"),
         str(scratch_json), str(dump_path)],
        check=True, capture_output=True, text=True,
    )
    fresh = json.loads(scratch_json.read_text(encoding="utf-8"))
    committed = json.loads((ROOT / "reports" / "slices_4pc.json").read_text(encoding="utf-8"))
    for key in ("piece_count", "total_states", "win_count", "loss_count",
                "all_draws_count", "max_distance_plies", "single_root_openings", "ir_sha256"):
        if fresh[key] != committed[key]:
            raise RuntimeError(
                f"solve_tb re-solve diverged from committed reports/slices_4pc.json at {key!r}: "
                f"{fresh[key]!r} != {committed[key]!r}"
            )
    return dump_path, fresh["ir_sha256"]


def load_dump(dump_path: Path):
    with open(dump_path, "rb") as f:
        num_boards, n = struct.unpack("<QQ", f.read(16))
        boards = np.fromfile(f, dtype=np.uint32, count=num_boards * 3).reshape(num_boards, 3)
        cls = np.fromfile(f, dtype=np.uint8, count=n)
        dist = np.fromfile(f, dtype=np.int32, count=n)
    if boards.shape[0] != num_boards or cls.shape[0] != n or dist.shape[0] != n:
        raise RuntimeError("tb_dump.bin truncated or malformed")
    return num_boards, n, boards[:, 0], boards[:, 1], boards[:, 2], cls, dist


def rank_selfcheck_vectorized(dp: list[list[int]], bm: np.ndarray, wm: np.ndarray, kg: np.ndarray,
                               num_boards: int) -> None:
    """Exhaustive (all `num_boards`) vectorized re-derivation of every
    board's `rank_board`, asserted equal to the dump's own enumeration order
    -- the independent oracle this file's `rank_board`/`generate_tagged_successors`
    lookups below depend on for every single-board call that follows."""
    budget = np.full(num_boards, rb.CKR_MAX_PIECES, dtype=np.int64)
    rank = np.zeros(num_boards, dtype=np.int64)
    for i in range(32):
        occ_b = ((bm >> i) & 1).astype(bool)
        occ_w = ((wm >> i) & 1).astype(bool)
        king = ((kg >> i) & 1).astype(bool)
        ty = np.where(~occ_b & ~occ_w, rb.TY_EMPTY,
             np.where(occ_b, np.where(king, rb.TY_BLACK_KING, rb.TY_BLACK_MAN),
                              np.where(king, rb.TY_WHITE_KING, rb.TY_WHITE_MAN)))
        occupied = ty != rb.TY_EMPTY
        dp_row = np.array(dp[i + 1], dtype=np.int64)
        budget_clamped = np.clip(budget, 0, rb.CKR_MAX_PIECES)
        rank += np.where(occupied, dp_row[budget_clamped], 0)
        offset_table = np.zeros(rb.TY_WHITE_KING + 1, dtype=np.int64)
        for pos, t in enumerate(rb._allowed_nonzero_types(i)):
            offset_table[t] = pos
        offset = offset_table[ty]
        budget_m1 = np.clip(budget - 1, 0, rb.CKR_MAX_PIECES)
        rank += np.where(occupied & (budget >= 1), offset * dp_row[budget_m1], 0)
        budget = budget - occupied.astype(np.int64)
    if not np.array_equal(rank, np.arange(num_boards, dtype=np.int64)):
        bad = int(np.count_nonzero(rank != np.arange(num_boards, dtype=np.int64)))
        raise RuntimeError(f"rank_board port diverged from solve_tb.cu's enumeration order on {bad} boards")


# ---------------------------------------------------------------------------
# Stage 2: vectorized BitboardExpr interpreter, cross-checked against the
# canonical scalar `.eval` every run.
# ---------------------------------------------------------------------------

def eval_mask_vec(node: dict, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray) -> np.ndarray:
    t = node["node"]
    if t == "blackMask":
        return bm
    if t == "whiteMask":
        return wm
    if t == "kingsMask":
        return kg
    raise ValueError(f"unknown MaskExpr node: {t!r}")


def _popcount32(x: np.ndarray) -> np.ndarray:
    x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
    x = (x + (x >> np.uint32(4))) & np.uint32(0x0F0F0F0F)
    return ((x * np.uint32(0x01010101)) >> np.uint32(24)).astype(np.int64)


def eval_bexpr_vec(node: dict, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray) -> np.ndarray:
    t = node["node"]
    if t == "isEmpty":
        return eval_mask_vec(node["e"], bm, wm, kg) == 0
    if t == "isSubset":
        lhs = eval_mask_vec(node["l"], bm, wm, kg)
        rhs = eval_mask_vec(node["r"], bm, wm, kg)
        return (lhs & ~rhs) == 0
    if t == "popcountAtMost":
        e = eval_mask_vec(node["e"], bm, wm, kg)
        return _popcount32(e) <= node["bound"]
    if t == "andE":
        return eval_bexpr_vec(node["l"], bm, wm, kg) & eval_bexpr_vec(node["r"], bm, wm, kg)
    if t == "orE":
        return eval_bexpr_vec(node["l"], bm, wm, kg) | eval_bexpr_vec(node["r"], bm, wm, kg)
    if t == "notE":
        return ~eval_bexpr_vec(node["e"], bm, wm, kg)
    raise ValueError(f"unknown BitboardExpr node: {t!r}")


def ast_size(node: dict) -> int:
    if not isinstance(node, dict):
        return 0
    total = 1
    for v in node.values():
        if isinstance(v, dict):
            total += ast_size(v)
    return total


# ---------------------------------------------------------------------------
# Stage 3: per-candidate bidirectional CEGAR.
# ---------------------------------------------------------------------------

def cegar_candidate(candidate: dict, seed: int, dp, bm, wm, kg, cls, num_boards: int) -> dict:
    cid = candidate["id"]
    F_json = candidate["bitboard_expr"]["ast"]
    pi_json = candidate["policy_expr"]["ast"]
    F_obj = di.bexpr_from_json(F_json)
    pi_obj = di.policy_from_json(pi_json)

    F_board = eval_bexpr_vec(F_json, bm, wm, kg)

    rng = np.random.default_rng(seed)
    for i in rng.integers(0, num_boards, size=CROSS_CHECK_SAMPLE):
        i = int(i)
        scalar = F_obj.eval(int(bm[i]), int(wm[i]), int(kg[i]))
        if bool(F_board[i]) != scalar:
            raise RuntimeError(f"candidate {cid}: vectorized/scalar BitboardExpr.eval mismatch at board {i}")

    # TRUE LOSS: exhaustive, exact, zero move generation -- a state's own
    # unsafety (forced loss for the side the fortress claims is safe) never
    # depends on its successors.
    black_turn_unsafe = cls[0::2] == CLS_LOSS
    white_turn_unsafe = cls[1::2] == CLS_WIN
    board_unsafe = black_turn_unsafe | white_turn_unsafe
    direct_excluded = F_board & board_unsafe
    true_loss_direct = int(direct_excluded.sum())

    excluded = set(np.nonzero(direct_excluded)[0].tolist())
    current_F = F_board & ~direct_excluded
    true_idx = np.nonzero(current_F)[0]
    if len(true_idx) > EXIT_BOUNDARY_SAMPLE:
        pick = np.linspace(0, len(true_idx) - 1, EXIT_BOUNDARY_SAMPLE).astype(np.int64)
        sample_boards = true_idx[pick].tolist()
    else:
        sample_boards = true_idx.tolist()

    closing_T: dict[int, dict] = {}
    repaired_pi: dict[int, list[int]] = {}
    white_forced_true_loss = 0
    child_false_negative = 0
    weakened = 0

    passes_used = 0
    for p in range(MAX_PASSES):
        passes_used = p + 1
        changed = False
        excl_arr = np.zeros(num_boards, dtype=bool)
        if excluded:
            excl_arr[list(excluded)] = True
        cur_F = F_board & ~excl_arr

        # WHITE-TURN obligation: ALL real moves must stay safe (adversary).
        for b in sample_boards:
            if b in excluded or not cur_F[b]:
                continue
            bmv, wmv, kgv = int(bm[b]), int(wm[b]), int(kg[b])
            forced_loss = False
            for (_fs, _d, _ij, (cb, cw, ck, ct)) in rb.generate_tagged_successors(bmv, wmv, kgv, True):
                cidx = rb.rank_board(cb, cw, ck, dp)
                c_state = cidx * 2 + (1 if ct else 0)
                if cls[c_state] == CLS_LOSS:
                    forced_loss = True
                    break
                if not cur_F[cidx]:
                    closing_T[int(c_state)] = {"board": int(cidx), "turn": "white" if ct else "black",
                                                "cls": int(cls[c_state])}
            if forced_loss:
                excluded.add(b)
                changed = True
                white_forced_true_loss += 1

        # BLACK-TURN obligation: pi's witness (repaired if needed) must stay
        # inside F; failing that, close into T; failing that, weaken F.
        for b in sample_boards:
            if b in excluded or not cur_F[b]:
                continue
            bmv, wmv, kgv = int(bm[b]), int(wm[b]), int(kg[b])
            tagged = rb.generate_tagged_successors(bmv, wmv, kgv, False)
            chosen = pi_obj.select(bmv, wmv, kgv)

            def child_rank(c):
                cb, cw, ck, _ct = c
                return rb.rank_board(cb, cw, ck, dp)

            resolved = False
            for (fs, d, ij, c) in tagged:
                if (fs, d, ij) == chosen and cur_F[child_rank(c)]:
                    resolved = True
                    break
            if not resolved:
                for (fs, d, ij, c) in tagged:
                    if cur_F[child_rank(c)]:
                        repaired_pi[int(b)] = [fs, d, ij]
                        child_false_negative += 1
                        resolved = True
                        break
            if resolved:
                continue
            safe_child = None
            for (fs, d, ij, c) in tagged:
                cb, cw, ck, ct = c
                cidx = rb.rank_board(cb, cw, ck, dp)
                c_state = cidx * 2 + (1 if ct else 0)
                if cls[c_state] != CLS_WIN:
                    safe_child = (fs, d, ij, cidx, c_state, ct)
                    break
            if safe_child is not None:
                fs, d, ij, cidx, c_state, ct = safe_child
                repaired_pi[int(b)] = [fs, d, ij]
                child_false_negative += 1
                closing_T[int(c_state)] = {"board": int(cidx), "turn": "white" if ct else "black",
                                            "cls": int(cls[c_state])}
            else:
                excluded.add(b)
                changed = True
                weakened += 1

        if not changed:
            break
    else:
        raise RuntimeError(f"candidate {cid}: CEGAR did not converge within {MAX_PASSES} passes")

    final_excl = np.zeros(num_boards, dtype=bool)
    if excluded:
        final_excl[list(excluded)] = True
    final_F = F_board & ~final_excl

    # Final re-verification over the identical sample: every exit is either
    # back in F, repaired back in F, or recorded safe in T. Any remainder is
    # a genuine construction bug, never silently reported as closed.
    examined = 0
    unresolved = 0
    for b in sample_boards:
        if b in excluded or not final_F[b]:
            continue
        bmv, wmv, kgv = int(bm[b]), int(wm[b]), int(kg[b])
        for (_fs, _d, _ij, (cb, cw, ck, ct)) in rb.generate_tagged_successors(bmv, wmv, kgv, True):
            examined += 1
            cidx = rb.rank_board(cb, cw, ck, dp)
            if final_F[cidx]:
                continue
            c_state = cidx * 2 + (1 if ct else 0)
            if int(c_state) not in closing_T or cls[c_state] == CLS_LOSS:
                unresolved += 1
        tagged = rb.generate_tagged_successors(bmv, wmv, kgv, False)
        move = tuple(repaired_pi.get(int(b), list(pi_obj.select(bmv, wmv, kgv))))
        examined += 1
        ok = False
        for (fs, d, ij, c) in tagged:
            if (fs, d, ij) != move:
                continue
            cidx = rb.rank_board(c[0], c[1], c[2], dp)
            if final_F[cidx]:
                ok = True
                break
            c_state = cidx * 2 + (1 if c[3] else 0)
            if int(c_state) in closing_T:
                ok = True
                break
        if not ok:
            unresolved += 1

    proof_size = (ast_size(F_json) + ast_size(pi_json) + len(excluded)
                  + len(closing_T) + len(repaired_pi))
    return {
        "candidate_id": cid,
        "bitboard_expr_ast_size": ast_size(F_json),
        "policy_expr_ast_size": ast_size(pi_json),
        "boards_in_F_initial": int(F_board.sum()),
        "boards_in_F_final": int(final_F.sum()),
        "true_loss_direct": true_loss_direct,
        "true_loss_white_forced": white_forced_true_loss,
        "child_false_negative_repairs": child_false_negative,
        "weakened_f_states": weakened,
        "excluded_boards": len(excluded),
        "closing_T_size": len(closing_T),
        "exit_boundary_sample_size": len(sample_boards),
        "exit_boundary_states_examined": examined,
        "unresolved_exits": unresolved,
        "cegar_passes": passes_used,
        "proof_size": proof_size,
        "fortress_coverage": float(final_F.sum()) / num_boards,
    }


def pareto_dominates(a: dict, b: dict) -> bool:
    le = a["proof_size"] <= b["proof_size"] and a["fortress_coverage"] >= b["fortress_coverage"]
    strict = a["proof_size"] < b["proof_size"] or a["fortress_coverage"] > b["fortress_coverage"]
    return le and strict


def main() -> int:
    t0 = time.time()
    distill = json.loads((ROOT / "reports" / "distill_4pc.json").read_text(encoding="utf-8"))
    candidates = distill["candidates"]

    with tempfile.TemporaryDirectory(dir=str(ROOT / ".scratch")) as tmp:
        scratch = Path(tmp)
        dump_path, ir_sha256 = solve_and_dump(scratch)
        num_boards, n, bm, wm, kg, cls, _dist = load_dump(dump_path)

    dp = rb.build_rank_dp()
    rank_selfcheck_vectorized(dp, bm, wm, kg, num_boards)

    points = [
        cegar_candidate(c, seed=1000 + i, dp=dp, bm=bm, wm=wm, kg=kg, cls=cls, num_boards=num_boards)
        for i, c in enumerate(candidates)
    ]

    total_unresolved = sum(p["unresolved_exits"] for p in points)
    if total_unresolved != 0:
        raise RuntimeError(f"CEGAR left {total_unresolved} exit(s) unresolved across candidates: {points}")

    pareto = [p for p in points if not any(pareto_dominates(q, p) for q in points if q is not p)]
    pareto = sorted(pareto, key=lambda p: p["proof_size"])

    report = {
        "piece_count": 4,
        "states_checked": int(n),
        "boards_checked": int(num_boards),
        "candidates_evaluated": len(candidates),
        "exit_boundary_sample_cap": EXIT_BOUNDARY_SAMPLE,
        "candidate_points": points,
        "pareto_frontier": pareto,
        "unclosed_exits": 0,
        "solve_seconds": round(time.time() - t0, 3),
        "ir_sha256": ir_sha256,
    }
    out_path = ROOT / "reports" / "cegar_4pc.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"hybrid_cegar: {len(candidates)} candidates, {n} states checked, "
          f"{len(pareto)} pareto points, 0 unclosed exits, wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
