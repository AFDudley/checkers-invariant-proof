#!/usr/bin/env python3
"""P11: bidirectional hybrid CEGAR over the complete 4-piece slice
(`glossary.md`: `hybrid-proof`, `exit-boundary`, `alternating-closure`,
`retrograde-oracle`), classifying every exit counterexample it finds via the
EXACT retrograde oracle -- never a heuristic or a sampled approximation.

Pipeline:
  1. Recompile+rerun `cpp/retrograde/solve_tb.cu`'s real host-backend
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
  3. Evaluate `F` and `pi` over EVERY one of the 7,361,091 real boards via a
     vectorized interpreter (`eval_bexpr_vec`/`select_vec`) cross-checked
     against the canonical scalar `BitboardExpr.eval`/`PolicyExpr.select` on
     a real random sample every run (hard assertion, never a silently-
     trusted optimization).
  4. Hand every candidate's `F` membership and `pi` first-move choice, for
     EVERY board, to `cpp/cegar/cegar_close` (compiled from
     `cpp/cegar/cegar_close.cpp`): a single invocation that builds the
     origin-tagged full-turn move-generation CSR ONCE, over all 14,722,182
     states (`cpp/retrograde/board_rank.hpp`'s
     `generateFullTurnSuccessorsTagged` -- the compiled, Lean-generated
     kernel, zero Python move generation anywhere in this pipeline), then
     runs each candidate's bidirectional CEGAR fixpoint to exhaustive
     closure over its ENTIRE surviving board set (never a bounded sample):
       - TRUE LOSS (`F` claims a board safe but some real state on it is a
         forced loss for Black): strengthen `F` by excluding the board.
       - CHILD FALSE NEGATIVE (White's real move, or Black's `pi`-chosen
         real move, leaves the refined `F`): repair `pi` by finding a real
         alternative move that stays inside `F`; failing that, close the
         exit into `T` once the oracle confirms the landing state is
         actually safe; failing even that, weaken `F` (exclude the source
         board).
     The per-candidate pass bound is a proven sufficient bound (each
     changed pass excludes at least one previously-surviving board, and
     exclusions never un-happen), not a guessed cap -- exceeding it aborts
     loudly as a genuine defect.
  5. Each candidate converges to a closed `(F, pi, T)` triple with zero
     unresolved exits over its ENTIRE surviving board set (asserted, never
     silently reported). Report one Pareto point per candidate
     (`proof_size = |AST(F)| + |AST(pi)| + |excluded| + |T| + |repaired pi|`,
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

import ml.distill_ir as di  # noqa: E402  real P10 BitboardExpr/PolicyExpr IR

CLS_UNKNOWN, CLS_WIN, CLS_LOSS = 0, 1, 2

CROSS_CHECK_SAMPLE = 5_000      # per-candidate random boards cross-checking vectorized vs. scalar eval
CEGAR_CLOSE_SRC = ROOT / "cpp" / "cegar" / "cegar_close.cpp"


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


def compile_cegar_close(scratch: Path) -> Path:
    """Compiles `cpp/cegar/cegar_close.cpp` -- the one place in this
    pipeline that calls `cpp/retrograde/board_rank.hpp`'s
    `generateFullTurnSuccessorsTagged` -- into `scratch`."""
    binpath = scratch / "cegar_close"
    subprocess.run(
        ["g++", "-O2", "-std=c++17", "-x", "c++", "-o", str(binpath), str(CEGAR_CLOSE_SRC)],
        check=True, capture_output=True, text=True,
    )
    return binpath


# ---------------------------------------------------------------------------
# Stage 2: vectorized BitboardExpr/PolicyExpr interpreter, cross-checked
# against the canonical scalar `.eval`/`.select` every run.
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
    x = (x + (x >> np.uint32(4))) & np.uint32(0x0f0f0f0f)
    return ((x * np.uint32(0x01010101)) >> np.uint32(24)).astype(np.int64)


def eval_bexpr_vec(node: dict, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray) -> np.ndarray:
    t = node["node"]
    if t == "isEmpty":
        return eval_mask_vec(node["e"], bm, wm, kg) == 0
    if t == "isSubset":
        lv = eval_mask_vec(node["l"], bm, wm, kg)
        rv = eval_mask_vec(node["r"], bm, wm, kg)
        return (lv & (~rv & np.uint32(0xFFFFFFFF))) == 0
    if t == "popcountAtMost":
        ev = eval_mask_vec(node["e"], bm, wm, kg)
        return _popcount32(ev) <= node["bound"]
    if t == "andE":
        return eval_bexpr_vec(node["l"], bm, wm, kg) & eval_bexpr_vec(node["r"], bm, wm, kg)
    if t == "orE":
        return eval_bexpr_vec(node["l"], bm, wm, kg) | eval_bexpr_vec(node["r"], bm, wm, kg)
    if t == "notE":
        return ~eval_bexpr_vec(node["e"], bm, wm, kg)
    raise ValueError(f"unknown BitboardExpr node: {t!r}")


def select_vec(node: dict, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized `PolicyExpr.select`: for every board, the `(fromSq, dir,
    isJump)` of the atomic move the real policy IR picks -- same `Ite`/
    `Choose` semantics as `ml.distill_ir.PolicyExpr.select`, never a second
    policy representation."""
    t = node["node"]
    if t == "choose":
        n = bm.shape[0]
        return (np.full(n, node["fromSq"], dtype=np.uint8),
                np.full(n, node["dir"], dtype=np.uint8),
                np.full(n, 1 if node["isJump"] else 0, dtype=np.uint8))
    if t == "ite":
        cond = eval_bexpr_vec(node["cond"], bm, wm, kg)
        tf, td, tj = select_vec(node["then"], bm, wm, kg)
        ef, ed, ej = select_vec(node["else"], bm, wm, kg)
        return (np.where(cond, tf, ef).astype(np.uint8),
                np.where(cond, td, ed).astype(np.uint8),
                np.where(cond, tj, ej).astype(np.uint8))
    raise ValueError(f"unknown PolicyExpr node: {t!r}")


def ast_size(node: dict) -> int:
    if not isinstance(node, dict):
        return 0
    total = 1
    for v in node.values():
        if isinstance(v, dict):
            total += ast_size(v)
    return total


# ---------------------------------------------------------------------------
# Stage 3: per-candidate real-IR evaluation (the only Python-side work left
# -- every board's full-turn move generation lives in `cegar_close`).
# ---------------------------------------------------------------------------

def prepare_candidate(candidate: dict, seed: int, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray,
                       num_boards: int) -> dict:
    cid = candidate["id"]
    F_json = candidate["bitboard_expr"]["ast"]
    pi_json = candidate["policy_expr"]["ast"]
    F_obj = di.bexpr_from_json(F_json)
    pi_obj = di.policy_from_json(pi_json)

    F_board = eval_bexpr_vec(F_json, bm, wm, kg)
    chosen_from, chosen_dir, chosen_jump = select_vec(pi_json, bm, wm, kg)

    rng = np.random.default_rng(seed)
    sample = rng.integers(0, num_boards, size=CROSS_CHECK_SAMPLE)
    for i in sample.tolist():
        bmv, wmv, kgv = int(bm[i]), int(wm[i]), int(kg[i])
        scalar_f = F_obj.eval(bmv, wmv, kgv)
        if bool(F_board[i]) != scalar_f:
            raise RuntimeError(f"candidate {cid}: vectorized/scalar BitboardExpr.eval mismatch at board {i}")
        sf, sd, sj = pi_obj.select(bmv, wmv, kgv)
        vec_move = (int(chosen_from[i]), int(chosen_dir[i]), int(chosen_jump[i]))
        if (sf, sd, 1 if sj else 0) != vec_move:
            raise RuntimeError(f"candidate {cid}: vectorized/scalar PolicyExpr.select mismatch at board {i}")

    return {
        "candidate_id": cid,
        "bitboard_expr_ast_size": ast_size(F_json),
        "policy_expr_ast_size": ast_size(pi_json),
        "F_board": F_board.astype(np.uint8),
        "chosen_from": chosen_from,
        "chosen_dir": chosen_dir,
        "chosen_jump": chosen_jump,
    }


def write_candidates_file(path: Path, prepared: list[dict], num_boards: int) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<QQ", len(prepared), num_boards))
        for p in prepared:
            f.write(p["F_board"].tobytes())
            f.write(p["chosen_from"].tobytes())
            f.write(p["chosen_dir"].tobytes())
            f.write(p["chosen_jump"].tobytes())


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
        close_bin = compile_cegar_close(scratch)

        prepared = [
            prepare_candidate(c, seed=1000 + i, bm=bm, wm=wm, kg=kg, num_boards=num_boards)
            for i, c in enumerate(candidates)
        ]

        candidates_path = scratch / "candidates.bin"
        out_json_path = scratch / "cegar_close_out.json"
        write_candidates_file(candidates_path, prepared, num_boards)

        close_proc = subprocess.run(
            [str(close_bin), str(dump_path), str(candidates_path), str(out_json_path)],
            capture_output=True, text=True,
        )
        if close_proc.returncode != 0:
            raise RuntimeError(f"cegar_close failed: {close_proc.stdout}\n{close_proc.stderr}")
        close_results = json.loads(out_json_path.read_text(encoding="utf-8"))

    if len(close_results) != len(candidates):
        raise RuntimeError(
            f"cegar_close returned {len(close_results)} results for {len(candidates)} candidates"
        )

    points = []
    for p, c in zip(prepared, close_results):
        proof_size = (p["bitboard_expr_ast_size"] + p["policy_expr_ast_size"] + c["excluded_boards"]
                      + c["closing_T_size"] + c["repaired_boards_distinct"])
        points.append({
            "candidate_id": p["candidate_id"],
            "bitboard_expr_ast_size": p["bitboard_expr_ast_size"],
            "policy_expr_ast_size": p["policy_expr_ast_size"],
            "boards_in_F_initial": c["boards_in_F_initial"],
            "boards_in_F_final": c["boards_in_F_final"],
            "true_loss_direct": c["true_loss_direct"],
            "true_loss_white_forced": c["white_forced_true_loss"],
            "child_false_negative_repairs": c["child_false_negative_repairs"],
            "weakened_f_states": c["weakened_f_states"],
            "excluded_boards": c["excluded_boards"],
            "closing_T_size": c["closing_T_size"],
            "exit_boundary_states_examined": c["exit_boundary_states_examined"],
            "unresolved_exits": c["unresolved_exits"],
            "cegar_passes": c["cegar_passes"],
            "proof_size": proof_size,
            "fortress_coverage": float(c["boards_in_F_final"]) / num_boards,
        })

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
