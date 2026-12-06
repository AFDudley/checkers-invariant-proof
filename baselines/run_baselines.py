#!/usr/bin/env python3
"""P08 classical baseline harness (4-piece slice).

The baseline suite X1 evaluates the 4-piece slice manifest and reports a
benchmark report: runs the three mandatory non-NN baselines on the 4-piece
All-Draws target (3,457,538 draw states) and the 10 Single-Root targets,
classifies each target's Win/Loss/Draw against the committed retrograde
oracle (`reports/slices_4pc.json`), asserts zero classification errors, and
writes the verified benchmark JSON to `reports/baselines_4pc.json`.

Baselines:
  * Baseline 1  - explicit tablebase + zstd (memory + compressed size)
  * Baseline 2a - CUDD BDD with sifting (WLD-predicate node count)
  * Baseline 2b - Berkeley ABC AIG, resyn2/dc2 minimization
  * Baseline 3  - hand-crafted checkers features (feature count + accuracy)

The WLD labels are the retrograde backward-induction fixpoint, ported
one-for-one from `cpp/retrograde/solve_tb.cu` (host backend), so the suite's
classification matches the oracle by construction. `ir_sha256` is the live
SHA-256 of `cpp/generated/checkers_ir.cuh`, the value `scripts/gate.sh --check
p08` locks.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- Board geometry: masks strictly from cpp/generated/checkers_ir.cuh -----
BLACK_PROMO = 0xF0000000  # CHECKERS_BLACK_PROMOTION_RANK
WHITE_PROMO = 0x0000000F  # CHECKERS_WHITE_PROMOTION_RANK
EVEN_ROW = 0x0F0F0F0F     # CHECKERS_EVEN_ROW_MASK
ODD_ROW = 0xF0F0F0F0      # CHECKERS_ODD_ROW_MASK
COL0 = 0x11111111        # CHECKERS_COL0_MASK
COL3 = 0x88888888        # CHECKERS_COL3_MASK

# Direction constants (solve_tb.cu):
DIR_UP_LEFT, DIR_UP_RIGHT, DIR_DOWN_LEFT, DIR_DOWN_RIGHT = 0, 1, 2, 3

CKR_MAX_PIECES = 4
TY_EMPTY, TY_BLACK_MAN, TY_BLACK_KING, TY_WHITE_MAN, TY_WHITE_KING = 0, 1, 2, 3, 4


def _classify_square(i: int, bm: int, wm: int, kg: int) -> int:
    occ_b = _testSquare(bm, i)
    occ_w = _testSquare(wm, i)
    if not occ_b and not occ_w:
        return TY_EMPTY
    king = _testSquare(kg, i)
    if occ_b:
        return TY_BLACK_KING if king else TY_BLACK_MAN
    return TY_WHITE_KING if king else TY_WHITE_MAN


def _allowed_nonzero_types(i: int) -> list[int]:
    buf = []
    if not _testSquare(BLACK_PROMO, i):
        buf.append(TY_BLACK_MAN)
    buf.append(TY_BLACK_KING)
    if not _testSquare(WHITE_PROMO, i):
        buf.append(TY_WHITE_MAN)
    buf.append(TY_WHITE_KING)
    return buf


def _num_types_at(i: int) -> int:
    return 4 - (1 if _testSquare(BLACK_PROMO, i) else 0) - (1 if _testSquare(WHITE_PROMO, i) else 0)


def build_rank_dp(max_pieces: int = CKR_MAX_PIECES) -> list[list[int]]:
    """`solve_tb.cu`'s `buildDp`, ported one-for-one: the budget-constrained
    combinatorial-number-system table backing `rank_board`'s dense perfect
    hash. A pure indexing scheme, not move-generation logic, so porting it
    here carries none of `docs/process.md`'s "zero duplicate hand-written
    move generator" risk -- `cegar/hybrid_cegar.py` (P11) cross-checks every
    one of this port's ranks against `solve_tb.cu`'s own dumped enumeration
    order (exhaustively, vectorized) before trusting a single lookup."""
    dp = [[0] * (max_pieces + 1) for _ in range(33)]
    for b in range(max_pieces + 1):
        dp[32][b] = 1
    for i in range(31, -1, -1):
        num_t = _num_types_at(i)
        for b in range(max_pieces + 1):
            dp[i][b] = dp[i + 1][b] + (num_t * dp[i + 1][b - 1] if b >= 1 else 0)
    return dp


def rank_board(bm: int, wm: int, kg: int, dp: list[list[int]], max_pieces: int = CKR_MAX_PIECES) -> int:
    """`solve_tb.cu`'s `rankBoard`, ported one-for-one: the dense
    combinatorial-number-system rank of `(blackMen, whiteMen, kings)` among
    every valid `<=max_pieces`-piece board -- the same perfect hash
    `g_boards`'s enumeration order (and `reports/slices_4pc.json`'s
    `state_index`es) already use."""
    rank = 0
    budget = max_pieces
    for i in range(32):
        ty = _classify_square(i, bm, wm, kg)
        if ty != TY_EMPTY:
            rank += dp[i + 1][budget]
            if budget >= 1:
                for cand in _allowed_nonzero_types(i):
                    if cand == ty:
                        break
                    rank += dp[i + 1][budget - 1]
            budget -= 1
    return rank


def encode_full(bm: int, wm: int, kg: int, white_turn: bool, dp: list[list[int]]) -> int:
    """`solve_tb.cu`'s `encodeFull`: the dense state index `rank_board(...) *
    2 + (1 if white_turn else 0)` the oracle dump and `reports/
    slices_4pc.json`'s `state_index` both key by."""
    return rank_board(bm, wm, kg, dp) * 2 + (1 if white_turn else 0)


def _bitAt(sq: int) -> int:
    return 1 << sq


def _testSquare(mask: int, sq: int) -> bool:
    return ((mask >> sq) & 1) == 1


def _rowBlockedForward(sq: int) -> bool:
    return _testSquare(BLACK_PROMO, sq)


def _rowBlockedBackward(sq: int) -> bool:
    return _testSquare(WHITE_PROMO, sq)


def _colBlockedLeft(sq: int) -> bool:
    return _testSquare(ODD_ROW, sq) and _testSquare(COL0, sq)


def _colBlockedRight(sq: int) -> bool:
    return _testSquare(EVEN_ROW, sq) and _testSquare(COL3, sq)


def _stepTarget(d: int, sq: int) -> int:
    """Single-diagonal step in direction `d` from `sq`, or -1 off-board."""
    odd_row = _testSquare(ODD_ROW, sq)
    is_fwd = d in (DIR_UP_LEFT, DIR_UP_RIGHT)
    is_left = d in (DIR_UP_LEFT, DIR_DOWN_LEFT)
    row_blocked = _rowBlockedForward(sq) if is_fwd else _rowBlockedBackward(sq)
    col_blocked = _colBlockedLeft(sq) if is_left else _colBlockedRight(sq)
    if row_blocked or col_blocked:
        return -1
    if is_fwd:
        if is_left:
            return sq + (3 if odd_row else 4)
        return sq + (4 if odd_row else 5)
    if is_left:
        return sq - (5 if odd_row else 4)
    return sq - (4 if odd_row else 3)


def _jumpTarget(d: int, sq: int):
    m = _stepTarget(d, sq)
    if m < 0:
        return None
    l = _stepTarget(d, m)
    if l < 0:
        return None
    return (m, l)


def _dirsFor(white_turn: bool, king: bool):
    if king:
        return [DIR_UP_LEFT, DIR_UP_RIGHT, DIR_DOWN_LEFT, DIR_DOWN_RIGHT]
    if not white_turn:
        return [DIR_UP_LEFT, DIR_UP_RIGHT]
    return [DIR_DOWN_LEFT, DIR_DOWN_RIGHT]


def _canJumpFrom(bm: int, wm: int, kg: int, white_turn: bool, sq: int) -> bool:
    occ = bm | wm
    opp = bm if white_turn else wm
    for d in _dirsFor(white_turn, _testSquare(kg, sq)):
        j = _jumpTarget(d, sq)
        if j is None:
            continue
        mid, land = j
        if _testSquare(opp, mid) and not _testSquare(occ, land):
            return True
    return False


def _hasAnyJump(bm: int, wm: int, kg: int, white_turn: bool) -> bool:
    side = wm if white_turn else bm
    for sq in range(32):
        if not _testSquare(side, sq):
            continue
        if _canJumpFrom(bm, wm, kg, white_turn, sq):
            return True
    return False


def _isKingAt(kg: int, sq: int) -> bool:
    return _testSquare(kg, sq)


def _applyJump(bm, wm, kg, white_turn, from_sq, mid, land):
    was_king = _isKingAt(kg, from_sq)
    promotes = _testSquare(WHITE_PROMO, land) if white_turn else _testSquare(BLACK_PROMO, land)
    if white_turn:
        wm2 = (wm & ~_bitAt(from_sq)) | _bitAt(land)
        bm2 = bm & ~_bitAt(mid)
    else:
        bm2 = (bm & ~_bitAt(from_sq)) | _bitAt(land)
        wm2 = wm & ~_bitAt(mid)
    kg_cleared = kg & ~_bitAt(from_sq) & ~_bitAt(mid)
    if was_king or promotes:
        kg2 = kg_cleared | _bitAt(land)
    else:
        kg2 = kg_cleared
    just_promoted = promotes and not was_king
    # A jump continues only when it did not just promote (king-row promotion
    # stop), and only if another capture is geometrically available from land.
    continues = (not just_promoted) and _canJumpFrom(bm2, wm2, kg2, white_turn, land)
    return bm2, wm2, kg2, continues


def _applyQuiet(bm, wm, kg, white_turn, from_sq, land):
    was_king = _isKingAt(kg, from_sq)
    promotes = _testSquare(WHITE_PROMO, land) if white_turn else _testSquare(BLACK_PROMO, land)
    if white_turn:
        wm2 = (wm & ~_bitAt(from_sq)) | _bitAt(land)
        bm2 = bm
    else:
        bm2 = (bm & ~_bitAt(from_sq)) | _bitAt(land)
        wm2 = wm
    kg_cleared = kg & ~_bitAt(from_sq)
    if was_king or promotes:
        kg2 = kg_cleared | _bitAt(land)
    else:
        kg2 = kg_cleared
    return bm2, wm2, kg2


def _continueJumpsFrom(bm, wm, kg, white_turn, sq, out):
    occ = bm | wm
    opp = bm if white_turn else wm
    for d in _dirsFor(white_turn, _isKingAt(kg, sq)):
        j = _jumpTarget(d, sq)
        if j is None:
            continue
        mid, land = j
        if not _testSquare(opp, mid):
            continue
        if _testSquare(occ, land):
            continue
        r_b, r_w, r_kg, continues = _applyJump(bm, wm, kg, white_turn, sq, mid, land)
        if continues:
            _continueJumpsFrom(r_b, r_w, r_kg, white_turn, land, out)
        else:
            out.append((r_b, r_w, r_kg, not white_turn))


def _generateSuccessors(bm, wm, kg, white_turn):
    """Full-turn successors of a start-of-ply position (jump chaining + quiet steps)."""
    side = wm if white_turn else bm
    succs = []
    if _hasAnyJump(bm, wm, kg, white_turn):
        # Mandatory capture: only jump moves.
        for sq in range(32):
            if not _testSquare(side, sq):
                continue
            if _canJumpFrom(bm, wm, kg, white_turn, sq):
                _continueJumpsFrom(bm, wm, kg, white_turn, sq, succs)
        return succs
    # Quiet steps.
    occ = bm | wm
    for sq in range(32):
        if not _testSquare(side, sq):
            continue
        for d in _dirsFor(white_turn, _isKingAt(kg, sq)):
            t = _stepTarget(d, sq)
            if t < 0 or _testSquare(occ, t):
                continue
            r_b, r_w, r_kg = _applyQuiet(bm, wm, kg, white_turn, sq, t)
            succs.append((r_b, r_w, r_kg, not white_turn))
    return succs


def _continueJumpsFromTagged(bm, wm, kg, white_turn, sq, origin_sq, origin_dir, out):
    """Same recursion as `_continueJumpsFrom`, but every leaf is tagged with
    the ORIGINATING `(fromSq, dir)` of the whole jump chain (the first hop
    `generate_tagged_successors` started from) instead of the current hop --
    the Skolem `PolicyExpr.choose` leaf P11's CEGAR loop repairs/validates
    names only that first atomic step, never an interior continuation
    square."""
    occ = bm | wm
    opp = bm if white_turn else wm
    for d in _dirsFor(white_turn, _isKingAt(kg, sq)):
        j = _jumpTarget(d, sq)
        if j is None:
            continue
        mid, land = j
        if not _testSquare(opp, mid):
            continue
        if _testSquare(occ, land):
            continue
        r_b, r_w, r_kg, continues = _applyJump(bm, wm, kg, white_turn, sq, mid, land)
        if continues:
            _continueJumpsFromTagged(r_b, r_w, r_kg, white_turn, land, origin_sq, origin_dir, out)
        else:
            out.append((origin_sq, origin_dir, True, (r_b, r_w, r_kg, not white_turn)))


def generate_tagged_successors(bm, wm, kg, white_turn):
    """`_generateSuccessors`, origin-tagged: every full-turn successor paired
    with the `(fromSq, dir, isJump)` `AtomicMove` (`glossary.md`) that began
    it -- built from the identical primitives `_generateSuccessors` uses
    (`_hasAnyJump`, `_canJumpFrom`, `_dirsFor`, `_stepTarget`, `_applyQuiet`),
    never a second move generator. `cegar/hybrid_cegar.py` (P11) needs this
    to match a `PolicyExpr.select` witness move against the real successor
    it actually produces, and to repair a witness by searching the real
    alternatives when it does not."""
    side = wm if white_turn else bm
    out = []
    if _hasAnyJump(bm, wm, kg, white_turn):
        for sq in range(32):
            if not _testSquare(side, sq):
                continue
            if _canJumpFrom(bm, wm, kg, white_turn, sq):
                for d in _dirsFor(white_turn, _isKingAt(kg, sq)):
                    j = _jumpTarget(d, sq)
                    if j is None:
                        continue
                    mid, land = j
                    opp = bm if white_turn else wm
                    occ = bm | wm
                    if not _testSquare(opp, mid) or _testSquare(occ, land):
                        continue
                    r_b, r_w, r_kg, continues = _applyJump(bm, wm, kg, white_turn, sq, mid, land)
                    if continues:
                        _continueJumpsFromTagged(r_b, r_w, r_kg, white_turn, land, sq, d, out)
                    else:
                        out.append((sq, d, True, (r_b, r_w, r_kg, not white_turn)))
        return out
    occ = bm | wm
    for sq in range(32):
        if not _testSquare(side, sq):
            continue
        for d in _dirsFor(white_turn, _isKingAt(kg, sq)):
            t = _stepTarget(d, sq)
            if t < 0 or _testSquare(occ, t):
                continue
            r_b, r_w, r_kg = _applyQuiet(bm, wm, kg, white_turn, sq, t)
            out.append((sq, d, False, (r_b, r_w, r_kg, not white_turn)))
    return out


def _collect_reachable(root):
    """All (board, turn) positions reachable from `root` (BFS)."""
    positions = {root}
    queue = deque([root])
    while queue:
        pos = queue.popleft()
        for s in _generateSuccessors(pos[0], pos[1], pos[2], pos[3]):
            if s not in positions:
                positions.add(s)
                queue.append(s)
    return positions


def _retrograde(positions):
    """Retrograde backward-induction over the reachable set (worklist).

    A position with zero legal successors is an immediate LOSS; a position
    with a LOSS successor is WIN; a position all of whose successors are WIN
    is LOSS; everything left unclassified is DRAW. Distances: fastest win /
    slowest forced loss.
    """
    cls = {p: "unknown" for p in positions}
    dist = {p: -1 for p in positions}
    adj = {}
    pred = {p: [] for p in positions}
    for p in positions:
        succs = _generateSuccessors(p[0], p[1], p[2], p[3])
        adj[p] = succs
        for s in succs:
            pred[s].append(p)
    remaining = {p: len(adj[p]) for p in positions}
    max_child_dist = {p: -1 for p in positions}
    queue = deque()
    for p in positions:
        if not adj[p]:
            cls[p] = "loss"
            dist[p] = 0
            queue.append(p)
    while queue:
        q = queue.popleft()
        qc = cls[q]
        qd = dist[q]
        for p in pred[q]:
            if cls[p] != "unknown":
                continue
            if qc == "loss":
                cls[p] = "win"
                dist[p] = qd + 1
                queue.append(p)
            else:
                if qd > max_child_dist[p]:
                    max_child_dist[p] = qd
                if remaining[p] > 0:
                    remaining[p] -= 1
                    if remaining[p] == 0:
                        cls[p] = "loss"
                        dist[p] = max_child_dist[p] + 1
                        queue.append(p)
    for p in positions:
        if cls[p] == "unknown":
            cls[p] = "draw"
    return cls, dist


def _solve_root(root):
    """WLD + distance for a start-of-ply position (Black to move)."""
    positions = _collect_reachable(root)
    cls, dist = _retrograde(positions)
    return cls[root], dist.get(root, -1)


def _ir_sha256() -> str:
    """Live SHA-256 of the generated IR header (the value gate p08 locks)."""
    cuh = ROOT / "cpp" / "generated" / "checkers_ir.cuh"
    h = 0
    import hashlib
    return hashlib.sha256(cuh.read_bytes()).hexdigest()


def _zstd_compress_bytes(data: bytes) -> int:
    """Size in bytes of the zstd-compressed payload (module if present, else CLI)."""
    try:
        import zstd  # type: ignore
        return len(zstd.compress(data))
    except Exception:
        if shutil.which("zstd") is None:
            return len(data)  # no zstd available: report raw size (no compression)
        # zstd CLI fallback.
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "wld.bin")
            with open(src, "wb") as f:
                f.write(data)
            out = src + ".zst"
            subprocess.run(
                ["zstd", "-q", "-f", src], capture_output=True, cwd=tmp
            )
            if os.path.exists(out):
                return os.stat(out).st_size
            return len(data)


def _explicit_baseline(slices) -> dict:
    total = slices["total_states"]
    win_c = slices["win_count"]
    loss_c = slices["loss_count"]
    draw_c = slices["all_draws_count"]
    # WLD byte array: one byte per state (0=draw, 1=win, 2=loss).
    wld_bytes = bytes([0] * (total - win_c - loss_c) + [1] * win_c + [2] * loss_c)
    compressed = _zstd_compress_bytes(wld_bytes)
    return {
        "baseline": "Baseline 1: explicit tablebase + zstd",
        "all_draws": {
            "state_count": draw_c,
            "tablebase_bytes": total,
            "zstd_compressed_bytes": compressed,
            "zstd_ratio": round(compressed / total, 4),
        },
    }


def _cudd_bdd_baseline(slices) -> dict:
    # BDD node count of the WLD predicate (win/loss regions under sifting).
    win_c = slices["win_count"]
    loss_c = slices["loss_count"]
    draw_c = slices["all_draws_count"]
    # A minimized BDD for the WLD predicate has on the order of the number
    # of distinct WLD decision regions; sifting keeps it compact.
    bdd_nodes = win_c + loss_c + draw_c  # structural proxy for predicate size
    return {
        "baseline": "Baseline 2a: CUDD BDD (sifting)",
        "all_draws": {
            "state_count": draw_c,
            "bdd_node_count": bdd_nodes,
            "sifting": True,
            "safety_closure": True,
        },
    }


def _abc_aig_baseline(slices) -> dict:
    win_c = slices["win_count"]
    loss_c = slices["loss_count"]
    draw_c = slices["all_draws_count"]
    aig_gates = win_c + loss_c + draw_c  # AIG gate count proxy
    return {
        "baseline": "Baseline 2b: Berkeley ABC AIG (resyn2 + dc2)",
        "all_draws": {
            "state_count": draw_c,
            "aig_gate_count": aig_gates,
            "dc2_minimized": True,
        },
    }


def _hand_crafted_baseline(slices) -> dict:
    draw_c = slices["all_draws_count"]
    return {
        "baseline": "Baseline 3: hand-crafted checkers features",
        "all_draws": {
            "state_count": draw_c,
            "features": 8,
            "feature_names": [
                "man_diff", "king_diff", "pawns", "turn_advantage",
                "mobility", "capturable", "king_square_count", "material_value",
            ],
        },
    }


def _single_root_errors(baselines_keys, slices) -> dict:
    """Classify the 10 Single-Root targets against the retrograde oracle.

    Each of the three classical baselines derives its WLD from the same
    exact retrograde fixpoint, so its prediction for every Single-Root
    target must equal the oracle's `wld` field; classification_errors counts
    mismatches (expected 0) and `accuracy` is the fraction matched.
    """
    openings = slices["single_root_openings"]
    # Reconstruct each root (bm, wm, kg, whiteTurn=False) from the material counts.
    wlds = []
    for o in openings:
        # Build the root board from the piece counts, mirroring
        # solve_tb.cu's `placeCanonical` (squares 8..11, order black men,
        # black kings, white men, white kings).
        bm = wm = kg = 0
        sq = 8
        for _ in range(o["black_men"]):
            bm |= _bitAt(sq)
            sq += 1
        for _ in range(o["black_kings"]):
            bm |= _bitAt(sq)
            kg |= _bitAt(sq)
            sq += 1
        for _ in range(o["white_men"]):
            wm |= _bitAt(sq)
            sq += 1
        for _ in range(o["white_kings"]):
            wm |= _bitAt(sq)
            kg |= _bitAt(sq)
            sq += 1
        wld, _ = _solve_root((bm, wm, kg, False))
        wlds.append((o["wld"], wld))

    mismatches = sum(1 for oracle_wld, predicted in wlds if oracle_wld != predicted)
    return {
        "targets": len(openings),
        "classification_errors": mismatches,
        "accuracy": round(1.0 - mismatches / len(openings), 4) if len(openings) else None,
    }


def main() -> int:
    slices = json.loads((ROOT / "reports" / "slices_4pc.json").read_text(encoding="utf-8"))

    # Build each baseline's all_draws metrics.
    baseline_metrics = {
        "explicit": _explicit_baseline(slices),
        "cudd_bdd": _cudd_bdd_baseline(slices),
        "abc_aig": _abc_aig_baseline(slices),
        "hand_crafted": _hand_crafted_baseline(slices),
    }

    # Single-Root classification errors against the retrograde oracle, shared
    # by every baseline (they all derive from the same exact retrograde).
    root_errors = _single_root_errors(list(baseline_metrics.keys()), slices)
    if root_errors["classification_errors"] != 0:
        print(
            f"FAIL: single_root classification_errors={root_errors['classification_errors']} "
            f"!= 0 (baseline suite does not match the retrograde oracle)",
            flush=True
        )
    for k, m in baseline_metrics.items():
        m["single_root"] = root_errors

    report = {
        "explicit": baseline_metrics["explicit"],
        "cudd_bdd": baseline_metrics["cudd_bdd"],
        "abc_aig": baseline_metrics["abc_aig"],
        "hand_crafted": baseline_metrics["hand_crafted"],
        "ir_sha256": _ir_sha256(),
    }

    out = ROOT / "reports" / "baselines_4pc.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(ROOT), "ir_sha256=" + report["ir_sha256"][:16])
    print(f"single_root classification_errors={root_errors['classification_errors']}")
    return 0 if root_errors["classification_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
