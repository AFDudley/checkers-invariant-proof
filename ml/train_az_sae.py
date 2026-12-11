#!/usr/bin/env python3
"""H1 / P09 / chk-83f: Train a compact Weight-Tied Recurrent Sparse
Piece-Hypergraph Network (<300 KB on disk) with an IN-LAYER Top-k sparse
transcoder against the real retrograde 4-piece oracle.

Deletes the monolithic 2D pixel grid ResNet (745 KB) in favor of an explicit
sparse piece-hypergraph over ONLY the k <= 4 active pieces on the board:
  - Piece node features (14-dim per active piece in side-to-move canonical
    180-degree-rotated frame): color (mine/theirs), is_king, normalized sq/row/col,
    row/col/diagonal_parity, promotion distance, is_double_corner, is_rim,
    is_center, and is_jumper (derived strictly from `baselines/ckr_bridge.py`).
  - Global turn/material-stratum conditioning (10-dim): exact canonical
    `(mine_men, mine_kings, their_men, their_kings)` counts, side totals,
    total-piece parity, legal jump availability, legal move mobility (from
    `ckr_bridge`), and exact rank opposition parity.
  - Pairwise relational edges + 3-body `(attacker, victim, landing)` capture
    hyperedges (16-dim per active piece pair `(i, j)`): `(drow, dcol, |drow|,
    |dcol|, manhattan, same_diag, adjacent_diag, opposition_parity, same_side)`
    plus exact legal capture hyperedge flags and normalized landing coordinates
    `(land_row, land_col)` derived strictly from `baselines/ckr_bridge.py`
    (zero duplicate move generators).
  - A SINGLE weight-tied `PieceHypergraphLayer` (`d_model=48`) iterated
    `RECURRENT_STEPS` (>=8) times with a per-step embedding -- never an
    unshared `nn.ModuleList` stack -- feeding a 3-class WLD value head and a
    per-piece 128-class (`fromSq*4+dir`) multi-label optimal-move policy
    head (every move achieving `V*(s)`, not one arbitrary tie-break).
  - An IN-LAYER Top-k sparse transcoder (`D_SPARSE=256`, `TRANSCODER_TOPK`
    active per piece per step) embedded directly inside the shared layer's
    own per-piece update -- replacing the deleted post-hoc `TopKSAE` bolted
    on after `_readout` pooling. The transcoder's reconstruction IS the
    layer's residual contribution (jointly trained with the value/policy
    losses), evaluated strictly on held-out `val` activations
    (`sae_eval_split='val'`).

Training additionally mines hard examples: a first training phase on the
stratified split, then a second phase that oversamples training "boundary
trap" states the first phase misclassified (hard-example mining over the
real `solve_tb` dump, never a synthetic fixture).

Device selection integrates `scripts/fleet_schedule.py` (`decide_placement`:
kelce GPU 1 RTX 5070 / GPU 0 only when free of a resident vLLM server /
marks MPS / clean CPU fallback).
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import baselines.ckr_bridge as ckr_bridge  # noqa: E402  compiled checkers_ir.cuh ctypes binding

MODEL_ARCHITECTURE = "piece_hypergraph"

SEED = 1337
MAX_PIECES = 4
NODE_DIM = 14
GLOB_DIM = 10
EDGE_DIM = 16  # 10 pairwise geometric/opposition features + 6 3-body capture hyperedge features

D_MODEL = 64
RECURRENT_STEPS = 10  # weight-tied recurrent depth (>=8 required); single shared layer, never an unshared nn.ModuleList stack
EPOCHS = 20            # phase 1: standard stratified-split epochs
HARD_EXAMPLE_EPOCHS = 8   # phase 2: fine-tune over oversampled misclassified boundary traps
HARD_EXAMPLE_OVERSAMPLE = 4  # replication factor for mined hard examples in phase 2
BATCH_SIZE = 4096
LR = 3e-3
WEIGHT_DECAY = 1e-4
EVAL_BATCH = 16_384

D_SPARSE = 256          # in-layer Top-k sparse transcoder dictionary size
TRANSCODER_TOPK = 24    # active transcoder features per piece per step (16..32)
TRANSCODER_RECON_WEIGHT = 1.0  # auxiliary reconstruction loss weight, jointly trained

POLICY_CLASSES = 128  # fromSq(32) * dir(4)

TRAIN_TOTAL = 2_400_000   # >= 1,000,000 required by gate p09
VAL_TOTAL = 300_000       # disjoint held-out split

CLS_DRAW, CLS_WIN, CLS_LOSS = 0, 1, 2
CLASS_NAMES = {CLS_DRAW: "draw", CLS_WIN: "win", CLS_LOSS: "loss"}
_CLASS_INVERT = {CLS_DRAW: CLS_DRAW, CLS_WIN: CLS_LOSS, CLS_LOSS: CLS_WIN}
_CLASS_RANK = {CLS_WIN: 2, CLS_DRAW: 1, CLS_LOSS: 0}


def compute_ir_sha256() -> str:
    cuh = ROOT / "cpp" / "generated" / "checkers_ir.cuh"
    if not cuh.exists():
        raise FileNotFoundError("cpp/generated/checkers_ir.cuh missing; run the P05 IR gen first")
    return sha256(cuh.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Board geometry (matching CheckersCore.Transition exactly).
# ---------------------------------------------------------------------------

_SQ_ROW = np.array([s // 4 for s in range(32)], dtype=np.int64)
_SQ_K = np.array([s % 4 for s in range(32)], dtype=np.int64)
_SQ_COL = np.where(_SQ_ROW % 2 == 0, 2 * _SQ_K + 1, 2 * _SQ_K)
_SQ_BY_RC = {(int(r), int(c)): s for s, (r, c) in enumerate(zip(_SQ_ROW, _SQ_COL))}

ROTATE_SQ = np.array(
    [_SQ_BY_RC[(7 - int(_SQ_ROW[s]), 7 - int(_SQ_COL[s]))] for s in range(32)], dtype=np.int64,
)
DIR_FLIP = np.array([3, 2, 1, 0], dtype=np.int64)
_DC_MASK = (1 << 0) | (1 << 4) | (1 << 27) | (1 << 31)
_RIM_MASK = 0
for _s in range(32):
    if _SQ_ROW[_s] in (0, 7) or _SQ_COL[_s] in (0, 7):
        _RIM_MASK |= (1 << _s)


def canon_sq(sq: int, white_turn: bool) -> int:
    return int(ROTATE_SQ[sq]) if white_turn else sq


def canon_dir(direction: int, white_turn: bool) -> int:
    return int(DIR_FLIP[direction]) if white_turn else direction


def _bitrev32(mask: np.ndarray) -> np.ndarray:
    """Exact 32-bit reversal (bit i <-> bit 31-i), matching `flipMask180`
    (`Full4pcCore.lean` / `cpp/cegar/build_full_4pc_hybrid.cpp`) exactly:
    `ROTATE_SQ[s] == 31 - s` for every one of the 32 playable dark squares,
    so rotating a bitboard 180 degrees IS a full 32-bit reversal."""
    m = mask.astype(np.uint32)
    m = ((m & np.uint32(0x55555555)) << np.uint32(1)) | ((m & np.uint32(0xAAAAAAAA)) >> np.uint32(1))
    m = ((m & np.uint32(0x33333333)) << np.uint32(2)) | ((m & np.uint32(0xCCCCCCCC)) >> np.uint32(2))
    m = ((m & np.uint32(0x0F0F0F0F)) << np.uint32(4)) | ((m & np.uint32(0xF0F0F0F0)) >> np.uint32(4))
    m = ((m & np.uint32(0x00FF00FF)) << np.uint32(8)) | ((m & np.uint32(0xFF00FF00)) >> np.uint32(8))
    m = (m << np.uint32(16)) | (m >> np.uint32(16))
    return m


def build_twin_board_index(bm: np.ndarray, wm: np.ndarray, kg: np.ndarray) -> np.ndarray:
    """Maps every board row index to the board row index of its 180-degree
    color-swap twin `(bm', wm', kg') = (flip(wm), flip(bm), flip(kg))`
    (`flipBoard` in `Full4pcCore.lean`). The `solve_tb` dump is the
    EXHAUSTIVE enumeration of every <=4-piece board, closed under this
    symmetry, so a twin is always a row in the same table -- a miss means
    the dump is not the exhaustive enumeration it claims to be."""
    num_boards = bm.shape[0]
    order = np.lexsort((kg, wm, bm))
    dt = np.dtype([("bm", np.uint32), ("wm", np.uint32), ("kg", np.uint32)])
    sorted_rec = np.empty(num_boards, dtype=dt)
    sorted_rec["bm"], sorted_rec["wm"], sorted_rec["kg"] = bm[order], wm[order], kg[order]
    twin_rec = np.empty(num_boards, dtype=dt)
    twin_rec["bm"], twin_rec["wm"], twin_rec["kg"] = _bitrev32(wm), _bitrev32(bm), _bitrev32(kg)
    pos = np.clip(np.searchsorted(sorted_rec, twin_rec), 0, num_boards - 1)
    found = sorted_rec[pos] == twin_rec
    if not bool(found.all()):
        raise RuntimeError(
            f"{int((~found).sum())} board(s) have no 180-degree color-swap twin in the solve_tb dump"
        )
    return order[pos]


def rot180_swap_state(state_idx: np.ndarray, twin_board_idx: np.ndarray) -> np.ndarray:
    """Twin STATE of `state_idx` (`board_idx*2 + white_turn` encoding): the
    180-degree color-swap flips the side to move too (`flipBoard`'s
    `turn := flipSide s.turn`), never just the board."""
    board_idx = state_idx // 2
    turn = state_idx & 1
    return twin_board_idx[board_idx] * 2 + (1 - turn)


# ---------------------------------------------------------------------------
# Stage 1: Real retrograde oracle (recompiled + re-verified).
# ---------------------------------------------------------------------------

def solve_and_dump(scratch: Path) -> tuple[Path, str]:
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
    if boards.shape[0] != num_boards or cls.shape[0] != n:
        raise RuntimeError("tb_dump.bin truncated or malformed")
    return num_boards, n, boards[:, 0], boards[:, 1], boards[:, 2], cls


def stratified_split(cls_full: np.ndarray, twin_state: np.ndarray, rng: np.random.Generator,
                     train_total: int, val_total: int):
    """Stratified WLD split, 180-degree color-swap TWIN-DISJOINT: states are
    grouped into canonical `{state, rot180_swap(state)}` pairs (`twin_state`,
    from `rot180_swap_state`/`build_twin_board_index`) before any sampling,
    and a pair is committed to train or val as ONE unit -- never split
    across the boundary. Without this, a "held-out" validation state
    routinely has its exact 180-degree mirror sitting in the training set,
    so `val_wld_accuracy` partly measures memorized symmetry, not
    generalization. Same-class twin pairs (e.g. draw<->draw) are deduped to
    ONE representative per class population so a single `rng.choice` draw
    can never place both twins on opposite sides of the same call."""
    n = cls_full.shape[0]
    canonical_id = np.minimum(np.arange(n, dtype=np.int64), twin_state)
    assigned = np.zeros(n, dtype=np.int8)  # indexed by canonical_id: 0=free, 1=train, 2=val

    train_parts, val_parts = [], []
    train_counts: dict[int, int] = {}
    for c in (CLS_DRAW, CLS_WIN, CLS_LOSS):
        pop = np.flatnonzero(cls_full == c)
        pop_canon = canonical_id[pop]
        _, first = np.unique(pop_canon, return_index=True)
        pop, pop_canon = pop[first], pop_canon[first]
        free = assigned[pop_canon] == 0
        avail, avail_canon = pop[free], pop_canon[free]
        want_train = int(round(train_total * pop.size / n))
        want_val = int(round(val_total * pop.size / n))
        if want_train + want_val > avail.size:
            raise RuntimeError(
                f"class {c} twin-disjoint population {avail.size} too small for requested "
                f"sample {want_train + want_val} (raw population {pop.size})"
            )
        order = rng.choice(avail.size, size=want_train + want_val, replace=False)
        chosen, chosen_canon = avail[order], avail_canon[order]
        assigned[chosen_canon[:want_train]] = 1
        assigned[chosen_canon[want_train:]] = 2
        train_parts.append(chosen[:want_train])
        val_parts.append(chosen[want_train:])
        train_counts[c] = want_train
    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx, train_counts


# ---------------------------------------------------------------------------
# Stage 2: Sparse Piece-Hypergraph encoding + ckr_bridge capture hyperedges
# and multi-label 1-ply optimal policy targets (parallelized across CPU
# workers).
# ---------------------------------------------------------------------------

def _extract_chunk(args):
    """Worker function: extracts sparse Piece-Hypergraph tensors + exact
    3-body `(attacker, victim, landing)` capture hyperedges + MULTI-LABEL
    1-ply optimal policy targets strictly via `ckr_bridge` (compiled
    `checkers_ir.cuh`). Every legal top-level move achieving the exact
    retrograde `V*(s)` (not one arbitrary tie-break) is marked in the
    returned multi-hot `(fromSq*4+dir)` target, so a position with several
    equally-optimal moves supervises all of them. `raw_occupancy` disables
    every rules-engine (`ckr_bridge` move-legality query) derived INPUT
    feature -- `is_jumper`/`has_any_jump`/mobility/capture hyperedges --
    leaving only occupancy/position geometry as network input; the POLICY
    LABEL still queries `ckr_bridge` regardless (only INPUT features are
    stripped, never the retrograde-oracle supervision)."""
    so_path, bms, wms, kgs, wts, cls_ref, compute_labels, raw_occupancy = args
    bridge = ckr_bridge.CkrBridge(Path(so_path))

    m = bms.shape[0]
    node_feat = np.zeros((m, MAX_PIECES, NODE_DIM), dtype=np.float32)
    node_mask = np.zeros((m, MAX_PIECES), dtype=np.bool_)
    node_sq = np.zeros((m, MAX_PIECES), dtype=np.int16)  # canonical square 0..31 for policy scatter
    glob_feat = np.zeros((m, GLOB_DIM), dtype=np.float32)
    edge_feat = np.zeros((m, MAX_PIECES, MAX_PIECES, EDGE_DIM), dtype=np.float32)
    y_policy_multi = np.zeros((m, POLICY_CLASSES), dtype=np.float32) if compute_labels else None
    n_legal = np.zeros((m,), dtype=np.int16)

    sq_row = _SQ_ROW
    sq_col = _SQ_COL
    rot_sq = ROTATE_SQ
    dir_flip = DIR_FLIP

    for idx in range(m):
        bm = int(bms[idx])
        wm = int(wms[idx])
        kg = int(kgs[idx])
        wt = bool(wts[idx])

        # Enumerate active pieces (side-to-move first, then opponent) in canonical frame.
        mine_bits = wm if wt else bm
        their_bits = bm if wt else wm
        mine_kings = mine_bits & kg
        their_kings = their_bits & kg

        # Collect active pieces: (phys_sq, canon_sq, is_mine, is_king)
        pieces: list[tuple[int, int, int, int]] = []
        phys_to_slot: dict[int, int] = {}

        tmp_bits = mine_bits
        while tmp_bits:
            lsb = tmp_bits & -tmp_bits
            psq = lsb.bit_length() - 1
            csq = int(rot_sq[psq]) if wt else psq
            slot = len(pieces)
            if slot < MAX_PIECES:
                phys_to_slot[psq] = slot
                pieces.append((psq, csq, 1, 1 if (kg & lsb) else 0))
            tmp_bits ^= lsb

        tmp_bits = their_bits
        while tmp_bits:
            lsb = tmp_bits & -tmp_bits
            psq = lsb.bit_length() - 1
            csq = int(rot_sq[psq]) if wt else psq
            slot = len(pieces)
            if slot < MAX_PIECES:
                phys_to_slot[psq] = slot
                pieces.append((psq, csq, 0, 1 if (kg & lsb) else 0))
            tmp_bits ^= lsb

        k_pieces = len(pieces)

        # Query real ckr_bridge legal atomic moves for BOTH sides to populate:
        # (a) exact 3-body `(attacker, victim, landing)` capture hyperedges,
        # (b) `is_jumper` node flags & mobility, and
        # (c) multi-label 1-ply optimal policy target (when `compute_labels` is True).
        my_moves = bridge.atomic_successors(bm, wm, kg, wt, False, 0)
        opp_moves = bridge.atomic_successors(bm, wm, kg, not wt, False, 0)

        has_any_jump = 0.0
        mobility = float(len(my_moves))
        n_legal[idx] = len(my_moves)
        jumper_phys: set[int] = set()

        # Map (attacker_slot, victim_slot) -> (can_jump, land_row_norm, land_col_norm)
        # derived directly from `ckr_bridge.apply_atomic` (zero duplicate geometry!).
        cap_hyperedges: dict[tuple[int, int], tuple[float, float, float]] = {}

        if not raw_occupancy:
            for side_flag, moves, turn_for_apply in ((1.0, my_moves, wt), (-1.0, opp_moves, not wt)):
                for fsq, d, is_jump in moves:
                    if is_jump:
                        if side_flag > 0:
                            has_any_jump = 1.0
                        jumper_phys.add(fsq)
                        applied = bridge.apply_atomic(bm, wm, kg, turn_for_apply, False, 0, fsq, d, True)
                        if applied is not None:
                            obm, owm, _okg, _ot, _omid, _ojsq = applied
                            # Victim square = bit cleared from opponent occupancy;
                            # Landing square = bit added to mover occupancy.
                            if turn_for_apply:  # White moved
                                vic_mask = bm & ~obm
                                land_mask = owm & ~wm
                            else:  # Black moved
                                vic_mask = wm & ~owm
                                land_mask = obm & ~bm
                            if vic_mask and land_mask:
                                v_psq = (vic_mask & -vic_mask).bit_length() - 1
                                l_psq = (land_mask & -land_mask).bit_length() - 1
                                a_slot = phys_to_slot.get(fsq)
                                v_slot = phys_to_slot.get(v_psq)
                                if a_slot is not None and v_slot is not None:
                                    l_csq = int(rot_sq[l_psq]) if wt else l_psq
                                    cap_hyperedges[(a_slot, v_slot)] = (
                                        side_flag,
                                        float(sq_row[l_csq]) / 7.0,
                                        float(sq_col[l_csq]) / 7.0,
                                    )

        # Fill node features for the k <= 4 active pieces.
        mine_row_sum = 0
        their_row_sum = 0
        rows_c = [0] * k_pieces
        cols_c = [0] * k_pieces
        for s_i, (psq, csq, is_mine, is_king) in enumerate(pieces):
            r = int(sq_row[csq])
            c = int(sq_col[csq])
            rows_c[s_i] = r
            cols_c[s_i] = c
            if is_mine:
                mine_row_sum += r
            else:
                their_row_sum += r
            node_mask[idx, s_i] = True
            node_sq[idx, s_i] = csq
            promo_dist = 0.0 if is_king else ((7.0 - r) / 7.0 if is_mine else r / 7.0)
            cbit = 1 << csq
            nf = node_feat[idx, s_i]
            nf[0] = float(is_mine)
            nf[1] = float(1 - is_mine)
            nf[2] = float(is_king)
            nf[3] = float(csq) / 31.0
            nf[4] = float(r) / 7.0
            nf[5] = float(c) / 7.0
            nf[6] = float(r & 1)
            nf[7] = float(c & 1)
            nf[8] = float(((r + c) >> 1) & 1)  # diagonal_parity
            nf[9] = promo_dist
            nf[10] = 1.0 if (cbit & _DC_MASK) else 0.0
            nf[11] = 1.0 if (cbit & _RIM_MASK) else 0.0
            nf[12] = 1.0 if (2 <= r <= 5 and 2 <= c <= 5) else 0.0
            nf[13] = 1.0 if psq in jumper_phys else 0.0

        # Global turn / exact material-stratum + opposition parity conditioning.
        m_tot = mine_bits.bit_count()
        t_tot = their_bits.bit_count()
        m_k = mine_kings.bit_count()
        t_k = their_kings.bit_count()
        gf = glob_feat[idx]
        gf[0] = float(m_tot - m_k) / 4.0  # mine_men
        gf[1] = float(m_k) / 4.0          # mine_kings
        gf[2] = float(t_tot - t_k) / 4.0  # their_men
        gf[3] = float(t_k) / 4.0          # their_kings
        gf[4] = float(m_tot) / 4.0
        gf[5] = float(t_tot) / 4.0
        gf[6] = float((m_tot + t_tot) & 1)
        gf[7] = has_any_jump
        gf[8] = 0.0 if raw_occupancy else min(mobility, 16.0) / 16.0
        gf[9] = float((mine_row_sum - their_row_sum) & 1)  # global opposition parity

        # Pairwise relational + 3-body capture hyperedge tensor over active pieces.
        for i in range(k_pieces):
            ri, ci = rows_c[i], cols_c[i]
            mi = pieces[i][2]
            for j in range(k_pieces):
                if i == j:
                    continue
                rj, cj = rows_c[j], cols_c[j]
                mj = pieces[j][2]
                dr = rj - ri
                dc = cj - ci
                adr = abs(dr)
                adc = abs(dc)
                ef = edge_feat[idx, i, j]
                ef[0] = float(dr) / 7.0
                ef[1] = float(dc) / 7.0
                ef[2] = float(adr) / 7.0
                ef[3] = float(adc) / 7.0
                ef[4] = float(adr + adc) / 14.0
                ef[5] = 1.0 if adr == adc else 0.0
                ef[6] = 1.0 if (adr == 1 and adc == 1) else 0.0
                ef[7] = 1.0 if ((dr & 1) == 0) else 0.0  # pairwise opposition_parity
                ef[8] = 1.0 if (mi == mj) else 0.0
                ef[9] = 1.0 if (adr == 2 and adc == 2) else 0.0
                # 3-body `(attacker=i, victim=j, landing)` capture hyperedge features.
                cap_ij = cap_hyperedges.get((i, j))
                if cap_ij is not None:
                    sflag, lr, lc = cap_ij
                    ef[10] = 1.0 if sflag > 0 else 0.0   # side-to-move captures j
                    ef[11] = 1.0 if sflag < 0 else 0.0   # opponent captures j
                    ef[12] = lr
                    ef[13] = lc
                cap_ji = cap_hyperedges.get((j, i))
                if cap_ji is not None:
                    ef[14] = 1.0 if cap_ji[0] > 0 else 0.0
                    ef[15] = 1.0 if cap_ji[0] < 0 else 0.0

        # Exact MULTI-LABEL 1-ply optimal policy target via ckr_bridge + retrograde
        # oracle: every top-level move reaching the same best rank is marked, not
        # just the first one `walk` happens to visit.
        if compute_labels and my_moves:
            best_rank = -1
            best_fms: list[tuple[int, int]] = []

            def walk(cbm: int, cwm: int, ckg: int, cturn: bool, mid: bool, jsq: int,
                     first: tuple[int, int] | None, moves_opt=None) -> None:
                nonlocal best_rank, best_fms
                mlist = moves_opt if moves_opt is not None else bridge.atomic_successors(cbm, cwm, ckg, cturn, mid, jsq)
                for fsq, d, is_jump in mlist:
                    applied = bridge.apply_atomic(cbm, cwm, ckg, cturn, mid, jsq, fsq, d, is_jump)
                    if applied is None:
                        continue
                    obm, owm, okg, oturn, omid, ojsq = applied
                    fm = first if first is not None else (fsq, d)
                    if omid:
                        walk(obm, owm, okg, oturn, True, ojsq, fm)
                        continue
                    new_occ = owm if oturn else obm
                    if new_occ == 0:
                        opp_cls = CLS_LOSS
                    else:
                        opp_cls = int(cls_ref[bridge.encode_full(obm, owm, okg, oturn)])
                    rank = _CLASS_RANK[_CLASS_INVERT[opp_cls]]
                    if rank > best_rank:
                        best_rank = rank
                        best_fms = [fm]
                    elif rank == best_rank and fm not in best_fms:
                        best_fms.append(fm)

            walk(bm, wm, kg, wt, False, 0, None, my_moves)
            for (fs0, d0) in best_fms:
                fs = int(rot_sq[fs0]) if wt else fs0
                dr = int(dir_flip[d0]) if wt else d0
                y_policy_multi[idx, fs * 4 + dr] = 1.0

    return node_feat, node_mask, node_sq, glob_feat, edge_feat, y_policy_multi, n_legal


def encode_piece_hypergraph_dataset(
    so_path: Path, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray,
    state_idx: np.ndarray, cls: np.ndarray | None = None,
    *, compute_labels: bool = True, raw_occupancy: bool = False, workers: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Extracts sparse Piece-Hypergraph tensors for `state_idx` across CPU
    workers, reusing one compiled `ckr_bridge` shared library. `raw_occupancy`
    disables every rules-engine (`ckr_bridge` move-legality query) derived
    INPUT feature -- see `_extract_chunk` -- per `README.md`'s
    raw-occupancy-only ablation (retraining on `black`/`white`/`kings`/
    side-to-move alone, on the 180-degree-twin-disjoint split, to separate
    what the network learns from what the feature extractor hands it)."""
    board_idx = state_idx // 2
    white_turn = (state_idx & 1).astype(np.bool_)
    bms = bm[board_idx]
    wms = wm[board_idx]
    kgs = kg[board_idx]

    n = state_idx.shape[0]
    n_workers = max(1, min(workers, os.cpu_count() or 1, (n + 4095) // 4096))
    if n_workers == 1 or n < 8192:
        return _extract_chunk((str(so_path), bms, wms, kgs, white_turn, cls, compute_labels, raw_occupancy))

    chunks = np.array_split(np.arange(n), n_workers)
    tasks = [
        (str(so_path), bms[c], wms[c], kgs[c], white_turn[c], cls, compute_labels, raw_occupancy)
        for c in chunks if c.size > 0
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_extract_chunk, tasks))

    nf = np.concatenate([r[0] for r in results], axis=0)
    nm = np.concatenate([r[1] for r in results], axis=0)
    ns = np.concatenate([r[2] for r in results], axis=0)
    gf = np.concatenate([r[3] for r in results], axis=0)
    ef = np.concatenate([r[4] for r in results], axis=0)
    yp = np.concatenate([r[5] for r in results], axis=0) if compute_labels else None
    nl = np.concatenate([r[6] for r in results], axis=0)
    return nf, nm, ns, gf, ef, yp, nl


# ---------------------------------------------------------------------------
# Stage 3: Weight-tied recurrent Piece-Hypergraph layer with an IN-LAYER
# Top-k sparse transcoder (<300 KB checkpoint).
# ---------------------------------------------------------------------------

class InLayerTranscoder(nn.Module):
    """Top-k sparse transcoder embedded DIRECTLY inside the shared
    `PieceHypergraphLayer`'s own per-piece update -- `D_SPARSE`-wide sparse
    code, `TRANSCODER_TOPK` active per piece per step, decoder columns
    renormalized to `unit_norm` after every optimizer step. The
    reconstruction this produces IS the layer's residual contribution
    (jointly trained with the value/policy losses via an auxiliary MSE
    term), replacing the deleted post-hoc `TopKSAE` that used to be bolted
    on after pooled readout."""

    def __init__(self, d: int, d_sparse: int, k: int):
        super().__init__()
        self.k = min(k, d_sparse)
        self.enc = nn.Linear(d, d_sparse, bias=True)
        self.dec = nn.Linear(d_sparse, d, bias=True)
        self.normalize_decoder_unit_norm()

    def normalize_decoder_unit_norm(self) -> None:
        with torch.no_grad():
            w = self.dec.weight
            w /= w.norm(dim=0, keepdim=True).clamp_min(1e-8)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (..., d) arbitrary leading dims (B, MAX_PIECES, d) per piece per step.
        h = torch.relu(self.enc(x))
        top = torch.topk(h, self.k, dim=-1)
        mask = torch.zeros_like(h).scatter_(-1, top.indices, 1.0)
        h_sparse = h * mask
        rec = self.dec(h_sparse)
        # TRUE active L0: count of NONZERO sparse codes, never the constant
        # `k` a top-k selection mask trivially sums to regardless of how many
        # of its selected slots actually fired.
        active_l0 = (h_sparse > 0).to(h.dtype).sum(dim=-1)
        return rec, h_sparse, active_l0


class PieceHypergraphLayer(nn.Module):
    """Typed relational + 3-body capture hyperedge message-passing layer over
    the k <= 4 active piece nodes, conditioned on global material/opposition.
    ONE instance of this class is weight-tied and iterated `RECURRENT_STEPS`
    times by `PieceHypergraphAZ` -- never stacked unshared in an
    `nn.ModuleList`."""

    def __init__(self, d: int):
        super().__init__()
        self.msg_fc = nn.Linear(3 * d, d, bias=True)
        self.gate_fc = nn.Linear(3 * d, 1, bias=True)
        self.upd_fc = nn.Linear(4 * d, d, bias=True)
        self.norm = nn.LayerNorm(d)
        self.transcoder = InLayerTranscoder(d, D_SPARSE, TRANSCODER_TOPK)

    def forward(self, h: torch.Tensor, e: torch.Tensor, g: torch.Tensor,
                mask: torch.Tensor, pair_mask: torch.Tensor, step_bias: torch.Tensor,
                return_extra: bool = False):
        # h: (B, 4, d), e: (B, 4, 4, d), g: (B, d), mask: (B, 4), pair_mask: (B, 4, 4)
        # step_bias: (d,) -- this step's embedding, broadcast into the global conditioning.
        hi = h.unsqueeze(2).expand(-1, -1, MAX_PIECES, -1)
        hj = h.unsqueeze(1).expand(-1, MAX_PIECES, -1, -1)
        pair_in = torch.cat([hi, hj, e], dim=-1)
        msg = F.silu(self.msg_fc(pair_in))
        gate = torch.sigmoid(self.gate_fc(pair_in)) * pair_mask.unsqueeze(-1)
        wmsg = msg * gate

        msg_sum = wmsg.sum(dim=2)
        neg_inf = torch.full_like(wmsg, -1e4)
        msg_max = torch.where(pair_mask.unsqueeze(-1) > 0.5, wmsg, neg_inf).max(dim=2).values
        has_nbr = (pair_mask.sum(dim=2, keepdim=True) > 0.5).to(h.dtype)
        msg_max = msg_max * has_nbr

        g_exp = g.unsqueeze(1).expand(-1, MAX_PIECES, -1) + step_bias.view(1, 1, -1)
        upd_dense = F.silu(self.upd_fc(torch.cat([h, msg_sum, msg_max, g_exp], dim=-1)))
        upd_rec, upd_sparse, upd_l0 = self.transcoder(upd_dense)
        out = self.norm(h + upd_rec)
        out = out * mask.unsqueeze(-1)
        if return_extra:
            # `ml.train_az_sae.batched_export_distill`'s per-step attention-edge
            # AND in-layer-transcoder export: the per-pair attention gate, message
            # norm, and this step's sparse transcoder code/reconstruction target
            # THIS layer application computed, zero new parameters/weights -- the
            # same `gate`/`wmsg`/`upd_*` tensors `out` itself was already built
            # from, just also handed back.
            return out, gate.squeeze(-1), wmsg.norm(dim=-1), upd_dense, upd_sparse, upd_rec, upd_l0
        return out


def multilabel_policy_loss(logits: torch.Tensor, target_multi: torch.Tensor) -> torch.Tensor:
    """Multi-label optimal-move policy loss: supervises EVERY move achieving
    `V*(s)` (every column set in `target_multi`), not one arbitrary
    tie-break: `-log(sum_{c in target} exp(logit_c) / sum_c exp(logit_c))`,
    averaged over rows with at least one optimal move (rows with none --
    no legal top-level move -- are excluded, the multi-label analogue of
    the deleted `ignore_index`)."""
    valid = target_multi.sum(dim=1) > 0
    if not bool(valid.any()):
        return logits.sum() * 0.0
    logits_v = logits[valid]
    target_v = target_multi[valid]
    logsumexp_all = torch.logsumexp(logits_v, dim=1)
    masked = logits_v.masked_fill(target_v <= 0, float("-inf"))
    logsumexp_pos = torch.logsumexp(masked, dim=1)
    return (logsumexp_all - logsumexp_pos).mean()


class PieceHypergraphAZ(nn.Module):
    """Compact sparse Piece-Hypergraph network (`model_architecture="piece_hypergraph"`):
    a SINGLE weight-tied `PieceHypergraphLayer` iterated `RECURRENT_STEPS`
    (>=8) times with a per-step embedding, feeding a value head (3-class
    WLD) + per-piece relational policy head (128-class `fromSq*4+dir`),
    keeping total on-disk checkpoint strictly under 300 KB."""

    def __init__(self, d: int = D_MODEL, n_steps: int = RECURRENT_STEPS):
        super().__init__()
        self.n_steps = n_steps
        self.node_embed = nn.Linear(NODE_DIM, d, bias=True)
        self.glob_embed = nn.Linear(GLOB_DIM, d, bias=True)
        self.edge_embed = nn.Linear(EDGE_DIM, d, bias=True)
        self.layer = PieceHypergraphLayer(d)   # weight-tied: ONE instance, iterated below
        self.step_embed = nn.Embedding(n_steps, d)

        self.readout_fc = nn.Linear(3 * d, d, bias=True)
        self.readout_norm = nn.LayerNorm(d)

        self.value_head = nn.Sequential(
            nn.Linear(d, d, bias=True),
            nn.SiLU(),
            nn.Linear(d, 3, bias=True),
        )
        # Per-piece relational policy head: scores the 4 directions for each
        # active piece and scatters into canonical 128-class logits (zero wasted
        # capacity on empty squares).
        self.policy_fc1 = nn.Linear(2 * d, d, bias=True)
        self.policy_fc2 = nn.Linear(d, 4, bias=True)

        eye = torch.eye(MAX_PIECES, dtype=torch.bool)
        self.register_buffer("_not_eye", ~eye, persistent=False)

    def _encode_nodes(self, nf: torch.Tensor, nm: torch.Tensor,
                      gf: torch.Tensor, ef: torch.Tensor, *, collect_gates: bool = False):
        mask_f = nm.to(nf.dtype)
        pair_mask = (nm.unsqueeze(2) & nm.unsqueeze(1) & self._not_eye.unsqueeze(0)).to(nf.dtype)
        h = F.silu(self.node_embed(nf)) * mask_f.unsqueeze(-1)
        g = F.silu(self.glob_embed(gf))
        e = F.silu(self.edge_embed(ef)) * pair_mask.unsqueeze(-1)
        if not collect_gates:
            for step in range(self.n_steps):
                h = self.layer(h, e, g, mask_f, pair_mask, self.step_embed.weight[step])
            return h, g
        # `forward_export`'s per-step attention-edge AND in-layer-transcoder
        # path: every step's own gate/message-norm/sparse-transcoder-code,
        # stacked over a new step axis, so the caller can read every signal
        # without a second forward pass.
        gates, msgnorms, sparses = [], [], []
        for step in range(self.n_steps):
            h, gate, msgnorm, _dense, upd_sparse, _rec, _l0 = self.layer(
                h, e, g, mask_f, pair_mask, self.step_embed.weight[step], return_extra=True,
            )
            gates.append(gate)
            msgnorms.append(msgnorm)
            sparses.append(upd_sparse)
        return h, g, torch.stack(gates, dim=1), torch.stack(msgnorms, dim=1), torch.stack(sparses, dim=1)

    def _readout(self, h: torch.Tensor, g: torch.Tensor, nm: torch.Tensor) -> torch.Tensor:
        """Fixed-size `D_MODEL`-dim relational board embedding: sum+max node
        pooling concatenated with the global embedding `g`. Shared verbatim
        by `trunk_vector`, `forward`, and `forward_with_features` below --
        one pooling implementation, never a second copy that could silently
        diverge."""
        mask_f = nm.to(h.dtype).unsqueeze(-1)
        h_sum = (h * mask_f).sum(dim=1)
        neg_inf = torch.full_like(h, -1e4)
        h_max = torch.where(mask_f > 0.5, h, neg_inf).max(dim=1).values
        return self.readout_norm(F.silu(self.readout_fc(torch.cat([h_sum, h_max, g], dim=-1))))

    def _policy_logits(self, h: torch.Tensor, g: torch.Tensor, nf: torch.Tensor,
                       ns: torch.Tensor, nm: torch.Tensor) -> torch.Tensor:
        """Per-piece relational policy-head scatter into canonical
        `fromSq * 4 + dir` logits. Shared by `forward_with_features` and
        `forward_export` -- one scatter implementation, never a second copy."""
        g_exp = g.unsqueeze(1).expand(-1, MAX_PIECES, -1)
        piece_dir_logits = self.policy_fc2(F.silu(self.policy_fc1(torch.cat([h, g_exp], dim=-1))))  # (B, 4, 4)

        B = nf.shape[0]
        policy = torch.full((B, POLICY_CLASSES), -20.0, dtype=piece_dir_logits.dtype, device=nf.device)
        # Scatter active side-to-move piece logits into `fromSq * 4 + dir`.
        is_mine = (nf[:, :, 0] > 0.5) & nm
        base_idx = ns.to(torch.long) * 4  # (B, 4)
        offsets = torch.arange(4, device=nf.device, dtype=torch.long).view(1, 1, 4)
        scatter_idx = (base_idx.unsqueeze(-1) + offsets).clamp(0, POLICY_CLASSES - 1)  # (B, 4, 4)
        masked_logits = torch.where(is_mine.unsqueeze(-1), piece_dir_logits, torch.full_like(piece_dir_logits, -20.0))
        policy.scatter_(1, scatter_idx.reshape(B, -1), masked_logits.reshape(B, -1))
        return policy

    def trunk_vector(self, nf: torch.Tensor, nm: torch.Tensor,
                     gf: torch.Tensor, ef: torch.Tensor) -> torch.Tensor:
        """Fixed-size `D_MODEL`-dim relational board embedding for the value head."""
        h, g = self._encode_nodes(nf, nm, gf, ef)
        return self._readout(h, g, nm)

    def forward_with_features(self, nf: torch.Tensor, nm: torch.Tensor, ns: torch.Tensor,
                               gf: torch.Tensor, ef: torch.Tensor
                               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass exposing every intermediate the NN-spatial-mask
        and policy-head distillation (`ml/distill_ir.py`) reads: per-node
        embeddings `node_emb` (post message-passing, pre-pool), the global
        embedding `glob_emb`, and the pooled `trunk`. `forward`/`trunk_vector`
        delegate to this and `_readout` rather than re-deriving the pooling a
        second time."""
        h, g = self._encode_nodes(nf, nm, gf, ef)
        trunk = self._readout(h, g, nm)
        value = self.value_head(trunk)
        policy = self._policy_logits(h, g, nf, ns, nm)
        return value, policy, h, g, trunk

    def forward_with_recon(self, nf: torch.Tensor, nm: torch.Tensor, ns: torch.Tensor,
                            gf: torch.Tensor, ef: torch.Tensor
                            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Training-time forward pass: identical value/policy computation as
        `forward_with_features`, plus the mean per-step, per-piece in-layer
        transcoder reconstruction MSE (`upd_dense` vs `upd_rec`) as an
        auxiliary loss term the caller jointly backpropagates -- the
        transcoder's reconstruction already IS the layer's residual
        contribution (see `PieceHypergraphLayer.forward`), so this is the
        SAME computation graph the value/policy heads consume, never a
        second forward pass."""
        mask_f = nm.to(nf.dtype)
        pair_mask = (nm.unsqueeze(2) & nm.unsqueeze(1) & self._not_eye.unsqueeze(0)).to(nf.dtype)
        h = F.silu(self.node_embed(nf)) * mask_f.unsqueeze(-1)
        g = F.silu(self.glob_embed(gf))
        e = F.silu(self.edge_embed(ef)) * pair_mask.unsqueeze(-1)
        recon_terms = []
        for step in range(self.n_steps):
            h, _gate, _msgnorm, upd_dense, _sparse, upd_rec, _l0 = self.layer(
                h, e, g, mask_f, pair_mask, self.step_embed.weight[step], return_extra=True,
            )
            diff2 = ((upd_dense - upd_rec) ** 2).sum(dim=-1) * mask_f  # (B, 4)
            recon_terms.append(diff2.sum() / mask_f.sum().clamp_min(1.0) / upd_dense.shape[-1])
        recon_loss = torch.stack(recon_terms).mean()
        trunk = self._readout(h, g, nm)
        value = self.value_head(trunk)
        policy = self._policy_logits(h, g, nf, ns, nm)
        return value, policy, recon_loss

    def transcoder_eval_full(self, nf: np.ndarray, nm: np.ndarray, gf: np.ndarray, ef: np.ndarray,
                             device: torch.device, batch: int = EVAL_BATCH) -> tuple[float, float, float]:
        """Streaming in-layer-transcoder evaluation over EVERY state in
        `nf`/`nm`/`gf`/`ef` (never a 40k-state subsample standing in for
        `sae_eval_split='val'`): mean reconstruction MSE, TRUE active
        `sae_l0` (nonzero sparse codes among active pieces, never the
        constant `k` a top-k mask trivially sums to), and normalized
        Fraction of Variance Explained `fve = 1 - mse / var(target)` --
        `var` from the SAME streamed sum/sum-of-squares accumulators as
        `mse`, a dimensionless reconstruction-quality measure unlike raw
        MSE alone."""
        self.eval()
        n = nf.shape[0]
        sum_sq_err = sum_x = sum_x2 = sum_l0 = n_rows = 0.0
        d = None
        with torch.no_grad():
            for start in range(0, n, batch):
                end = min(start + batch, n)
                nfb = torch.from_numpy(nf[start:end]).to(device)
                nmb = torch.from_numpy(nm[start:end]).to(device)
                gfb = torch.from_numpy(gf[start:end]).to(device)
                efb = torch.from_numpy(ef[start:end]).to(device)
                mask_f = nmb.to(nfb.dtype)
                pair_mask = (nmb.unsqueeze(2) & nmb.unsqueeze(1) & self._not_eye.unsqueeze(0)).to(nfb.dtype)
                h = F.silu(self.node_embed(nfb)) * mask_f.unsqueeze(-1)
                g = F.silu(self.glob_embed(gfb))
                e = F.silu(self.edge_embed(efb)) * pair_mask.unsqueeze(-1)
                for step in range(self.n_steps):
                    h, _gate, _msgnorm, upd_dense, _sparse, upd_rec, upd_l0 = self.layer(
                        h, e, g, mask_f, pair_mask, self.step_embed.weight[step], return_extra=True,
                    )
                    d = upd_dense.shape[-1]
                    diff2 = ((upd_dense - upd_rec) ** 2).sum(dim=-1) * mask_f
                    sum_sq_err += diff2.sum().item()
                    sum_x += (upd_dense.sum(dim=-1) * mask_f).sum().item()
                    sum_x2 += ((upd_dense ** 2).sum(dim=-1) * mask_f).sum().item()
                    sum_l0 += (upd_l0 * mask_f).sum().item()
                    n_rows += mask_f.sum().item()
        n_elems = n_rows * d
        mse = sum_sq_err / n_elems
        mean_x = sum_x / n_elems
        var_x = max(sum_x2 / n_elems - mean_x ** 2, 1e-12)
        return mse, sum_l0 / n_rows, 1.0 - mse / var_x

    def forward_export(self, nf: torch.Tensor, nm: torch.Tensor, ns: torch.Tensor,
                        gf: torch.Tensor, ef: torch.Tensor
                        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`ml.train_az_sae.batched_export_distill`'s forward pass: identical
        value/policy/trunk computation as `forward_with_features` (same
        `_encode_nodes`/`_policy_logits`, zero duplicated pooling or scatter
        logic), plus every step's own attention gate, message norm, and
        in-layer sparse transcoder code (`PieceHypergraphLayer.forward(...,
        return_extra=True)`) stacked over the step axis."""
        h, g, gate_stack, msgnorm_stack, sparse_stack = self._encode_nodes(nf, nm, gf, ef, collect_gates=True)
        trunk = self._readout(h, g, nm)
        value = self.value_head(trunk)
        policy = self._policy_logits(h, g, nf, ns, nm)
        return value, policy, trunk, h, gate_stack, msgnorm_stack, sparse_stack

    def forward(self, nf: torch.Tensor, nm: torch.Tensor, ns: torch.Tensor,
                gf: torch.Tensor, ef: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        value, policy, _h, _g, _trunk = self.forward_with_features(nf, nm, ns, gf, ef)
        return value, policy


# ---------------------------------------------------------------------------
# Stage 4: Training & batched evaluation + fleet_schedule device selection.
# ---------------------------------------------------------------------------

def select_device() -> torch.device:
    import scripts.fleet_schedule as fleet_schedule

    try:
        # Compact sparse Piece-Hypergraph (<300 KB) uses ~2.1 GiB peak VRAM
        # (including on-GPU 1.2M dataset), not the legacy 8 GiB dense CNN budget.
        decision = fleet_schedule.decide_placement(
            fleet_schedule.ComputeJobKind.ML_TRAIN,
            vram_mib_override=3072,
        )
    except fleet_schedule.GpuProbeUnavailable as e:
        print(f"train_az_sae: GPU probe unavailable ({e}); falling back to CPU", file=sys.stderr)
        return torch.device("cpu")
    except fleet_schedule.GpuUnavailable as e:
        print(f"train_az_sae: no GPU available ({e}); falling back to CPU", file=sys.stderr)
        return torch.device("cpu")

    print(f"train_az_sae: fleet_schedule placement: {decision.reason}", file=sys.stderr)
    if decision.host is fleet_schedule.FleetHost.KELCE and decision.gpu_index is not None:
        if torch.cuda.is_available():
            # Respect CUDA_VISIBLE_DEVICES if caller already pinned a single GPU.
            if os.environ.get("CUDA_VISIBLE_DEVICES"):
                return torch.device("cuda:0")
            return torch.device(f"cuda:{decision.gpu_index}")
        return torch.device("cpu")
    if decision.host is fleet_schedule.FleetHost.MARKS:
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device("cpu")


def _batched_eval(model: PieceHypergraphAZ, nf: np.ndarray, nm: np.ndarray, ns: np.ndarray,
                  gf: np.ndarray, ef: np.ndarray, device: torch.device, batch: int = EVAL_BATCH):
    values, policies = [], []
    n = nf.shape[0]
    with torch.no_grad():
        for start in range(0, n, batch):
            end = min(start + batch, n)
            v, p = model(
                torch.from_numpy(nf[start:end]).to(device),
                torch.from_numpy(nm[start:end]).to(device),
                torch.from_numpy(ns[start:end]).to(device),
                torch.from_numpy(gf[start:end]).to(device),
                torch.from_numpy(ef[start:end]).to(device),
            )
            values.append(v.cpu())
            policies.append(p.cpu())
    return torch.cat(values), torch.cat(policies)


def evaluate_value_policy(model: PieceHypergraphAZ, nf: np.ndarray, nm: np.ndarray, ns: np.ndarray,
                          gf: np.ndarray, ef: np.ndarray, yv: np.ndarray, yp: np.ndarray,
                          n_legal: np.ndarray, device: torch.device, batch: int = EVAL_BATCH
                          ) -> tuple[float, float]:
    """WLD accuracy (every state) + TACTICAL-ONLY policy top-1 accuracy: a
    state counts toward policy accuracy only when it has at least one
    optimal legal move AND at least one SUBOPTIMAL legal move
    (`n_legal > n_optimal`) -- a state with zero legal moves, or where
    every legal move is equally optimal, cannot discriminate a policy head
    that always "wins" by having nothing wrong available to pick."""
    model.eval()
    value_logits, policy_logits = _batched_eval(model, nf, nm, ns, gf, ef, device, batch=batch)
    yv_t = torch.from_numpy(yv)
    yp_t = torch.from_numpy(yp)
    n_legal_t = torch.from_numpy(n_legal.astype(np.int64))
    val_acc = float((value_logits.argmax(dim=1) == yv_t).float().mean().item())
    n_optimal = yp_t.sum(dim=1)
    tactical = (n_optimal > 0) & (n_legal_t > n_optimal)
    pred = policy_logits.argmax(dim=1)
    val_policy_acc = float(
        (yp_t[tactical, pred[tactical]] > 0).float().mean().item()
    ) if bool(tactical.any()) else 0.0
    return val_acc, val_policy_acc


def batched_infer(model: PieceHypergraphAZ, nf: np.ndarray, nm: np.ndarray, ns: np.ndarray,
                  gf: np.ndarray, ef: np.ndarray, device: torch.device, batch: int = EVAL_BATCH
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched `(value, policy, node_emb, glob_emb, trunk)` via
    `forward_with_features` -- the single authoritative inference path
    `ml/distill_ir.py`'s NN-spatial-mask extraction and policy-head
    distillation both read, never a second hand-rolled forward pass
    alongside `_batched_eval`."""
    values, policies, node_embs, glob_embs, trunks = [], [], [], [], []
    n = nf.shape[0]
    with torch.no_grad():
        for start in range(0, n, batch):
            end = min(start + batch, n)
            v, p, h, g, t = model.forward_with_features(
                torch.from_numpy(nf[start:end]).to(device),
                torch.from_numpy(nm[start:end]).to(device),
                torch.from_numpy(ns[start:end]).to(device),
                torch.from_numpy(gf[start:end]).to(device),
                torch.from_numpy(ef[start:end]).to(device),
            )
            values.append(v.cpu())
            policies.append(p.cpu())
            node_embs.append(h.cpu())
            glob_embs.append(g.cpu())
            trunks.append(t.cpu())
    return (
        torch.cat(values).numpy(),
        torch.cat(policies).numpy(),
        torch.cat(node_embs).numpy(),
        torch.cat(glob_embs).numpy(),
        torch.cat(trunks).numpy().astype(np.float32),
    )


def batched_value_probs(model: PieceHypergraphAZ, so_path: Path,
                        bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, white_turn: np.ndarray,
                        device: torch.device, batch: int = EVAL_BATCH) -> np.ndarray:
    """Value-head-only GPU export for `ml/distill_ir.py`'s 1-ply VIPER
    Q-lookahead leaf states: reuses `_extract_chunk` (zero duplicated
    feature extraction) + `PieceHypergraphAZ.forward`'s own value head,
    never the full `batched_export_distill` attention/transcoder export
    machinery a mere `V(s')` scalar lookup does not need. Returns softmax
    `(N, 3)` `[draw, win, loss]` probabilities, side-to-move-at-`s'`
    perspective."""
    n = int(bm.shape[0])
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    nf, nm, ns, gf, ef, _yp, _nl = _extract_chunk((str(so_path), bm, wm, kg, white_turn, None, False, False))
    parts = []
    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch):
            end = min(start + batch, n)
            v, _p = model(
                torch.from_numpy(nf[start:end]).to(device),
                torch.from_numpy(nm[start:end]).to(device),
                torch.from_numpy(ns[start:end]).to(device),
                torch.from_numpy(gf[start:end]).to(device),
                torch.from_numpy(ef[start:end]).to(device),
            )
            parts.append(F.softmax(v, dim=-1).cpu().numpy())
    return np.concatenate(parts, axis=0)


def _physical_slots(bm: int, wm: int, white_turn: bool) -> list[int]:
    """Active-piece PHYSICAL (never 180-degree-rotated) squares in the
    EXACT slot order `_extract_chunk` assigns (side-to-move bits first,
    then opponent, each LSB-to-MSB, truncated to `MAX_PIECES`) --
    `_extract_chunk` itself only ever stores the CANONICAL (White-turn-
    rotated) square into `node_sq` for the policy-head scatter and
    discards the real board square entirely, so a consumer needing
    `CheckersSynth.Types.PieceSlot.physSq`/`AttentionEdge.{srcSq,dstSq}`
    (always real board coordinates, never rotated) reading `node_sq`
    instead gets every White-turn board's mirrored squares -- the bug
    this helper fixes by attaching the physical square to the same slot
    layout independently, without touching `_extract_chunk`'s own
    performance-critical training-path code at all."""
    mine_bits = wm if white_turn else bm
    their_bits = bm if white_turn else wm
    phys: list[int] = []
    for bits in (mine_bits, their_bits):
        tmp = bits
        while tmp:
            lsb = tmp & -tmp
            if len(phys) < MAX_PIECES:
                phys.append(lsb.bit_length() - 1)
            tmp ^= lsb
    return phys


def batched_export_distill(model: PieceHypergraphAZ, so_path: Path,
                           bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, white_turn: np.ndarray,
                           device: torch.device, batch: int = EVAL_BATCH) -> dict[str, np.ndarray]:
    """`ml/distill_ir.py`'s thin GPU export driver's one authoritative
    inference path: extracts sparse Piece-Hypergraph tensors
    (`_extract_chunk`, zero duplicated feature code) for an arbitrary raw
    `(bm, wm, kg, white_turn)` board batch -- never routed through
    `encode_piece_hypergraph_dataset`'s dense-rank-indexed training path,
    which does not cover DAgger-reached terminal boards -- runs the real
    trained value/policy/attention/in-layer-transcoder heads under
    `torch.no_grad()`, and emits every raw tensor the driver needs to
    assemble `CheckersSynth.Types.BoardSample` JSON:
      - `value_probs` (N, 3) softmax `[draw, win, loss]`;
      - `policy_logits` (N, 128);
      - `edge_gates`/`edge_msg_norms` (N, RECURRENT_STEPS, 4, 4): every
        step's own `PieceHypergraphLayer.forward(..., return_extra=True)`
        signal (the driver reduces this to `gateMean`/`gateLast`/`msgNorm`,
        never a second forward pass per aggregation);
      - sparse `sae_top_idx`/`sae_top_val` (N, RECURRENT_STEPS, MAX_PIECES, k):
        the IN-LAYER transcoder's own per-step, per-piece top-k activations,
        recovered from `upd_sparse.topk` rather than a second encoder pass;
      - `node_sae_align` (N, MAX_PIECES): the forward-only decoder-
        alignment term between each node's final-step hidden state and
        that SAME node's own top-1 active transcoder latent (deliberately
        WITHOUT a `torch.autograd.grad` backward pass -- cheap enough for
        the full export corpus);
      - `node_mask`/`node_sq` (canonical square, for policy-logit lookup)
        and `phys_sq` (`_physical_slots`, real board squares)."""
    n = int(bm.shape[0])
    nf, nm, ns, gf, ef, _yp, _nl = _extract_chunk((str(so_path), bm, wm, kg, white_turn, None, False, False))

    phys_sq = np.full((n, MAX_PIECES), -1, dtype=np.int16)
    for i in range(n):
        for slot, psq in enumerate(_physical_slots(int(bm[i]), int(wm[i]), bool(white_turn[i]))):
            phys_sq[i, slot] = psq

    value_parts, policy_parts = [], []
    gate_parts, msgnorm_parts = [], []
    sae_idx_parts, sae_val_parts, align_parts = [], [], []

    model.eval()
    k = model.layer.transcoder.k
    with torch.no_grad():
        for start in range(0, n, batch):
            end = min(start + batch, n)
            nfb = torch.from_numpy(nf[start:end]).to(device)
            nmb = torch.from_numpy(nm[start:end]).to(device)
            nsb = torch.from_numpy(ns[start:end]).to(device)
            gfb = torch.from_numpy(gf[start:end]).to(device)
            efb = torch.from_numpy(ef[start:end]).to(device)

            value, policy, _trunk, h, gate_stack, msgnorm_stack, sparse_stack = model.forward_export(
                nfb, nmb, nsb, gfb, efb,
            )
            value_parts.append(F.softmax(value, dim=-1).cpu().numpy())
            policy_parts.append(policy.cpu().numpy())
            gate_parts.append(gate_stack.cpu().numpy())
            msgnorm_parts.append(msgnorm_stack.cpu().numpy())

            # sparse_stack: (b, RECURRENT_STEPS, MAX_PIECES, D_SPARSE) -- per-step,
            # per-piece in-layer transcoder sparse codes.
            top_val, top_idx = sparse_stack.topk(k, dim=-1)
            sae_idx_parts.append(top_idx.cpu().numpy())
            sae_val_parts.append(top_val.cpu().numpy())

            # Forward-only decoder-alignment: each node's own top-1 active
            # LAST-STEP latent against that node's final hidden state.
            last_sparse = sparse_stack[:, -1]  # (b, MAX_PIECES, D_SPARSE)
            top1_idx = last_sparse.argmax(dim=-1)  # (b, MAX_PIECES)
            dec_cols = model.layer.transcoder.dec.weight.t()[top1_idx]  # (b, MAX_PIECES, D_MODEL)
            align = F.relu((h * dec_cols).sum(dim=-1)) * nmb.to(h.dtype)
            align_parts.append(align.cpu().numpy())

    return {
        "value_probs": np.concatenate(value_parts, axis=0),
        "policy_logits": np.concatenate(policy_parts, axis=0),
        "edge_gates": np.concatenate(gate_parts, axis=0),
        "edge_msg_norms": np.concatenate(msgnorm_parts, axis=0),
        "sae_top_idx": np.concatenate(sae_idx_parts, axis=0),
        "sae_top_val": np.concatenate(sae_val_parts, axis=0),
        "node_sae_align": np.concatenate(align_parts, axis=0),
        "node_mask": nm,
        "node_sq": ns,
        "phys_sq": phys_sq,
    }


def train_piece_hypergraph_4pc(
    tr_data, va_data, device: torch.device,
) -> tuple[PieceHypergraphAZ, float, float]:
    """Two-phase training: phase 1 over the stratified split, then phase 2
    hard-example mining -- fine-tunes over the training "boundary trap"
    states phase 1 misclassified (oversampled `HARD_EXAMPLE_OVERSAMPLE`x),
    continuing the same optimizer/schedule. Returns `(model,
    param_l2_delta, sae_reconstruction_mse_initial)` -- WLD/policy accuracy
    and the final SAE metrics are deliberately NOT computed here: they must
    describe the SERIALIZED fp16 checkpoint a consumer actually loads, so
    `main()` computes them AFTER `load_piece_hypergraph_checkpoint` round-
    trips the saved `.npz`, never this in-memory fp32 model."""
    nf_tr, nm_tr, ns_tr, gf_tr, ef_tr, yv_tr, yp_tr, nl_tr = tr_data
    nf_va, nm_va, ns_va, gf_va, ef_va, yv_va, yp_va, nl_va = va_data

    torch.manual_seed(SEED)
    model = PieceHypergraphAZ(d=D_MODEL, n_steps=RECURRENT_STEPS).to(device)
    init_params = torch.cat([p.detach().flatten().clone() for p in model.parameters()])

    total_epochs = EPOCHS + HARD_EXAMPLE_EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs, eta_min=LR * 0.03)
    value_loss_fn = nn.CrossEntropyLoss()

    # Keep compact tensors directly on GPU when VRAM allows (1.2M * ~400 floats ~= 1.9 GB).
    on_gpu = device.type == "cuda"
    nf_t = torch.from_numpy(nf_tr).to(device) if on_gpu else torch.from_numpy(nf_tr)
    nm_t = torch.from_numpy(nm_tr).to(device) if on_gpu else torch.from_numpy(nm_tr)
    ns_t = torch.from_numpy(ns_tr).to(device) if on_gpu else torch.from_numpy(ns_tr)
    gf_t = torch.from_numpy(gf_tr).to(device) if on_gpu else torch.from_numpy(gf_tr)
    ef_t = torch.from_numpy(ef_tr).to(device) if on_gpu else torch.from_numpy(ef_tr)
    yv_t = torch.from_numpy(yv_tr).to(device) if on_gpu else torch.from_numpy(yv_tr)
    yp_t = torch.from_numpy(yp_tr).to(device) if on_gpu else torch.from_numpy(yp_tr)

    n_tr = nf_t.shape[0]
    perm_gen = torch.Generator(device=device if on_gpu else "cpu").manual_seed(SEED + 1)

    # Held-out FULL `val`-split in-layer transcoder reconstruction MSE BEFORE
    # any training (random-init weights) -- `sae_reconstruction_mse_delta`
    # below must be the improvement training produced, never a post-hoc pin,
    # and never a 40k-state subsample standing in for the real split.
    mse_initial, _l0_initial, _fve_initial = model.transcoder_eval_full(nf_va, nm_va, gf_va, ef_va, device)

    def run_epoch(idx_source: torch.Tensor) -> None:
        model.train()
        for start in range(0, idx_source.shape[0], BATCH_SIZE):
            idx = idx_source[start:start + BATCH_SIZE]
            nfb = nf_t[idx] if on_gpu else nf_t[idx].to(device)
            nmb = nm_t[idx] if on_gpu else nm_t[idx].to(device)
            nsb = ns_t[idx] if on_gpu else ns_t[idx].to(device)
            gfb = gf_t[idx] if on_gpu else gf_t[idx].to(device)
            efb = ef_t[idx] if on_gpu else ef_t[idx].to(device)
            yvb = yv_t[idx] if on_gpu else yv_t[idx].to(device)
            ypb = yp_t[idx] if on_gpu else yp_t[idx].to(device)

            opt.zero_grad(set_to_none=True)
            v_logits, p_logits, recon_loss = model.forward_with_recon(nfb, nmb, nsb, gfb, efb)
            loss = (
                value_loss_fn(v_logits, yvb)
                + 0.5 * multilabel_policy_loss(p_logits, ypb)
                + TRANSCODER_RECON_WEIGHT * recon_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            model.layer.transcoder.normalize_decoder_unit_norm()
        sched.step()

    def quick_eval(epoch_label: str) -> None:
        va_acc, pa_acc = evaluate_value_policy(
            model, nf_va[:40000], nm_va[:40000], ns_va[:40000], gf_va[:40000], ef_va[:40000],
            yv_va[:40000], yp_va[:40000], nl_va[:40000], device,
        )
        print(f"  [{epoch_label}] val_wld_acc={va_acc:.4f} val_policy_top1_tactical={pa_acc:.4f}",
              file=sys.stderr, flush=True)

    # Phase 1: standard stratified-split epochs.
    for epoch in range(EPOCHS):
        perm = torch.randperm(n_tr, generator=perm_gen, device=device if on_gpu else "cpu")
        run_epoch(perm)
        if (epoch + 1) in (1, 5, EPOCHS):
            quick_eval(f"phase1 epoch {epoch + 1:2d}/{EPOCHS}")

    # Phase 2: hard-example mining over misclassified "boundary trap" states
    # from the real solve_tb dump -- never a synthetic fixture -- oversampled
    # `HARD_EXAMPLE_OVERSAMPLE`x in the fine-tuning stream.
    model.eval()
    with torch.no_grad():
        vl_tr, _pl_tr = _batched_eval(model, nf_tr, nm_tr, ns_tr, gf_tr, ef_tr, device)
        misclassified = (vl_tr.argmax(dim=1) != torch.from_numpy(yv_tr)).numpy()
    hard_idx_np = np.flatnonzero(misclassified)
    print(f"  hard-example mining: {hard_idx_np.size} boundary traps / {n_tr} train states",
          file=sys.stderr, flush=True)
    base_idx = torch.arange(n_tr, device=device if on_gpu else "cpu")
    if hard_idx_np.size > 0:
        hard_idx = torch.from_numpy(hard_idx_np).to(device if on_gpu else "cpu")
        augmented = torch.cat([base_idx] + [hard_idx] * HARD_EXAMPLE_OVERSAMPLE)
    else:
        augmented = base_idx

    for epoch in range(HARD_EXAMPLE_EPOCHS):
        perm = augmented[torch.randperm(augmented.shape[0], generator=perm_gen, device=device if on_gpu else "cpu")]
        run_epoch(perm)
        if (epoch + 1) in (1, HARD_EXAMPLE_EPOCHS):
            quick_eval(f"phase2 epoch {epoch + 1:2d}/{HARD_EXAMPLE_EPOCHS}")

    del nf_t, nm_t, ns_t, gf_t, ef_t, yv_t, yp_t
    if on_gpu:
        torch.cuda.empty_cache()

    final_params = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    param_l2_delta = float((final_params - init_params).norm().item())
    return model, param_l2_delta, mse_initial


def load_piece_hypergraph_checkpoint(ckpt_path: Path) -> PieceHypergraphAZ:
    """Shared checkpoint loader for downstream consumers (e.g. `ml/distill_ir.py`)
    -- single authoritative trunk, weight-tied recurrent layer AND its
    in-layer transcoder (`layer.transcoder.dec.*` included) loaded from the
    committed npz, never a raw half-loaded encoder-only NumPy shortcut that
    drops the decoder the forward-only alignment export needs."""
    npz = np.load(BytesIO(ckpt_path.read_bytes()))
    model = PieceHypergraphAZ(d=D_MODEL, n_steps=RECURRENT_STEPS)
    sd = {
        k[len("hypergraph."):]: torch.from_numpy(npz[k].astype(np.float32))
        for k in npz.files if k.startswith("hypergraph.")
    }
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-occupancy", action="store_true",
        help="Disable every rules-engine (ckr_bridge move-legality) derived "
             "input feature -- is_jumper/has_any_jump/mobility/capture "
             "hyperedges -- leaving only raw occupancy (black, white, "
             "kings, side to move) + board-position geometry as network "
             "input (README.md's raw-occupancy-only ablation).",
    )
    args = parser.parse_args()

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dump_path, ir_sha = solve_and_dump(tmp_path)
        num_boards, n, bm, wm, kg, cls = load_dump(dump_path)

        twin_board_idx = build_twin_board_index(bm, wm, kg)
        twin_state = rot180_swap_state(np.arange(n, dtype=np.int64), twin_board_idx)

        rng = np.random.default_rng(SEED)
        train_idx, val_idx, train_counts = stratified_split(cls, twin_state, rng, TRAIN_TOTAL, VAL_TOTAL)
        num_train_states = int(sum(train_counts.values()))
        class_counts = {CLASS_NAMES[c]: cnt for c, cnt in train_counts.items()}

        bridge_so = ckr_bridge.compile_bridge(tmp_path / "ckr_bridge_build")

        t_enc = time.time()
        nf_tr, nm_tr, ns_tr, gf_tr, ef_tr, yp_tr, nl_tr = encode_piece_hypergraph_dataset(
            bridge_so, bm, wm, kg, train_idx, cls, compute_labels=True, raw_occupancy=args.raw_occupancy,
        )
        yv_tr = cls[train_idx].astype(np.int64)
        nf_va, nm_va, ns_va, gf_va, ef_va, yp_va, nl_va = encode_piece_hypergraph_dataset(
            bridge_so, bm, wm, kg, val_idx, cls, compute_labels=True, raw_occupancy=args.raw_occupancy,
        )
        yv_va = cls[val_idx].astype(np.int64)
        print(f"train_az_sae: encoded {num_train_states}+{val_idx.shape[0]} sparse piece-hypergraphs "
              f"in {time.time() - t_enc:.1f}s", file=sys.stderr, flush=True)

    device = select_device()
    model, param_l2_delta, sae_mse_initial = train_piece_hypergraph_4pc(
        (nf_tr, nm_tr, ns_tr, gf_tr, ef_tr, yv_tr, yp_tr, nl_tr),
        (nf_va, nm_va, ns_va, gf_va, ef_va, yv_va, yp_va, nl_va),
        device,
    )

    ckpt_path = ROOT / "ml" / "train_4pc_checkpoint.npz"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"hypergraph.{name}": tensor.detach().cpu().numpy().astype(np.float16)
        for name, tensor in model.state_dict().items()
    }
    buf = BytesIO()
    np.savez_compressed(buf, **arrays)
    ckpt_bytes_raw = buf.getvalue()
    ckpt_path.write_bytes(ckpt_bytes_raw)
    checkpoint_bytes = int(ckpt_path.stat().st_size)
    ckpt_sha = sha256(ckpt_bytes_raw).hexdigest()

    # Re-evaluate from the SERIALIZED fp16 checkpoint, never the pre-save
    # in-memory fp32 model: every reported metric must describe what a
    # consumer loading THIS exact on-disk file actually gets.
    eval_model = load_piece_hypergraph_checkpoint(ckpt_path).to(device)
    val_acc, val_policy_acc = evaluate_value_policy(
        eval_model, nf_va, nm_va, ns_va, gf_va, ef_va, yv_va, yp_va, nl_va, device,
    )
    sae_mse_final, sae_l0, sae_fve = eval_model.transcoder_eval_full(nf_va, nm_va, gf_va, ef_va, device)
    sae_mse_delta = sae_mse_final - sae_mse_initial

    n_model_params = int(sum(p.numel() for p in model.parameters()))

    report = {
        "model_architecture": MODEL_ARCHITECTURE,
        "weight_tied_recurrent": True,
        "recurrent_steps": RECURRENT_STEPS,
        "in_layer_sparse_transcoder": True,
        "transcoder_d_sparse": D_SPARSE,
        "transcoder_topk": TRANSCODER_TOPK,
        "checkpoint_bytes": checkpoint_bytes,
        "model_param_count": n_model_params,
        "dataset_source": "solve_tb_dump",
        "num_train_states": num_train_states,
        "num_val_states": int(val_idx.shape[0]),
        "class_counts": class_counts,
        "val_wld_accuracy": round(val_acc, 6),
        "val_policy_top1_accuracy": round(val_policy_acc, 6),
        "val_policy_tactical_only": True,
        "sae_l0": round(sae_l0, 4),
        "sae_reconstruction_mse": round(sae_mse_final, 6),
        "sae_reconstruction_mse_delta": round(sae_mse_delta, 6),
        "sae_fve": round(sae_fve, 6),
        "sae_eval_split": "val",
        "sae_eval_full_val": True,
        "split_twin_disjoint": True,
        "raw_occupancy": bool(args.raw_occupancy),
        "post_serialization_eval": True,
        "param_l2_delta": round(param_l2_delta, 4),
        "compute_device": str(device),
        "train_seconds": round(time.time() - t0, 2),
        "checkpoint_sha256": ckpt_sha,
        "ir_sha256": compute_ir_sha256(),
    }
    if report["ir_sha256"] != ir_sha:
        raise RuntimeError(f"ir_sha256 mismatch: live {report['ir_sha256']!r} != solve_tb rerun {ir_sha!r}")

    out = ROOT / "reports" / "train_4pc.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
