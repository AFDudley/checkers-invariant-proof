#!/usr/bin/env python3
"""H1 / P09: Train a compact Sparse Piece-Hypergraph Network (<300 KB on disk)
and a held-out Relational Top-k SAE against the real retrograde 4-piece oracle.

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
  - 4-layer residual Piece-Hypergraph message-passing backbone (`d_model=48`)
    feeding a 3-class WLD value head, a per-piece 128-class (`fromSq*4+dir`)
    optimal-move policy head (scattering logits exclusively onto occupied
    canonical piece squares), and a held-out PyTorch Top-k relational SAE
    (`TopKSAE`: linear encoder/decoder with biases, 8x expansion, unit_norm
    decoder columns, evaluated strictly on held-out `val` activations).

Device selection integrates `scripts/fleet_schedule.py` (`decide_placement`:
kelce GPU 1 RTX 5070 / GPU 0 when free / marks MPS / clean CPU fallback).
"""
from __future__ import annotations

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

D_MODEL = 48
N_LAYERS = 4
EPOCHS = 18
BATCH_SIZE = 4096
LR = 3e-3
WEIGHT_DECAY = 1e-4
EVAL_BATCH = 16_384

EXPANSION = 8        # 8x latent expansion: 48 -> 384 relational latents
TOPK = 32            # Top-k sparsity on relational SAE
POLICY_CLASSES = 128  # fromSq(32) * dir(4)
POLICY_IGNORE_INDEX = -100

TRAIN_TOTAL = 1_200_000   # >= 1,000,000 required by gate p09
VAL_TOTAL = 300_000       # disjoint held-out split

SAE_TRUNK_SAMPLE = 200_000
SAE_VAL_SAMPLE = 50_000
SAE_STEPS = 2_500
SAE_BATCH = 1_024
SAE_LR = 1e-3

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


def stratified_split(cls_full: np.ndarray, rng: np.random.Generator, train_total: int, val_total: int):
    n = cls_full.shape[0]
    train_parts, val_parts = [], []
    train_counts: dict[int, int] = {}
    for c in (CLS_DRAW, CLS_WIN, CLS_LOSS):
        pop = np.flatnonzero(cls_full == c)
        want_train = int(round(train_total * pop.size / n))
        want_val = int(round(val_total * pop.size / n))
        if want_train + want_val > pop.size:
            raise RuntimeError(f"class {c} population {pop.size} too small for requested sample")
        chosen = rng.choice(pop, size=want_train + want_val, replace=False)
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
# and 1-ply optimal policy labels (parallelized across CPU workers).
# ---------------------------------------------------------------------------

def _extract_chunk(args):
    """Worker function: extracts sparse Piece-Hypergraph tensors + exact
    3-body `(attacker, victim, landing)` capture hyperedges + 1-ply optimal
    policy labels strictly via `ckr_bridge` (compiled `checkers_ir.cuh`)."""
    so_path, bms, wms, kgs, wts, cls_ref, compute_labels = args
    bridge = ckr_bridge.CkrBridge(Path(so_path))

    m = bms.shape[0]
    node_feat = np.zeros((m, MAX_PIECES, NODE_DIM), dtype=np.float32)
    node_mask = np.zeros((m, MAX_PIECES), dtype=np.bool_)
    node_sq = np.zeros((m, MAX_PIECES), dtype=np.int16)  # canonical square 0..31 for policy scatter
    glob_feat = np.zeros((m, GLOB_DIM), dtype=np.float32)
    edge_feat = np.zeros((m, MAX_PIECES, MAX_PIECES, EDGE_DIM), dtype=np.float32)
    y_policy = np.full(m, POLICY_IGNORE_INDEX, dtype=np.int64) if compute_labels else None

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
        # (c) 1-ply optimal policy label (when `compute_labels` is True).
        my_moves = bridge.atomic_successors(bm, wm, kg, wt, False, 0)
        opp_moves = bridge.atomic_successors(bm, wm, kg, not wt, False, 0)

        has_any_jump = 0.0
        mobility = float(len(my_moves))
        jumper_phys: set[int] = set()

        # Map (attacker_slot, victim_slot) -> (can_jump, land_row_norm, land_col_norm)
        # derived directly from `ckr_bridge.apply_atomic` (zero duplicate geometry!).
        cap_hyperedges: dict[tuple[int, int], tuple[float, float, float]] = {}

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
        gf[8] = min(mobility, 16.0) / 16.0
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

        # Exact 1-ply optimal policy label via ckr_bridge + retrograde oracle.
        if compute_labels and my_moves:
            best_fm: tuple[int, int] | None = None
            best_rank = -1

            def walk(cbm: int, cwm: int, ckg: int, cturn: bool, mid: bool, jsq: int,
                     first: tuple[int, int] | None, moves_opt=None) -> None:
                nonlocal best_fm, best_rank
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
                        best_fm = fm

            walk(bm, wm, kg, wt, False, 0, None, my_moves)
            if best_fm is not None:
                fs = int(rot_sq[best_fm[0]]) if wt else best_fm[0]
                dr = int(dir_flip[best_fm[1]]) if wt else best_fm[1]
                y_policy[idx] = fs * 4 + dr

    return node_feat, node_mask, node_sq, glob_feat, edge_feat, y_policy


def encode_piece_hypergraph_dataset(
    so_path: Path, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray,
    state_idx: np.ndarray, cls: np.ndarray | None = None,
    *, compute_labels: bool = True, workers: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Extracts sparse Piece-Hypergraph tensors for `state_idx` across CPU
    workers, reusing one compiled `ckr_bridge` shared library."""
    board_idx = state_idx // 2
    white_turn = (state_idx & 1).astype(np.bool_)
    bms = bm[board_idx]
    wms = wm[board_idx]
    kgs = kg[board_idx]

    n = state_idx.shape[0]
    n_workers = max(1, min(workers, os.cpu_count() or 1, (n + 4095) // 4096))
    if n_workers == 1 or n < 8192:
        return _extract_chunk((str(so_path), bms, wms, kgs, white_turn, cls, compute_labels))

    chunks = np.array_split(np.arange(n), n_workers)
    tasks = [
        (str(so_path), bms[c], wms[c], kgs[c], white_turn[c], cls, compute_labels)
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
    return nf, nm, ns, gf, ef, yp


# ---------------------------------------------------------------------------
# Stage 3: Compact Sparse Piece-Hypergraph Network (<300 KB checkpoint).
# ---------------------------------------------------------------------------

class PieceHypergraphLayer(nn.Module):
    """Typed relational + 3-body capture hyperedge message-passing layer over
    the k <= 4 active piece nodes, conditioned on global material/opposition."""

    def __init__(self, d: int):
        super().__init__()
        self.msg_fc = nn.Linear(3 * d, d, bias=True)
        self.gate_fc = nn.Linear(3 * d, 1, bias=True)
        self.upd_fc = nn.Linear(4 * d, d, bias=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, h: torch.Tensor, e: torch.Tensor, g: torch.Tensor,
                mask: torch.Tensor, pair_mask: torch.Tensor, return_gate: bool = False):
        # h: (B, 4, d), e: (B, 4, 4, d), g: (B, d), mask: (B, 4), pair_mask: (B, 4, 4)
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

        g_exp = g.unsqueeze(1).expand(-1, MAX_PIECES, -1)
        upd = F.silu(self.upd_fc(torch.cat([h, msg_sum, msg_max, g_exp], dim=-1)))
        out = self.norm(h + upd)
        out = out * mask.unsqueeze(-1)
        if return_gate:
            # `ml.train_az_sae.batched_export_distill`'s attention-edge export:
            # the per-pair attention gate and message norm THIS layer computed,
            # zero new parameters/weights -- same `gate`/`wmsg` tensors `out`
            # itself was already built from, just also handed back.
            return out, gate.squeeze(-1), wmsg.norm(dim=-1)
        return out


class PieceHypergraphAZ(nn.Module):
    """Compact sparse Piece-Hypergraph network (`model_architecture="piece_hypergraph"`):
    value head (3-class WLD) + per-piece relational policy head (128-class
    `fromSq*4+dir`), keeping total on-disk checkpoint strictly under 300 KB."""

    def __init__(self, d: int = D_MODEL, n_layers: int = N_LAYERS):
        super().__init__()
        self.node_embed = nn.Linear(NODE_DIM, d, bias=True)
        self.glob_embed = nn.Linear(GLOB_DIM, d, bias=True)
        self.edge_embed = nn.Linear(EDGE_DIM, d, bias=True)
        self.layers = nn.ModuleList(PieceHypergraphLayer(d) for _ in range(n_layers))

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
            for layer in self.layers:
                h = layer(h, e, g, mask_f, pair_mask)
            return h, g
        # `forward_export`'s attention-edge path: every layer's own gate/
        # message-norm, stacked over a new layer axis (`gate_stack`,
        # `msgnorm_stack`: (B, N_LAYERS, 4, 4)) so the caller can read both
        # the mean-over-layers and the final-layer signal without a second
        # forward pass.
        gates, msgnorms = [], []
        for layer in self.layers:
            h, gate, msgnorm = layer(h, e, g, mask_f, pair_mask, return_gate=True)
            gates.append(gate)
            msgnorms.append(msgnorm)
        return h, g, torch.stack(gates, dim=1), torch.stack(msgnorms, dim=1)

    def _readout(self, h: torch.Tensor, g: torch.Tensor, nm: torch.Tensor) -> torch.Tensor:
        """Fixed-size `D_MODEL`-dim relational board embedding: sum+max node
        pooling concatenated with the global embedding `g`. Shared verbatim
        by `trunk_vector`, `forward`, `forward_with_features`, and
        `compute_node_sae_attribution` below -- one pooling implementation,
        never a second copy that could silently diverge."""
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
        """Fixed-size `D_MODEL`-dim relational board embedding for value head & Top-k SAE."""
        h, g = self._encode_nodes(nf, nm, gf, ef)
        return self._readout(h, g, nm)

    def forward_with_features(self, nf: torch.Tensor, nm: torch.Tensor, ns: torch.Tensor,
                               gf: torch.Tensor, ef: torch.Tensor
                               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass exposing every intermediate the NN-spatial-mask
        and policy-head distillation (`ml/distill_ir.py`) reads: per-node
        embeddings `node_emb` (post message-passing, pre-pool -- the exact
        tensor `compute_node_sae_attribution`'s chain-rule gradient and
        decoder-alignment attribution differentiate/project), the global
        embedding `glob_emb`, and the pooled `trunk` the Top-k SAE encodes.
        `forward`/`trunk_vector` delegate to this and `_readout` rather than
        re-deriving the pooling a second time."""
        h, g = self._encode_nodes(nf, nm, gf, ef)
        trunk = self._readout(h, g, nm)
        value = self.value_head(trunk)
        policy = self._policy_logits(h, g, nf, ns, nm)
        return value, policy, h, g, trunk

    def forward_export(self, nf: torch.Tensor, nm: torch.Tensor, ns: torch.Tensor,
                        gf: torch.Tensor, ef: torch.Tensor
                        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`ml.train_az_sae.batched_export_distill`'s forward pass: identical
        value/policy/trunk computation as `forward_with_features` (same
        `_encode_nodes`/`_policy_logits`, zero duplicated pooling or scatter
        logic), plus every layer's own attention gate and message norm
        (`PieceHypergraphLayer.forward(..., return_gate=True)`) stacked over
        the layer axis."""
        h, g, gate_stack, msgnorm_stack = self._encode_nodes(nf, nm, gf, ef, collect_gates=True)
        trunk = self._readout(h, g, nm)
        value = self.value_head(trunk)
        policy = self._policy_logits(h, g, nf, ns, nm)
        return value, policy, trunk, h, gate_stack, msgnorm_stack

    def forward(self, nf: torch.Tensor, nm: torch.Tensor, ns: torch.Tensor,
                gf: torch.Tensor, ef: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        value, policy, _h, _g, _trunk = self.forward_with_features(nf, nm, ns, gf, ef)
        return value, policy


# ---------------------------------------------------------------------------
# Stage 4: Real PyTorch Top-k Relational Sparse Autoencoder.
# ---------------------------------------------------------------------------

class TopKSAE(nn.Module):
    """`nn.Linear` encoder/decoder with biases; decoder columns are
    renormalized to `unit_norm` after every optimizer step."""

    def __init__(self, d_in: int, expansion: int, k: int):
        super().__init__()
        self.k = min(k, d_in * expansion)
        self.enc = nn.Linear(d_in, d_in * expansion, bias=True)
        self.dec = nn.Linear(d_in * expansion, d_in, bias=True)
        self.normalize_decoder_unit_norm()

    def normalize_decoder_unit_norm(self) -> None:
        with torch.no_grad():
            w = self.dec.weight
            w /= w.norm(dim=0, keepdim=True).clamp_min(1e-8)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = torch.relu(self.enc(x))
        top = torch.topk(h, self.k, dim=1)
        mask = torch.zeros_like(h).scatter_(1, top.indices, 1.0)
        h_sparse = h * mask
        rec = self.dec(h_sparse)
        l0 = mask.sum(dim=1).mean()
        return rec, h_sparse, l0


def train_topk_sae_pt(x_tr: np.ndarray, x_va: np.ndarray, *, k: int, expansion: int,
                       steps: int, batch: int, lr: float, seed: int, device: torch.device):
    """Trains a real `TopKSAE` on `x_tr` relational trunk activations; MSE is
    measured strictly on held-out `x_va` (`sae_eval_split='val'`)."""
    torch.manual_seed(seed)
    d = x_tr.shape[1]
    sae = TopKSAE(d, expansion, k).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)

    x_tr_t = torch.from_numpy(x_tr).to(device)
    x_va_t = torch.from_numpy(x_va).to(device)

    sae.eval()
    with torch.no_grad():
        rec0, _, _ = sae(x_va_t)
        mse_initial = float(torch.mean((rec0 - x_va_t) ** 2).item())

    rng = np.random.default_rng(seed)
    n_tr = x_tr_t.shape[0]
    sae.train()
    l0_mean = 0.0
    for _step in range(steps):
        idx = rng.integers(0, n_tr, size=batch)
        xb = x_tr_t[idx]
        opt.zero_grad()
        rec, _, l0 = sae(xb)
        loss = torch.mean((rec - xb) ** 2)
        loss.backward()
        opt.step()
        sae.normalize_decoder_unit_norm()
        l0_mean = float(l0.item())

    sae.eval()
    with torch.no_grad():
        rec1, _, _ = sae(x_va_t)
        mse_final = float(torch.mean((rec1 - x_va_t) ** 2).item())

    return sae, l0_mean, mse_initial, mse_final


# ---------------------------------------------------------------------------
# Stage 5: Training & batched evaluation + fleet_schedule device selection.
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


def _batched_trunk(model: PieceHypergraphAZ, nf: np.ndarray, nm: np.ndarray,
                   gf: np.ndarray, ef: np.ndarray, device: torch.device, batch: int = EVAL_BATCH) -> np.ndarray:
    outs = []
    n = nf.shape[0]
    for start in range(0, n, batch):
        end = min(start + batch, n)
        t = model.trunk_vector(
            torch.from_numpy(nf[start:end]).to(device),
            torch.from_numpy(nm[start:end]).to(device),
            torch.from_numpy(gf[start:end]).to(device),
            torch.from_numpy(ef[start:end]).to(device),
        )
        outs.append(t.cpu())
    return torch.cat(outs).numpy().astype(np.float32)


def batched_infer(model: PieceHypergraphAZ, nf: np.ndarray, nm: np.ndarray, ns: np.ndarray,
                  gf: np.ndarray, ef: np.ndarray, device: torch.device, batch: int = EVAL_BATCH
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched `(value, policy, node_emb, glob_emb, trunk)` via
    `forward_with_features` -- the single authoritative inference path
    `ml/distill_ir.py`'s NN-spatial-mask extraction and policy-head
    distillation both read, never a second hand-rolled forward pass
    alongside `_batched_eval`/`_batched_trunk`."""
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


def compute_node_sae_attribution(
    model: PieceHypergraphAZ, sae: "TopKSAE",
    nf: np.ndarray, nm: np.ndarray, gf: np.ndarray, ef: np.ndarray,
    latent_idx: int, device: torch.device,
) -> np.ndarray:
    """Real per-node SAE-latent attribution (`ml/distill_ir.py`'s
    `extract_nn_spatial_masks` input): the EXACT chain-rule gradient of SAE
    latent `latent_idx`'s own pre-top-k activation with respect to every
    active piece-node's input features (`torch.autograd.grad`), scaled by
    that node's alignment with the latent's own `unit_norm` decoder column
    (`sae.dec.weight[:, latent_idx]`) -- two independent real signals
    (sensitivity and reconstruction direction) combined, never a hand-
    picked geometric region.

    MUST run in the parent process BEFORE `ProcessPoolExecutor` forks
    stratum workers: `nf` here carries `requires_grad_`, and autograd's
    thread-local state is not fork-safe. Callers pass only this function's
    plain NumPy return value into forked workers, never `model`/`sae`
    themselves for latent attribution.
    """
    nf_t = torch.from_numpy(nf).to(device).requires_grad_(True)
    nm_t = torch.from_numpy(nm).to(device)
    gf_t = torch.from_numpy(gf).to(device)
    ef_t = torch.from_numpy(ef).to(device)

    h, g = model._encode_nodes(nf_t, nm_t, gf_t, ef_t)
    trunk = model._readout(h, g, nm_t)
    latent_pre = F.relu(sae.enc(trunk))[:, latent_idx]
    (grad,) = torch.autograd.grad(latent_pre.sum(), nf_t, retain_graph=False)
    node_grad_mag = grad.detach().abs().sum(dim=-1)  # (B, MAX_PIECES) chain-rule attribution

    dec_col = sae.dec.weight[:, latent_idx].detach()  # (D_MODEL,) unit-norm decoder direction
    decoder_alignment = F.relu((h.detach() * dec_col.view(1, 1, -1)).sum(dim=-1))  # (B, MAX_PIECES)

    attribution = (node_grad_mag * decoder_alignment) * nm_t.to(node_grad_mag.dtype)
    return attribution.cpu().numpy().astype(np.float32)


def batched_value_probs(model: PieceHypergraphAZ, so_path: Path,
                        bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, white_turn: np.ndarray,
                        device: torch.device, batch: int = EVAL_BATCH) -> np.ndarray:
    """Value-head-only GPU export for `ml/distill_ir.py`'s 1-ply VIPER
    Q-lookahead leaf states: reuses `_extract_chunk` (zero duplicated
    feature extraction) + `PieceHypergraphAZ.forward`'s own value head,
    never the full `batched_export_distill` attention/SAE export machinery
    a mere `V(s')` scalar lookup does not need. Returns softmax `(N, 3)`
    `[draw, win, loss]` probabilities, side-to-move-at-`s'` perspective."""
    n = int(bm.shape[0])
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    nf, nm, ns, gf, ef, _yp = _extract_chunk((str(so_path), bm, wm, kg, white_turn, None, False))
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


def batched_export_distill(model: PieceHypergraphAZ, sae: "TopKSAE", so_path: Path,
                           bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, white_turn: np.ndarray,
                           device: torch.device, batch: int = EVAL_BATCH) -> dict[str, np.ndarray]:
    """`ml/distill_ir.py`'s thin GPU export driver's one authoritative
    inference path: extracts sparse Piece-Hypergraph tensors
    (`_extract_chunk`, zero duplicated feature code) for an arbitrary raw
    `(bm, wm, kg, white_turn)` board batch -- never routed through
    `encode_piece_hypergraph_dataset`'s dense-rank-indexed training path,
    which does not cover DAgger-reached terminal boards -- runs the real
    trained value/policy/attention/SAE heads under `torch.no_grad()`, and
    emits every raw tensor the driver needs to assemble
    `CheckersSynth.Types.BoardSample` JSON:
      - `value_probs` (N, 3) softmax `[draw, win, loss]`;
      - `policy_logits` (N, 128);
      - `edge_gates`/`edge_msg_norms` (N, N_LAYERS, 4, 4): every layer's own
        `PieceHypergraphLayer.forward(..., return_gate=True)` signal (the
        driver reduces this to `gateMean`/`gateLast`/`msgNorm`, never a
        second forward pass per aggregation);
      - sparse `sae_top_idx`/`sae_top_val` (N, `sae.k`): `TopKSAE`'s own
        top-k activations, recovered from `h_sparse.topk` rather than a
        second encoder pass;
      - `node_sae_align` (N, MAX_PIECES): the forward-only decoder-
        alignment term of `compute_node_sae_attribution` against each
        sample's OWN top-1 active latent -- deliberately WITHOUT that
        function's per-sample `torch.autograd.grad` backward pass (cheap
        enough for the full export corpus, not just one chosen stratum
        latent);
      - `node_mask`/`node_sq` (canonical square, for policy-logit lookup)
        and `phys_sq` (`_physical_slots`, real board squares)."""
    n = int(bm.shape[0])
    nf, nm, ns, gf, ef, _yp = _extract_chunk((str(so_path), bm, wm, kg, white_turn, None, False))

    phys_sq = np.full((n, MAX_PIECES), -1, dtype=np.int16)
    for i in range(n):
        for slot, psq in enumerate(_physical_slots(int(bm[i]), int(wm[i]), bool(white_turn[i]))):
            phys_sq[i, slot] = psq

    value_parts, policy_parts = [], []
    gate_parts, msgnorm_parts = [], []
    sae_idx_parts, sae_val_parts, align_parts = [], [], []

    model.eval()
    sae.eval()
    with torch.no_grad():
        for start in range(0, n, batch):
            end = min(start + batch, n)
            nfb = torch.from_numpy(nf[start:end]).to(device)
            nmb = torch.from_numpy(nm[start:end]).to(device)
            nsb = torch.from_numpy(ns[start:end]).to(device)
            gfb = torch.from_numpy(gf[start:end]).to(device)
            efb = torch.from_numpy(ef[start:end]).to(device)

            value, policy, trunk, h, gate_stack, msgnorm_stack = model.forward_export(nfb, nmb, nsb, gfb, efb)
            value_parts.append(F.softmax(value, dim=-1).cpu().numpy())
            policy_parts.append(policy.cpu().numpy())
            gate_parts.append(gate_stack.cpu().numpy())
            msgnorm_parts.append(msgnorm_stack.cpu().numpy())

            _rec, h_sparse, _l0 = sae(trunk)
            top_val, top_idx = h_sparse.topk(sae.k, dim=1)
            sae_idx_parts.append(top_idx.cpu().numpy())
            sae_val_parts.append(top_val.cpu().numpy())

            dec_cols = sae.dec.weight[:, top_idx[:, 0]].transpose(0, 1)  # (b, D_MODEL): each sample's own top-1 latent
            align = F.relu((h * dec_cols.unsqueeze(1)).sum(dim=-1)) * nmb.to(h.dtype)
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
) -> tuple[PieceHypergraphAZ, float, float, float]:
    nf_tr, nm_tr, ns_tr, gf_tr, ef_tr, yv_tr, yp_tr = tr_data
    nf_va, nm_va, ns_va, gf_va, ef_va, yv_va, yp_va = va_data

    torch.manual_seed(SEED)
    model = PieceHypergraphAZ(d=D_MODEL, n_layers=N_LAYERS).to(device)
    init_params = torch.cat([p.detach().flatten().clone() for p in model.parameters()])

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.03)
    value_loss_fn = nn.CrossEntropyLoss()
    policy_loss_fn = nn.CrossEntropyLoss(ignore_index=POLICY_IGNORE_INDEX)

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

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_tr, generator=perm_gen, device=device if on_gpu else "cpu")
        for start in range(0, n_tr, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            nfb = nf_t[idx] if on_gpu else nf_t[idx].to(device)
            nmb = nm_t[idx] if on_gpu else nm_t[idx].to(device)
            nsb = ns_t[idx] if on_gpu else ns_t[idx].to(device)
            gfb = gf_t[idx] if on_gpu else gf_t[idx].to(device)
            efb = ef_t[idx] if on_gpu else ef_t[idx].to(device)
            yvb = yv_t[idx] if on_gpu else yv_t[idx].to(device)
            ypb = yp_t[idx] if on_gpu else yp_t[idx].to(device)

            opt.zero_grad(set_to_none=True)
            v_logits, p_logits = model(nfb, nmb, nsb, gfb, efb)
            loss = value_loss_fn(v_logits, yvb) + 0.5 * policy_loss_fn(p_logits, ypb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if (epoch + 1) in (1, 5, 10, 15, EPOCHS):
            model.eval()
            with torch.no_grad():
                vl, pl = _batched_eval(model, nf_va[:40000], nm_va[:40000], ns_va[:40000],
                                       gf_va[:40000], ef_va[:40000], device)
                va_acc = (vl.argmax(dim=1) == torch.from_numpy(yv_va[:40000])).float().mean().item()
                pm = torch.from_numpy(yp_va[:40000]) != POLICY_IGNORE_INDEX
                pa_acc = (pl.argmax(dim=1)[pm] == torch.from_numpy(yp_va[:40000])[pm]).float().mean().item()
            print(f"  [epoch {epoch + 1:2d}/{EPOCHS}] val_wld_acc={va_acc:.4f} val_policy_top1={pa_acc:.4f}",
                  file=sys.stderr, flush=True)

    del nf_t, nm_t, ns_t, gf_t, ef_t, yv_t, yp_t
    if on_gpu:
        torch.cuda.empty_cache()

    model.eval()
    with torch.no_grad():
        value_logits, policy_logits = _batched_eval(model, nf_va, nm_va, ns_va, gf_va, ef_va, device)
        yv_va_t = torch.from_numpy(yv_va)
        yp_va_t = torch.from_numpy(yp_va)
        val_acc = float((value_logits.argmax(dim=1) == yv_va_t).float().mean().item())
        policy_mask = yp_va_t != POLICY_IGNORE_INDEX
        val_policy_acc = float(
            (policy_logits.argmax(dim=1)[policy_mask] == yp_va_t[policy_mask]).float().mean().item()
        )

    final_params = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    param_l2_delta = float((final_params - init_params).norm().item())
    return model, val_acc, val_policy_acc, param_l2_delta


def load_piece_hypergraph_checkpoint(ckpt_path: Path) -> tuple[PieceHypergraphAZ, "TopKSAE"]:
    """Shared checkpoint loader for downstream consumers (e.g. `ml/distill_ir.py`)
    -- single authoritative trunk AND full Top-k SAE (encoder AND decoder,
    `sae.dec.*` included) loaded from the committed npz, never a raw
    half-loaded encoder-only NumPy shortcut that drops the decoder
    `compute_node_sae_attribution` needs for its unit-norm alignment term."""
    npz = np.load(BytesIO(ckpt_path.read_bytes()))
    model = PieceHypergraphAZ(d=D_MODEL, n_layers=N_LAYERS)
    sd = {
        k[len("hypergraph."):]: torch.from_numpy(npz[k].astype(np.float32))
        for k in npz.files if k.startswith("hypergraph.")
    }
    model.load_state_dict(sd, strict=True)
    model.eval()

    sae = TopKSAE(D_MODEL, EXPANSION, TOPK)
    sae_sd = {
        k[len("sae."):]: torch.from_numpy(npz[k].astype(np.float32))
        for k in npz.files if k.startswith("sae.")
    }
    sae.load_state_dict(sae_sd, strict=True)
    sae.eval()
    return model, sae


def main() -> int:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dump_path, ir_sha = solve_and_dump(tmp_path)
        num_boards, n, bm, wm, kg, cls = load_dump(dump_path)

        rng = np.random.default_rng(SEED)
        train_idx, val_idx, train_counts = stratified_split(cls, rng, TRAIN_TOTAL, VAL_TOTAL)
        num_train_states = int(sum(train_counts.values()))
        class_counts = {CLASS_NAMES[c]: cnt for c, cnt in train_counts.items()}

        bridge_so = ckr_bridge.compile_bridge(tmp_path / "ckr_bridge_build")

        t_enc = time.time()
        nf_tr, nm_tr, ns_tr, gf_tr, ef_tr, yp_tr = encode_piece_hypergraph_dataset(
            bridge_so, bm, wm, kg, train_idx, cls, compute_labels=True,
        )
        yv_tr = cls[train_idx].astype(np.int64)
        nf_va, nm_va, ns_va, gf_va, ef_va, yp_va = encode_piece_hypergraph_dataset(
            bridge_so, bm, wm, kg, val_idx, cls, compute_labels=True,
        )
        yv_va = cls[val_idx].astype(np.int64)
        print(f"train_az_sae: encoded {num_train_states}+{val_idx.shape[0]} sparse piece-hypergraphs "
              f"in {time.time() - t_enc:.1f}s", file=sys.stderr, flush=True)

    device = select_device()
    model, val_acc, val_policy_acc, param_l2_delta = train_piece_hypergraph_4pc(
        (nf_tr, nm_tr, ns_tr, gf_tr, ef_tr, yv_tr, yp_tr),
        (nf_va, nm_va, ns_va, gf_va, ef_va, yv_va, yp_va),
        device,
    )

    sae_rng = np.random.default_rng(SEED + 3)
    sae_tr_idx = sae_rng.choice(nf_tr.shape[0], size=min(SAE_TRUNK_SAMPLE, nf_tr.shape[0]), replace=False)
    sae_va_idx = sae_rng.choice(nf_va.shape[0], size=min(SAE_VAL_SAMPLE, nf_va.shape[0]), replace=False)
    model.eval()
    with torch.no_grad():
        trunk_tr = _batched_trunk(model, nf_tr[sae_tr_idx], nm_tr[sae_tr_idx], gf_tr[sae_tr_idx], ef_tr[sae_tr_idx], device)
        trunk_va = _batched_trunk(model, nf_va[sae_va_idx], nm_va[sae_va_idx], gf_va[sae_va_idx], ef_va[sae_va_idx], device)

    sae, sae_l0, sae_mse_initial, sae_mse_final = train_topk_sae_pt(
        trunk_tr, trunk_va, k=TOPK, expansion=EXPANSION,
        steps=SAE_STEPS, batch=SAE_BATCH, lr=SAE_LR, seed=SEED + 2, device=device,
    )
    sae_mse_delta = sae_mse_final - sae_mse_initial

    ckpt_path = ROOT / "ml" / "train_4pc_checkpoint.npz"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"hypergraph.{name}": tensor.detach().cpu().numpy().astype(np.float16)
        for name, tensor in model.state_dict().items()
    }
    arrays.update({
        f"sae.{name}": tensor.detach().cpu().numpy().astype(np.float16)
        for name, tensor in sae.state_dict().items()
    })
    buf = BytesIO()
    np.savez_compressed(buf, **arrays)
    ckpt_bytes_raw = buf.getvalue()
    ckpt_path.write_bytes(ckpt_bytes_raw)
    checkpoint_bytes = int(ckpt_path.stat().st_size)
    ckpt_sha = sha256(ckpt_bytes_raw).hexdigest()

    n_model_params = int(sum(p.numel() for p in model.parameters()))
    n_sae_params = int(sum(p.numel() for p in sae.parameters()))

    report = {
        "model_architecture": MODEL_ARCHITECTURE,
        "checkpoint_bytes": checkpoint_bytes,
        "model_param_count": n_model_params,
        "sae_param_count": n_sae_params,
        "dataset_source": "solve_tb_dump",
        "num_train_states": num_train_states,
        "num_val_states": int(val_idx.shape[0]),
        "class_counts": class_counts,
        "val_wld_accuracy": round(val_acc, 6),
        "val_policy_top1_accuracy": round(val_policy_acc, 6),
        "sae_l0": round(sae_l0, 4),
        "sae_reconstruction_mse": round(sae_mse_final, 6),
        "sae_reconstruction_mse_delta": round(sae_mse_delta, 6),
        "sae_eval_split": "val",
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
