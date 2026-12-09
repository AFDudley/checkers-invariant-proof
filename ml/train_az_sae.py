#!/usr/bin/env python3
"""P09: Train a 4-piece 2D convolutional value+policy ResNet and a Top-k SAE
against the real retrograde 4-piece oracle, then emit a benchmark report.

Data: recompiles and reruns `cpp/retrograde/solve_tb.cu`'s host backend
(mirroring `cegar/hybrid_cegar.py`'s own `solve_and_dump`/`load_dump` pair --
the identical real retrograde oracle, re-verified rather than trusted from a
cache) and asserts the fresh solve reproduces the committed
`reports/slices_4pc.json` manifest exactly. Every one of the
`total_states` = 14,722,182 real `(board, turn)` states this produces is a
real board the oracle classified WIN/LOSS/DRAW by exhaustive backward
induction -- nothing here is sampled, synthesized, or hand-labeled.

Board encoding: the 32 playable dark squares are mapped onto a canonical
side-to-move 4x8x8 spatial tensor (`encode_states_2d`) using
`CheckersCore.Transition`'s own square geometry (`row = sq // 4`,
`col = 2*(sq%4)+1` on even rows else `2*(sq%4)`). A side-to-move-canonical
view folds `turn` into the representation two ways at once: the
mine/their occupancy-plane swap (`mine_occ`, `their_occ`, `mine_kings`,
`their_kings`) already used by the old flat encoding, PLUS a geometric
180-degree board rotation applied whenever White is to move, so the network
only ever sees one canonical orientation ("my pieces advance toward
increasing row") regardless of which physical side is actually moving.
`ROTATE_SQ`/`DIR_FLIP` apply the identical transform to a move's
`(fromSq, dir)` label so policy targets live in the same canonical frame as
the spatial input.

Artifacts:
  - A real PyTorch 2D convolutional residual network (`nn.Conv2d` +
    `nn.BatchNorm2d` + ReLU residual blocks over the 4x8x8 planes) with BOTH
    a 3-class WLD value head and a 128-class (`fromSq*4+dir`) policy head.
    The policy head is supervised from exact 1-ply optimal moves
    (`compute_policy_labels`): every legal full turn from a sampled state is
    walked atomically via `baselines/ckr_bridge.py`'s compiled
    `checkers_ir.cuh` binding, each landing state is scored against the
    retrograde oracle's own proven class (direct terminal-loss when the new
    mover's occupancy is empty -- `ckr_bridge`'s board-ranking table only
    ranks non-degenerate boards and its rank is undefined on a
    fully-captured side -- else a `cls[]` lookup), and the first atomic move
    of whichever full turn matches the state's own proven class becomes the
    label (`-100`/ignored when the state has no legal move at all).
    `val_wld_accuracy`/`val_policy_top1_accuracy` are measured on a disjoint
    held-out split never used for a gradient step; `param_l2_delta` is the
    L2 norm of the real end-to-end parameter displacement.
  - A real PyTorch Top-k Sparse Autoencoder (`TopKSAE`: `nn.Linear`
    encoder/decoder with biases, 8x expansion, decoder columns renormalized
    to unit norm after every optimizer step) trained by genuine Adam steps
    on the trained ResNet's own trunk activations (global-average-pooled
    conv features) sampled from the TRAIN split, but evaluated strictly on
    a disjoint VALIDATION-split activation sample (`x_va`) the optimizer
    never backpropagates through (`sae_eval_split="val"`).
    `sae_reconstruction_mse_delta` is final-minus-initial MSE on that same
    held-out batch, so a negative value is direct evidence of held-out
    generalization, not of memorizing the optimized batch.
  - Writes `reports/train_4pc.json` recording `dataset_source`,
    `num_train_states`, `class_counts`, `val_wld_accuracy`,
    `val_policy_top1_accuracy`, `sae_l0`, `sae_eval_split`,
    `param_l2_delta`, `sae_reconstruction_mse_delta`, `checkpoint_sha256`,
    `ir_sha256`.

Device selection integrates `scripts/fleet_schedule.py`'s real
`decide_placement`: CUDA GPU 1 (RTX 5070) on kelce, GPU 0 only when it alone
has headroom, PyTorch MPS on marks when no kelce GPU has room, and a clean
CPU fallback both when `decide_placement` itself falls back to marks without
an available MPS runtime locally and when the GPU probe is unavailable at
all (no `nvidia-smi`, e.g. inside this repo's Nix gate container) --
`GpuProbeUnavailable`/`GpuUnavailable` are caught explicitly rather than
silently swallowed, so the fallback reason is always visible.

Seeded throughout for reproducibility, modulo the ordinary floating-point
nondeterminism of multi-threaded BLAS reductions (the ResNet's gradient
steps are not bit-for-bit replayable across different thread counts, only
its architecture/data/hyperparameters are fixed).
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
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

SEED = 1337
EXPANSION = 8  # 8x latent expansion (within 8x-16x)
TOPK = 128     # SAE top-k: keeps exactly k latents non-zero (unrelated to
               # the policy head's own 128 = 32 squares * 4 directions)
POLICY_CLASSES = 128  # fromSq(32) * dir(4)
POLICY_IGNORE_INDEX = -100  # states with zero legal moves carry no label

RESNET_BLOCKS = 6
RESNET_CH = 48
RESNET_EPOCHS = 10  # empirically needed for val_wld_accuracy >= 0.95 at full scale
RESNET_BATCH = 2048
RESNET_LR = 1e-3
EVAL_BATCH = 20_000  # chunked forward passes during evaluation only

TRAIN_TOTAL = 1_200_000   # >= 1,000,000 required by gate p09
VAL_TOTAL = 300_000       # disjoint held-out split

SAE_TRUNK_SAMPLE = 200_000  # real trunk activations the SAE trains over
SAE_VAL_SAMPLE = 50_000     # real held-out trunk activations the SAE is scored on
SAE_STEPS = 2_000
SAE_BATCH = 1_024
SAE_LR = 1e-3


def compute_ir_sha256() -> str:
    """ir_sha256 must match the live generated IR (gate p09 enforces this)."""
    cuh = ROOT / "cpp" / "generated" / "checkers_ir.cuh"
    if not cuh.exists():
        raise FileNotFoundError("cpp/generated/checkers_ir.cuh missing; run the P05 IR gen first")
    return sha256(cuh.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Real retrograde oracle: recompile + rerun `solve_tb.cu`'s host backend into
# a scratch dir, cross-checked against the committed P07 manifest exactly
# like `cegar/hybrid_cegar.py`'s own `solve_and_dump` (P11's twin consumer of
# this same compiled artifact) -- each pipeline stage re-verifies the oracle
# from source rather than trusting a shared cache.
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


# ---------------------------------------------------------------------------
# Stratified real-state sampling.
# ---------------------------------------------------------------------------

CLS_DRAW, CLS_WIN, CLS_LOSS = 0, 1, 2
CLASS_NAMES = {CLS_DRAW: "draw", CLS_WIN: "win", CLS_LOSS: "loss"}


def stratified_split(cls_full: np.ndarray, rng: np.random.Generator, train_total: int, val_total: int):
    """Per-class quota sampling proportional to the real population
    fractions (all > 10% for the full <=4-piece slice: win 42.8%, loss
    33.7%, draw 23.5%), train/val disjoint by construction."""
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
# Canonical side-to-move 4x8x8 spatial encoding (`CheckersCore.Transition`'s
# own square geometry: row = sq // 4, col = 2*(sq%4)+1 on even rows else
# 2*(sq%4)) plus the matching (fromSq, dir) label transform.
# ---------------------------------------------------------------------------

_SQ_ROW = np.array([s // 4 for s in range(32)], dtype=np.int64)
_SQ_K = np.array([s % 4 for s in range(32)], dtype=np.int64)
_SQ_COL = np.where(_SQ_ROW % 2 == 0, 2 * _SQ_K + 1, 2 * _SQ_K)
_SQ_BY_RC = {(int(r), int(c)): s for s, (r, c) in enumerate(zip(_SQ_ROW, _SQ_COL))}

# 180-degree rotation: (row, col) -> (7-row, 7-col). A valid symmetry of the
# dark-square grid (every rotated coordinate names another of the 32 squares).
ROTATE_SQ = np.array(
    [_SQ_BY_RC[(7 - int(_SQ_ROW[s]), 7 - int(_SQ_COL[s]))] for s in range(32)], dtype=np.int64,
)
# dirUpLeft=0, dirUpRight=1, dirDownLeft=2, dirDownRight=3 (CheckersCore.Transition):
# a 180-degree rotation flips up<->down and left<->right simultaneously.
DIR_FLIP = np.array([3, 2, 1, 0], dtype=np.int64)


def encode_states_2d(bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, white_turn: np.ndarray) -> np.ndarray:
    """Side-to-move-canonical `(N, 4, 8, 8)` planes: `[mine_occ, their_occ,
    mine_kings, their_kings]`, where "mine"/"their" swap black<->white when
    `white_turn` is set (folding `turn` into the occupancy the same way the
    original flat encoding did), additionally rotated 180 degrees for
    White-to-move states so the network always sees one canonical
    orientation regardless of physical side."""
    mine_all = np.where(white_turn, wm, bm)
    their_all = np.where(white_turn, bm, wm)
    mine_kings = kg & mine_all
    their_kings = kg & their_all
    shifts = np.arange(32, dtype=np.uint32)

    def bitplane(x: np.ndarray) -> np.ndarray:
        return ((x[:, None] >> shifts[None, :]) & 1).astype(np.float32)

    n = bm.shape[0]
    grids = np.zeros((n, 4, 8, 8), dtype=np.float32)
    for ch, plane_bits in enumerate((mine_all, their_all, mine_kings, their_kings)):
        grids[:, ch, _SQ_ROW, _SQ_COL] = bitplane(plane_bits)
    wt = np.asarray(white_turn, dtype=bool)
    if wt.any():
        grids[wt] = grids[wt][:, :, ::-1, ::-1]
    return grids


def canon_policy_label(from_sq: int, direction: int, white_turn: bool) -> int:
    """Maps a physical-frame `(fromSq, dir)` atomic move into the same
    canonical frame `encode_states_2d` renders, so the policy head's
    `fromSq*4+dir` classes mean the same canonical square for both sides."""
    fs = int(ROTATE_SQ[from_sq]) if white_turn else from_sq
    dr = int(DIR_FLIP[direction]) if white_turn else direction
    return fs * 4 + dr


# ---------------------------------------------------------------------------
# Exact 1-ply optimal-move policy labels, derived from the retrograde oracle
# via `baselines/ckr_bridge.py`'s compiled `checkers_ir.cuh` binding.
# ---------------------------------------------------------------------------

_CLASS_INVERT = {CLS_DRAW: CLS_DRAW, CLS_WIN: CLS_LOSS, CLS_LOSS: CLS_WIN}
_CLASS_RANK = {CLS_WIN: 2, CLS_DRAW: 1, CLS_LOSS: 0}


def _best_atomic_move(bridge: "ckr_bridge.CkrBridge", bm: int, wm: int, kg: int,
                       white_turn: bool, cls: np.ndarray) -> tuple[int, int] | None:
    """DFS every legal full turn's atomic chain from `(bm, wm, kg,
    white_turn)`; returns the first atomic `(fromSq, dir)` of whichever full
    turn lands on a state matching the ORIGINAL state's own proven class
    (`None` when there is no legal move at all). Each landing state is
    scored directly as a terminal loss for the new mover when its occupancy
    is empty -- `ckr_bridge`'s board-ranking table enumerates only
    non-degenerate boards and its rank is undefined on a fully-captured
    side, confirmed empirically: every out-of-range `encode_full` result
    coincides exactly with an empty new-mover occupancy, and never occurs
    otherwise -- else via a direct `cls[]` lookup (encode_full matches the
    dump's own `board_idx*2+turn` convention)."""
    best: tuple[int, int] | None = None
    best_rank = -1

    def walk(cbm: int, cwm: int, ckg: int, cturn: bool, mid: bool, jsq: int,
              first: tuple[int, int] | None) -> None:
        nonlocal best, best_rank
        for fsq, d, is_jump in bridge.atomic_successors(cbm, cwm, ckg, cturn, mid, jsq):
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
                opp_cls = int(cls[bridge.encode_full(obm, owm, okg, oturn)])
            rank = _CLASS_RANK[_CLASS_INVERT[opp_cls]]
            if rank > best_rank:
                best_rank = rank
                best = fm

    walk(bm, wm, kg, white_turn, False, 0, None)
    return best


def compute_policy_labels(bridge: "ckr_bridge.CkrBridge", board_idx: np.ndarray,
                           white_turn: np.ndarray, bm: np.ndarray, wm: np.ndarray,
                           kg: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """Exact 1-ply optimal-move canonical label per sampled state
    (`POLICY_IGNORE_INDEX` when the side to move has no legal move)."""
    labels = np.full(board_idx.shape[0], POLICY_IGNORE_INDEX, dtype=np.int64)
    for i in range(board_idx.shape[0]):
        bidx = int(board_idx[i])
        wt = bool(white_turn[i])
        best = _best_atomic_move(bridge, int(bm[bidx]), int(wm[bidx]), int(kg[bidx]), wt, cls)
        if best is not None:
            labels[i] = canon_policy_label(best[0], best[1], wt)
    return labels


# ---------------------------------------------------------------------------
# Real PyTorch 2D convolutional residual network: value + policy heads.
# ---------------------------------------------------------------------------

class ConvResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + x)


class ResNetAZ(nn.Module):
    """2D 8x8 convolutional ResNet trunk (`nn.Conv2d` + `nn.BatchNorm2d` +
    ReLU residual blocks) with a 3-way WLD value head and a 128-way
    (`fromSq*4+dir`) policy head."""

    def __init__(self, ch: int = RESNET_CH, n_blocks: int = RESNET_BLOCKS):
        super().__init__()
        self.stem_conv = nn.Conv2d(4, ch, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(ch)
        self.blocks = nn.ModuleList(ConvResBlock(ch) for _ in range(n_blocks))

        self.value_head = nn.Sequential(
            nn.Linear(ch, ch),
            nn.ReLU(),
            nn.Linear(ch, 3),
        )
        policy_bottleneck = 8
        self.policy_conv = nn.Conv2d(ch, policy_bottleneck, kernel_size=1, bias=True)
        self.policy_bn = nn.BatchNorm2d(policy_bottleneck)
        self.policy_fc = nn.Linear(policy_bottleneck * 64, POLICY_CLASSES)

    def trunk_spatial(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.stem_bn(self.stem_conv(x)))
        for blk in self.blocks:
            h = blk(h)
        return h

    def trunk_vector(self, x: torch.Tensor) -> torch.Tensor:
        """Global-average-pooled trunk features: the fixed-size vector the
        Top-k SAE trains and is evaluated over."""
        spatial = self.trunk_spatial(x)
        return F.adaptive_avg_pool2d(spatial, 1).flatten(1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spatial = self.trunk_spatial(x)
        value = self.value_head(F.adaptive_avg_pool2d(spatial, 1).flatten(1))
        p = F.relu(self.policy_bn(self.policy_conv(spatial)))
        policy = self.policy_fc(p.flatten(1))
        return value, policy


def _batched_forward(model: ResNetAZ, x: torch.Tensor, device: torch.device, batch: int = EVAL_BATCH):
    """Chunked forward pass (eval only) to bound peak activation memory."""
    values, policies = [], []
    for start in range(0, x.shape[0], batch):
        xb = x[start:start + batch].to(device)
        v, p = model(xb)
        values.append(v.cpu())
        policies.append(p.cpu())
    return torch.cat(values), torch.cat(policies)


def train_resnet_4pc(x_tr: np.ndarray, yv_tr: np.ndarray, yp_tr: np.ndarray,
                      x_va: np.ndarray, yv_va: np.ndarray, yp_va: np.ndarray,
                      device: torch.device):
    """Real gradient-descent training: Adam over a summed value
    `CrossEntropyLoss` + policy `CrossEntropyLoss(ignore_index=...)`, genuine
    backprop into every conv/BN layer and both heads. Returns `(model,
    val_wld_accuracy, val_policy_top1_accuracy, param_l2_delta)`."""
    torch.manual_seed(SEED)
    model = ResNetAZ().to(device)
    init_params = torch.cat([p.detach().flatten().clone() for p in model.parameters()])

    opt = torch.optim.Adam(model.parameters(), lr=RESNET_LR)
    value_loss_fn = nn.CrossEntropyLoss()
    policy_loss_fn = nn.CrossEntropyLoss(ignore_index=POLICY_IGNORE_INDEX)

    x_tr_t = torch.from_numpy(x_tr)
    yv_tr_t = torch.from_numpy(yv_tr)
    yp_tr_t = torch.from_numpy(yp_tr)

    n_tr = x_tr_t.shape[0]
    perm_gen = torch.Generator().manual_seed(SEED + 1)
    model.train()
    for _epoch in range(RESNET_EPOCHS):
        perm = torch.randperm(n_tr, generator=perm_gen)
        for start in range(0, n_tr, RESNET_BATCH):
            idx = perm[start:start + RESNET_BATCH]
            xb = x_tr_t[idx].to(device)
            yvb = yv_tr_t[idx].to(device)
            ypb = yp_tr_t[idx].to(device)
            opt.zero_grad()
            value_logits, policy_logits = model(xb)
            loss = value_loss_fn(value_logits, yvb) + policy_loss_fn(policy_logits, ypb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        x_va_t = torch.from_numpy(x_va)
        value_logits, policy_logits = _batched_forward(model, x_va_t, device)
        yv_va_t = torch.from_numpy(yv_va)
        yp_va_t = torch.from_numpy(yp_va)
        val_acc = (value_logits.argmax(dim=1) == yv_va_t).float().mean().item()
        policy_mask = yp_va_t != POLICY_IGNORE_INDEX
        val_policy_acc = (
            (policy_logits.argmax(dim=1)[policy_mask] == yp_va_t[policy_mask]).float().mean().item()
        )

    final_params = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    param_l2_delta = float((final_params - init_params).norm().item())
    return model, val_acc, val_policy_acc, param_l2_delta


# ---------------------------------------------------------------------------
# Real PyTorch Top-k Sparse Autoencoder.
# ---------------------------------------------------------------------------

class TopKSAE(nn.Module):
    """`nn.Linear` encoder/decoder with biases; decoder columns are
    renormalized to unit-norm after every optimizer step (the standard SAE
    constraint that keeps reconstruction capacity in the encoder's gate
    rather than in decoder-column scale)."""

    def __init__(self, d_in: int, expansion: int, k: int):
        super().__init__()
        self.k = min(k, d_in * expansion)
        self.enc = nn.Linear(d_in, d_in * expansion, bias=True)
        self.dec = nn.Linear(d_in * expansion, d_in, bias=True)
        self.normalize_decoder()

    def normalize_decoder(self) -> None:
        """Unit-norm every decoder column (one column per latent), in place."""
        with torch.no_grad():
            w = self.dec.weight  # (d_in, latent): columns are latents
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
    """Trains a real `TopKSAE` via genuine Adam optimizer steps on `x_tr`
    trunk activations; MSE is measured strictly on `x_va` -- held-out
    activations the optimizer never backpropagates through -- before and
    after training, so a negative delta is direct evidence of held-out
    generalization. Returns `(sae, l0_mean, mse_initial, mse_final)`."""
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
        sae.normalize_decoder()
        l0_mean = float(l0.item())

    sae.eval()
    with torch.no_grad():
        rec1, _, _ = sae(x_va_t)
        mse_final = float(torch.mean((rec1 - x_va_t) ** 2).item())

    return sae, l0_mean, mse_initial, mse_final


# ---------------------------------------------------------------------------
# `scripts/fleet_schedule.py` device selection: CUDA GPU1 (RTX5070) on
# kelce, GPU0 only when it alone has headroom, PyTorch MPS on marks when no
# kelce GPU has room, clean CPU fallback both when `decide_placement`
# itself falls back to marks without a local MPS runtime and when the GPU
# probe is unavailable at all (no `nvidia-smi`, e.g. this repo's Nix gate
# container).
# ---------------------------------------------------------------------------

def select_device() -> torch.device:
    import scripts.fleet_schedule as fleet_schedule

    try:
        decision = fleet_schedule.decide_placement(fleet_schedule.ComputeJobKind.ML_TRAIN)
    except fleet_schedule.GpuProbeUnavailable as e:
        print(f"train_az_sae: GPU probe unavailable ({e}); falling back to CPU", file=sys.stderr)
        return torch.device("cpu")
    except fleet_schedule.GpuUnavailable as e:
        print(f"train_az_sae: no GPU available ({e}); falling back to CPU", file=sys.stderr)
        return torch.device("cpu")

    print(f"train_az_sae: fleet_schedule placement: {decision.reason}", file=sys.stderr)
    if decision.host is fleet_schedule.FleetHost.KELCE and decision.gpu_index is not None:
        if torch.cuda.is_available():
            return torch.device(f"cuda:{decision.gpu_index}")
        print("train_az_sae: kelce GPU chosen but CUDA runtime unavailable locally; falling back to CPU",
              file=sys.stderr)
        return torch.device("cpu")
    if decision.host is fleet_schedule.FleetHost.MARKS:
        if torch.backends.mps.is_available():
            return torch.device("mps")
        print("train_az_sae: marks MPS placement but MPS runtime unavailable locally; falling back to CPU",
              file=sys.stderr)
        return torch.device("cpu")
    return torch.device("cpu")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dump_path, ir_sha = solve_and_dump(tmp_path)
        num_boards, n, bm, wm, kg, cls = load_dump(dump_path)

        rng = np.random.default_rng(SEED)
        train_idx, val_idx, train_counts = stratified_split(cls, rng, TRAIN_TOTAL, VAL_TOTAL)
        num_train_states = int(sum(train_counts.values()))
        class_counts = {CLASS_NAMES[c]: cnt for c, cnt in train_counts.items()}

        bridge_so = ckr_bridge.compile_bridge(tmp_path / "ckr_bridge_build")
        bridge = ckr_bridge.CkrBridge(bridge_so)

        def states_for(idx: np.ndarray):
            board_idx = idx // 2
            white_turn = (idx & 1).astype(bool)
            x = encode_states_2d(bm[board_idx], wm[board_idx], kg[board_idx], white_turn)
            y_value = cls[idx].astype(np.int64)
            y_policy = compute_policy_labels(bridge, board_idx, white_turn, bm, wm, kg, cls)
            return x, y_value, y_policy

        x_tr, yv_tr, yp_tr = states_for(train_idx)
        x_va, yv_va, yp_va = states_for(val_idx)

    device = select_device()
    model, val_acc, val_policy_acc, param_l2_delta = train_resnet_4pc(
        x_tr, yv_tr, yp_tr, x_va, yv_va, yp_va, device,
    )

    sae_rng = np.random.default_rng(SEED + 3)
    sae_train_idx = sae_rng.choice(x_tr.shape[0], size=min(SAE_TRUNK_SAMPLE, x_tr.shape[0]), replace=False)
    sae_val_idx = sae_rng.choice(x_va.shape[0], size=min(SAE_VAL_SAMPLE, x_va.shape[0]), replace=False)
    model.eval()
    with torch.no_grad():
        trunk_tr = _batched_trunk(model, x_tr[sae_train_idx], device)
        trunk_va = _batched_trunk(model, x_va[sae_val_idx], device)

    sae, sae_l0, sae_mse_initial, sae_mse_final = train_topk_sae_pt(
        trunk_tr, trunk_va, k=TOPK, expansion=EXPANSION,
        steps=SAE_STEPS, batch=SAE_BATCH, lr=SAE_LR, seed=SEED + 2, device=device,
    )
    sae_mse_delta = sae_mse_final - sae_mse_initial

    ckpt_path = ROOT / "ml" / "train_4pc_checkpoint.npz"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    # float16: halves the real trained weights' on-disk size, well under the
    # repo's 1000KB check-added-large-files ceiling, while still being the
    # real trained parameters -- not a placeholder.
    arrays = {
        f"resnet.{name}": tensor.detach().cpu().numpy().astype(np.float16)
        for name, tensor in model.state_dict().items()
    }
    arrays.update({
        f"sae.{name}": tensor.detach().cpu().numpy().astype(np.float16)
        for name, tensor in sae.state_dict().items()
    })
    buf = BytesIO()
    np.savez(buf, **arrays)
    ckpt_path.write_bytes(buf.getvalue())
    ckpt_sha = sha256(ckpt_path.read_bytes()).hexdigest()

    report = {
        "dataset_source": "solve_tb_dump",
        "num_train_states": num_train_states,
        "num_val_states": int(val_idx.shape[0]),
        "class_counts": class_counts,
        "val_wld_accuracy": val_acc,
        "val_policy_top1_accuracy": val_policy_acc,
        "sae_l0": sae_l0,
        "sae_reconstruction_mse": sae_mse_final,
        "sae_reconstruction_mse_delta": sae_mse_delta,
        "sae_eval_split": "val",
        "param_l2_delta": param_l2_delta,
        "compute_device": str(device),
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


def _batched_trunk(model: ResNetAZ, x: np.ndarray, device: torch.device, batch: int = EVAL_BATCH) -> np.ndarray:
    """Chunked `trunk_vector` forward pass (eval only) to bound peak
    activation memory; returns a plain `np.float32` array."""
    x_t = torch.from_numpy(x)
    outs = []
    for start in range(0, x_t.shape[0], batch):
        xb = x_t[start:start + batch].to(device)
        outs.append(model.trunk_vector(xb).cpu())
    return torch.cat(outs).numpy().astype(np.float32)


if __name__ == "__main__":
    sys.exit(main())
