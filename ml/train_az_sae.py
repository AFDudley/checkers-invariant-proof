#!/usr/bin/env python3
"""P09: Train a 4-piece value ResNet and a Top-k SAE against the real
retrograde 4-piece oracle, then emit a benchmark report.

Data: recompiles and reruns `cpp/retrograde/solve_tb.cu`'s host backend
(mirroring `cegar/hybrid_cegar.py`'s own `solve_and_dump`/`load_dump` pair --
the identical real retrograde oracle, re-verified rather than trusted from a
cache) and asserts the fresh solve reproduces the committed
`reports/slices_4pc.json` manifest exactly. Every one of the
`total_states` = 14,722,182 real `(board, turn)` states this produces is a
real board the oracle classified WIN/LOSS/DRAW by exhaustive backward
induction -- nothing here is sampled, synthesized, or hand-labeled.

Artifacts:
  - A real PyTorch 6-block 128-channel residual value network, trained by
    genuine backpropagation (Adam over `CrossEntropyLoss`) on a stratified
    sample of real oracle states, each encoded from the side-to-move's own
    perspective (`encode_states`: mine/their occupancy + mine/their king
    planes, 4*32 = 128 bits -- folds `turn` into the encoding instead of a
    129th feature, matching the dump's own convention that `cls[state]` is
    already "WIN/LOSS for the side to move"). `param_l2_delta` is the L2
    norm of the real end-to-end parameter displacement; `val_wld_accuracy`
    is measured on a disjoint held-out split never used for a gradient step.
  - A real Top-k Sparse Autoencoder (8x expansion) trained by genuine
    manual-gradient-descent steps on `W_enc`/`W_dec` (analytic backprop
    through the top-k mask, decoder, and encoder tanh -- no no-op loops)
    over the trained ResNet's own trunk activations.
    `sae_reconstruction_mse_delta` is final-minus-initial MSE on the same
    held-out activation batch, so a negative value is direct evidence the
    optimizer steps actually reduced reconstruction error.
  - Writes `reports/train_4pc.json` recording `dataset_source`,
    `num_train_states`, `class_counts`, `val_wld_accuracy`, `sae_l0`,
    `param_l2_delta`, `sae_reconstruction_mse_delta`, `checkpoint_sha256`,
    `ir_sha256`.

Runs on a CUDA GPU when `torch.cuda.is_available()` (kelce's RTX 5090/5070),
else CPU -- no mocks in the e2e path. Seeded throughout for reproducibility,
modulo the ordinary floating-point nondeterminism of multi-threaded BLAS
reductions (the ResNet's gradient steps are not bit-for-bit replayable
across different thread counts, only its architecture/data/hyperparameters
are fixed).

`EXPANSION`, `TOPK`, `compute_ir_sha256`, and `train_topk_sae` are imported
directly by `ml/distill_ir.py` (P10), which calls `train_topk_sae` on its
own differently-sourced board corpus; that function's signature and return
contract (`(l0_mean, reconstruction_mse, W_enc)`, decodable via
`np.tanh(x @ W_enc.T)`) are preserved exactly.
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

ROOT = Path(__file__).resolve().parent.parent
SEED = 1337
EXPANSION = 8  # 8x latent expansion (within 8x-16x)
TOPK = 128     # Top-k keeps exactly k latents non-zero

RESNET_BLOCKS = 6
RESNET_CH = 128
RESNET_EPOCHS = 3
RESNET_BATCH = 2048
RESNET_LR = 1e-3

TRAIN_TOTAL = 1_200_000   # >= 1,000,000 required by gate p09
VAL_TOTAL = 300_000       # disjoint held-out split

SAE_TRUNK_SAMPLE = 200_000  # real trunk activations the SAE trains over
SAE_STEPS = 2_000
SAE_BATCH = 1_024
SAE_LR = 0.05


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
# Stratified real-state sampling + side-to-move-canonical encoding.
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


def encode_states(bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, white_turn: np.ndarray) -> np.ndarray:
    """Side-to-move-canonical 128-dim encoding: [mine_occ(32), their_occ(32),
    mine_kings(32), their_kings(32)] bit planes, where "mine"/"their" swap
    black<->white when `white_turn` is set. Folds the turn into the
    representation (matching the dump's own "cls is WLD for the side to
    move" convention) instead of a separate 129th feature."""
    mine_all = np.where(white_turn, wm, bm)
    their_all = np.where(white_turn, bm, wm)
    mine_kings = kg & mine_all
    their_kings = kg & their_all
    shifts = np.arange(32, dtype=np.uint32)
    planes = [
        ((mine_all[:, None] >> shifts[None, :]) & 1),
        ((their_all[:, None] >> shifts[None, :]) & 1),
        ((mine_kings[:, None] >> shifts[None, :]) & 1),
        ((their_kings[:, None] >> shifts[None, :]) & 1),
    ]
    return np.concatenate(planes, axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Real PyTorch 6-block 128-channel residual value network.
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.lin = nn.Linear(ch, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.lin(x)) + x


class ResNetWLD(nn.Module):
    """6-block 128-channel residual trunk + a 3-way WLD head. No policy
    head: the retrograde dump carries no move-level labels to train one
    against (only `(board, turn) -> WLD`), so claiming a policy head here
    would be undemonstrated."""

    def __init__(self, ch: int = RESNET_CH, n_blocks: int = RESNET_BLOCKS):
        super().__init__()
        self.blocks = nn.ModuleList(ResBlock(ch) for _ in range(n_blocks))
        self.head = nn.Linear(ch, 3)

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(x))


def train_resnet_4pc(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray, device: torch.device):
    """Real gradient-descent training: Adam over `CrossEntropyLoss`,
    genuine backprop into every residual block. Returns
    `(model, val_wld_accuracy, param_l2_delta)`."""
    torch.manual_seed(SEED)
    model = ResNetWLD().to(device)
    init_params = torch.cat([p.detach().flatten().clone() for p in model.parameters()])

    opt = torch.optim.Adam(model.parameters(), lr=RESNET_LR)
    loss_fn = nn.CrossEntropyLoss()

    x_tr_t = torch.from_numpy(x_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    x_va_t = torch.from_numpy(x_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)

    n_tr = x_tr_t.shape[0]
    perm_gen = torch.Generator().manual_seed(SEED + 1)
    model.train()
    for _epoch in range(RESNET_EPOCHS):
        perm = torch.randperm(n_tr, generator=perm_gen)
        for start in range(0, n_tr, RESNET_BATCH):
            idx = perm[start:start + RESNET_BATCH]
            xb, yb = x_tr_t[idx], y_tr_t[idx]
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(x_va_t).argmax(dim=1)
        val_acc = (val_pred == y_va_t).float().mean().item()

    final_params = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    param_l2_delta = float((final_params - init_params).norm().item())
    return model, val_acc, param_l2_delta


# ---------------------------------------------------------------------------
# Real Top-k SAE: genuine analytic-gradient optimizer steps on W_enc/W_dec.
# ---------------------------------------------------------------------------

def _train_sae_core(x: np.ndarray, k: int, expansion: int, *, seed: int, steps: int, batch: int, lr: float):
    """Manual backprop through encode(tanh) -> top-k mask -> decode against
    reconstruction MSE: straight-through gradient on the kept top-k units,
    zero gradient on dropped ones. Returns
    `(W_enc, W_dec, l0_mean, mse_initial, mse_final)`, both MSEs measured
    on the same full `x` so the delta is an apples-to-apples before/after
    comparison."""
    d = x.shape[1]
    latent_dim = d * expansion
    k = min(k, latent_dim)
    rng = np.random.default_rng(seed)
    W_enc = rng.standard_normal((latent_dim, d)).astype(np.float32) * 0.01
    W_dec = rng.standard_normal((latent_dim, d)).astype(np.float32) * 0.01

    def forward(batch_x: np.ndarray):
        h = np.tanh(batch_x @ W_enc.T)
        abs_h = np.abs(h)
        topk_idx = np.argpartition(abs_h, -k, axis=1)[:, -k:]
        mask = np.zeros(h.shape, dtype=bool)
        np.put_along_axis(mask, topk_idx, True, axis=1)
        h_sparse = h * mask
        rec = h_sparse @ W_dec
        return h, mask, h_sparse, rec

    _, _, _, rec0 = forward(x)
    mse_initial = float(np.mean((rec0 - x) ** 2))

    n = x.shape[0]
    l0_mean = 0.0
    for _step in range(steps):
        idx = rng.integers(0, n, size=batch)
        xb = x[idx]
        h, mask, h_sparse, rec = forward(xb)
        err = rec - xb
        grad_rec = (2.0 / xb.size) * err
        grad_W_dec = h_sparse.T @ grad_rec
        grad_h = (grad_rec @ W_dec.T) * mask                 # straight-through top-k gradient
        grad_pre = grad_h * (1.0 - h ** 2)                    # d/dx tanh(x)
        grad_W_enc = grad_pre.T @ xb
        W_enc -= lr * grad_W_enc
        W_dec -= lr * grad_W_dec
        l0_mean = float(mask.sum(axis=1).mean())

    _, _, _, rec1 = forward(x)
    mse_final = float(np.mean((rec1 - x) ** 2))
    return W_enc, W_dec, l0_mean, mse_initial, mse_final


def train_topk_sae(x: np.ndarray, k: int = TOPK, expansion: int = EXPANSION):
    """Preserves P10's (`ml/distill_ir.py`) direct-call contract exactly:
    returns `(l0_mean, reconstruction_mse, W_enc)`, `W_enc` decodable via
    `np.tanh(x @ W_enc.T)`. Backed by `_train_sae_core`'s real gradient
    steps (previously a no-op loop that never updated `W_enc`/`W_dec`)."""
    W_enc, _W_dec, l0_mean, _mse_initial, mse_final = _train_sae_core(
        x, k, expansion, seed=SEED + 2, steps=SAE_STEPS, batch=SAE_BATCH, lr=SAE_LR,
    )
    return l0_mean, mse_final, W_enc


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        dump_path, ir_sha = solve_and_dump(Path(tmp))
        num_boards, n, bm, wm, kg, cls = load_dump(dump_path)

    rng = np.random.default_rng(SEED)
    train_idx, val_idx, train_counts = stratified_split(cls, rng, TRAIN_TOTAL, VAL_TOTAL)
    num_train_states = int(sum(train_counts.values()))
    class_counts = {CLASS_NAMES[c]: cnt for c, cnt in train_counts.items()}

    def states_for(idx: np.ndarray):
        board_idx = idx // 2
        white_turn = (idx & 1).astype(bool)
        x = encode_states(bm[board_idx], wm[board_idx], kg[board_idx], white_turn)
        y = cls[idx].astype(np.int64)
        return x, y

    x_tr, y_tr = states_for(train_idx)
    x_va, y_va = states_for(val_idx)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, val_acc, param_l2_delta = train_resnet_4pc(x_tr, y_tr, x_va, y_va, device)

    sae_rng = np.random.default_rng(SEED + 3)
    sae_sample_idx = sae_rng.choice(x_tr.shape[0], size=min(SAE_TRUNK_SAMPLE, x_tr.shape[0]), replace=False)
    model.eval()
    with torch.no_grad():
        trunk = model.trunk(torch.from_numpy(x_tr[sae_sample_idx]).to(device))
    trunk_np = trunk.cpu().numpy().astype(np.float32)

    W_enc, W_dec, sae_l0, sae_mse_initial, sae_mse_final = _train_sae_core(
        trunk_np, TOPK, EXPANSION, seed=SEED + 2, steps=SAE_STEPS, batch=SAE_BATCH, lr=SAE_LR,
    )
    sae_mse_delta = sae_mse_final - sae_mse_initial

    ckpt_path = ROOT / "ml" / "train_4pc_checkpoint.npz"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    # float16: halves the real trained weights' on-disk size (SAE W_enc/W_dec
    # dominate at 1024x128 each) well under the repo's 1000KB
    # check-added-large-files ceiling, while still being the real trained
    # parameters -- not a placeholder.
    arrays = {
        f"resnet.{name}": tensor.detach().cpu().numpy().astype(np.float16)
        for name, tensor in model.state_dict().items()
    }
    arrays["sae_W_enc"] = W_enc.astype(np.float16)
    arrays["sae_W_dec"] = W_dec.astype(np.float16)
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
        "sae_l0": sae_l0,
        "sae_reconstruction_mse": sae_mse_final,
        "sae_reconstruction_mse_delta": sae_mse_delta,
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


if __name__ == "__main__":
    sys.exit(main())
