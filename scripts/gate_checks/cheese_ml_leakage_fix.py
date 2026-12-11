"""`--check cheese-ml-leakage-fix` acceptance oracle (chk-043).

Dynamically dispatched by `scripts/gate.sh` (`scripts/gate_checks/CLAUDE.md`):
proves `ml/train_az_sae.py`'s 180-degree twin-leakage and metric-defect fixes
actually hold, surfaced as `twin_disjoint_split_verified` and
`true_sae_metrics_verified`.

The gate's own Nix Python environment (`nix/gate.nix`'s `pythonEnv`: pyyaml,
zstandard, numpy -- confirmed by `cpp`/`gcc` being present but `torch` never
installed, since nothing in `gate.sh` has ever executed `train_az_sae.py`
before this check) has NO PyTorch. So this module splits verification by what
is actually executable there, never faking either half:

1. `twin_disjoint_split_verified`: REAL execution. `_bitrev32`,
   `build_twin_board_index`, `rot180_swap_state`, `stratified_split`,
   `solve_and_dump`, and `load_dump` are pure NumPy/stdlib -- zero torch
   dependency -- so this module AST-extracts those exact, real,
   currently-committed function bodies out of `ml/train_az_sae.py` (never a
   second hand-copied re-implementation that could drift) and executes them
   against a REAL `solve_tb` dump. Verifies (a) the fixed split has ZERO
   state/twin pairs split across train/val, and (b) a naive (twin-unaware)
   baseline split over the SAME real data DOES leak twins across the
   boundary -- proving real 180-degree twins exist in this dataset and the
   fix is not vacuously passing on data that never exercised the bug.
2. `true_sae_metrics_verified`: the true-active-L0/full-val-FVE/tactical-
   policy/post-serialization-eval/`--raw-occupancy` fixes all require a real
   PyTorch forward pass to observe numerically, which this environment
   cannot run. Verified instead the same way `check_hyp_model`/
   `check_recurrent_sae` already verify this exact file's shape: source-level
   proof that the defect patterns are gone and the fix patterns are present,
   with `ctx.run_against_fixture` proving the check actually discriminates
   (a deliberately-cheesed fixture carrying every original defect must be
   REJECTED, not just "the real file happens to pass").
"""

from __future__ import annotations

import ast
import re
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

REQUIRED_PURE_FUNCS = (
    "_bitrev32", "build_twin_board_index", "rot180_swap_state",
    "stratified_split", "solve_and_dump", "load_dump",
)


def _extract_pure_numpy_api(src_path: Path) -> dict:
    """AST-extracts `REQUIRED_PURE_FUNCS` (+ the `CLS_DRAW, CLS_WIN,
    CLS_LOSS = ...` tuple assignment they close over) out of the REAL,
    current `ml/train_az_sae.py` and executes just those nodes in an
    isolated namespace -- the literal committed function bodies, never a
    drifting hand-copy -- so this module never needs to `import torch` to
    exercise them."""
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    nodes = []
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in REQUIRED_PURE_FUNCS:
            nodes.append(node)
            found.add(node.name)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple):
            if any(isinstance(e, ast.Name) and e.id in ("CLS_DRAW", "CLS_WIN", "CLS_LOSS")
                   for e in node.targets[0].elts):
                nodes.append(node)
    missing = set(REQUIRED_PURE_FUNCS) - found
    if missing:
        raise RuntimeError(f"ml/train_az_sae.py missing required pure functions: {sorted(missing)}")
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {"np": np, "json": __import__("json"), "subprocess": subprocess, "struct": struct,
          "Path": Path, "ROOT": src_path.resolve().parent.parent}
    exec(compile(module, str(src_path), "exec"), ns)  # noqa: S102 -- real-source AST exec, see module docstring
    return ns


def _naive_split(cls_full: np.ndarray, rng: np.random.Generator, train_total: int, val_total: int):
    """The ORIGINAL (pre-fix) twin-unaware algorithm, kept here ONLY as a
    negative control proving real 180-degree twins exist in the dataset --
    never used as, or compared against, a second copy of the FIXED
    `stratified_split` under test."""
    n = cls_full.shape[0]
    train_parts, val_parts = [], []
    for c in (0, 1, 2):
        pop = np.flatnonzero(cls_full == c)
        want_train = int(round(train_total * pop.size / n))
        want_val = int(round(val_total * pop.size / n))
        chosen = rng.choice(pop, size=want_train + want_val, replace=False)
        train_parts.append(chosen[:want_train])
        val_parts.append(chosen[want_train:])
    return np.concatenate(train_parts), np.concatenate(val_parts)


def _check_twin_disjoint_split(ctx) -> bool:
    src_path = ctx.root / "ml" / "train_az_sae.py"
    try:
        ns = _extract_pure_numpy_api(src_path)
    except Exception as e:
        ctx.fail("ml_leakage_pure_api", f"could not extract pure-numpy API: {e}")
        return False
    ctx.pass_("ml_leakage_pure_api", f"{len(REQUIRED_PURE_FUNCS)} real functions AST-extracted + executed")

    with tempfile.TemporaryDirectory(prefix="cheese-ml-leakage-") as tmp:
        try:
            dump_path, _ir_sha = ns["solve_and_dump"](Path(tmp))
            _num_boards, n, bm, wm, kg, cls = ns["load_dump"](dump_path)
        except Exception as e:
            ctx.fail("ml_leakage_real_dump", f"solve_tb real dump failed: {e}")
            return False
    ctx.pass_("ml_leakage_real_dump", f"{n} real retrograde states")

    twin_board_idx = ns["build_twin_board_index"](bm, wm, kg)
    twin_state = ns["rot180_swap_state"](np.arange(n, dtype=np.int64), twin_board_idx)

    rng = np.random.default_rng(20261211)
    train_idx, val_idx, _counts = ns["stratified_split"](cls, twin_state, rng, 30_000, 6_000)
    fixed_leak = int(np.isin(twin_state[val_idx], train_idx).sum()) + int(np.isin(twin_state[train_idx], val_idx).sum())

    rng2 = np.random.default_rng(20261211)
    naive_train, naive_val = _naive_split(cls, rng2, 30_000, 6_000)
    naive_leak = int(np.isin(twin_state[naive_val], naive_train).sum())

    if fixed_leak != 0:
        ctx.fail("ml_leakage_zero_overlap", f"fixed stratified_split leaked {fixed_leak} twin pair(s) across train/val")
        return False
    ctx.pass_("ml_leakage_zero_overlap", "0 twin pairs split across train/val")

    if naive_leak <= 0:
        ctx.fail("ml_leakage_naive_control", "naive twin-unaware baseline leaked 0 twins on the SAME real data -- "
                                              "no twins were exercised, so the zero-overlap result above is vacuous")
        return False
    ctx.pass_("ml_leakage_naive_control", f"naive baseline leaked {naive_leak} twin pair(s) on identical real data")
    return True


# --- Static + fixture-rejection verification of the torch-only metric fixes
# (true active sae_l0, full-val FVE, tactical-only policy accuracy,
# post-serialization fp16 re-eval, --raw-occupancy) -- this gate environment
# has no PyTorch to execute them with, so verification mirrors the existing
# check_hyp_model/check_recurrent_sae convention: source-level proof the
# defect pattern is gone and the fix pattern is present, with
# ctx.run_against_fixture proving genuine discrimination.
def _static_problems(src_text: str) -> list[str]:
    problems = []

    if re.search(r"mask\.sum\(dim=-1\)\.mean\(\)", src_text):
        problems.append("InLayerTranscoder still hardcodes l0 = mask.sum(dim=-1).mean() (always == k)")
    if not re.search(r"h_sparse\s*>\s*0", src_text):
        problems.append("no true-active (nonzero sparse code) L0 computation found")

    if re.search(r"transcoder_eval_m?s?e?\(\s*\n?\s*torch\.from_numpy\(nf_va\[:40000\]", src_text):
        problems.append("SAE reconstruction/L0 still evaluated on a 40k-state val subsample")
    if not re.search(r"var_x|fraction of variance explained", src_text, re.I):
        problems.append("no normalized Fraction-of-Variance-Explained computation found")

    if not re.search(r"n_legal\w*\s*>\s*n_optimal", src_text):
        problems.append("no tactical-only (n_legal > n_optimal) policy-accuracy restriction found")

    write_m = re.search(r"ckpt_path\.write_bytes\(", src_text)
    reload_m = re.search(r"load_piece_hypergraph_checkpoint\(ckpt_path\)", src_text)
    if not (write_m and reload_m and write_m.start() < reload_m.start()):
        problems.append("metrics are not re-evaluated from the serialized checkpoint AFTER ckpt_path.write_bytes")

    if not re.search(r"--raw-occupancy", src_text):
        problems.append("no --raw-occupancy CLI option found")
    if not re.search(r"raw_occupancy\s*=\s*args\.raw_occupancy", src_text):
        problems.append("--raw-occupancy is not threaded into the encoding call")

    return problems


_CHEESED_FIXTURE = '''\
import argparse
def forward(self, x):
    h = torch.relu(self.enc(x))
    top = torch.topk(h, self.k, dim=-1)
    mask = torch.zeros_like(h).scatter_(-1, top.indices, 1.0)
    h_sparse = h * mask
    rec = self.dec(h_sparse)
    l0 = mask.sum(dim=-1).mean()
    return rec, h_sparse, l0

def transcoder_eval_mse(self, nf, nm, gf, ef):
    mse_initial, _l0 = model.transcoder_eval_mse(
        torch.from_numpy(nf_va[:40000]).to(device), torch.from_numpy(nm_va[:40000]).to(device),
    )
    return 0.0, 0.0

def quick_eval():
    pm = ypv.sum(dim=1) > 0
    pa_acc = (ypv[pm, pred[pm]] > 0).float().mean().item()

def main():
    val_acc = evaluate(model, nf_va)
    ckpt_path.write_bytes(ckpt_bytes_raw)
'''


def run(ctx) -> None:
    twin_disjoint_split_verified = _check_twin_disjoint_split(ctx)
    ctx.surfaced["twin_disjoint_split_verified"] = twin_disjoint_split_verified

    def check_fn(root: Path) -> None:
        text = (root / "ml" / "train_az_sae.py").read_text(encoding="utf-8")
        problems = _static_problems(text)
        if problems:
            ctx.fail("ml_leakage_sae_metrics_static", "; ".join(problems))
        else:
            ctx.pass_("ml_leakage_sae_metrics_static", "all 5 metric-defect fixes present")

    check_fn(ctx.root)
    real_ok = bool(ctx.checks.get("ml_leakage_sae_metrics_static", {}).get("ok"))

    def build_cheesed_fixture(tmp: Path) -> None:
        (tmp / "ml").mkdir(parents=True, exist_ok=True)
        (tmp / "ml" / "train_az_sae.py").write_text(_CHEESED_FIXTURE, encoding="utf-8")

    ctx.run_against_fixture("ml_leakage_sae_metrics", build_cheesed_fixture, check_fn)

    true_sae_metrics_verified = real_ok and bool(ctx.checks.get("gate_selfcheck_ml_leakage_sae_metrics", {}).get("ok"))
    ctx.surfaced["true_sae_metrics_verified"] = true_sae_metrics_verified
