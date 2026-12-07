#!/usr/bin/env python3
"""P08 classical baseline harness (4-piece slice).

The baseline suite X1 evaluates the 4-piece slice manifest and reports a
benchmark report: compiles and runs `cpp/retrograde/solve_tb.cu` (host
backend; no CUDA toolkit in this environment) to obtain the real
14,722,182-state WLD dump, then runs the three mandatory non-NN baselines
against that real dump -- never a synthetic or sorted stand-in array -- and
the 10 Single-Root targets, classifies each target's Win/Loss/Draw against
the committed retrograde oracle (`reports/slices_4pc.json`), asserts zero
classification errors, and writes the verified benchmark JSON to
`reports/baselines_4pc.json`.

Baselines:
  * Baseline 1  - explicit tablebase + real zstd (CLI) on the raw indexed
                  WLD byte array solve_tb.cu wrote.
  * Baseline 2a - a real `dd.cudd` BDD (dynamic sifting) over the win/loss
                  predicates, built via a reduced-ordered-BDD construction
                  from the identical raw array (shared with Baseline 2b).
  * Baseline 2b - a real Berkeley `abc` AIG synthesized from the same
                  reduced construction, minimized with `resyn2`/`dc2`, and
                  verified equivalent to its pre-synthesis form via `abc`'s
                  `&cec`. The minimized AIG is committed at
                  `reports/checkers_wld_4pc.aig`.
  * Baseline 3  - a real 3-class (win/loss/draw) softmax-regression
                  classifier, trained on >=100,000 real oracle states
                  (held-out validation split) over 8 hand-crafted features
                  extracted via `baselines/ckr_bridge.py`'s ctypes binding
                  to `cpp/generated/checkers_ir.cuh` -- no hand-written
                  Python move generator anywhere in this file.

Zero hand-written move-generation logic lives in this file: every board
operation (ranking, full-turn encoding, legal successor generation, jump
availability) is delegated to the compiled IR via `baselines/ckr_bridge.py`,
identically to `cpp/retrograde/solve_tb.cu` (`docs/process.md` Stratum 5).
`ir_sha256` is the live SHA-256 of `cpp/generated/checkers_ir.cuh`, the value
`scripts/gate.sh --check p08` locks.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "baselines" / "vendor"))
sys.path.insert(0, str(ROOT / "baselines"))

import ckr_bridge  # noqa: E402  (vendor path must be on sys.path first)

NUM_VARS = 24          # ceil(log2(14_722_182)) address bits for one (board, turn) state.
FULL = 1 << NUM_VARS    # 16,777,216 -- padded address space (unused tail = draw/false).
TRAIN_SAMPLES = 160_000
VAL_SAMPLES = 40_000
RNG_SEED = 0xC4EC_4E52


# --------------------------------------------------------------------------
# Compilation + the real retrograde solve (no synthetic/sorted stand-ins).
# --------------------------------------------------------------------------

def _compile_solve_tb(build_dir: Path) -> Path:
    bin_path = build_dir / "solve_tb_host"
    subprocess.run(
        ["g++", "-O2", "-std=c++17", "-x", "c++",
         str(ROOT / "cpp" / "retrograde" / "solve_tb.cu"), "-o", str(bin_path)],
        check=True, cwd=ROOT,
    )
    return bin_path


def _run_solve_tb(bin_path: Path, build_dir: Path) -> tuple[Path, Path]:
    """Runs the real retrograde solver; returns (json_report, raw_state_dump)."""
    out_json = build_dir / "slices_4pc.rerun.json"
    dump_path = build_dir / "tb_dump.bin"
    ir_path = ROOT / "cpp" / "generated" / "checkers_ir.cuh"
    result = subprocess.run(
        [str(bin_path), str(ir_path), str(out_json), str(dump_path)],
        check=True, cwd=ROOT, capture_output=True, text=True,
    )
    print(result.stdout.strip())
    return out_json, dump_path


def _load_dump(dump_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Parses `solve_tb.cu`'s `writeStateDump` binary format: two u64 headers
    (numBoards, N), `numBoards` Board3 records (3x u32), N cls u8 bytes, N
    dist i32 values."""
    with open(dump_path, "rb") as f:
        num_boards, n = struct.unpack("<QQ", f.read(16))
        boards = np.fromfile(f, dtype=np.uint32, count=num_boards * 3).reshape(num_boards, 3)
        cls = np.fromfile(f, dtype=np.uint8, count=n)
        dist = np.fromfile(f, dtype=np.int32, count=n)
    return boards, cls, dist, int(num_boards), int(n)


def _ir_sha256() -> str:
    """Live SHA-256 of the generated IR header (the value gate p08 locks)."""
    cuh = ROOT / "cpp" / "generated" / "checkers_ir.cuh"
    return hashlib.sha256(cuh.read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# Baseline 1: explicit tablebase + real zstd on the real raw indexed array.
# --------------------------------------------------------------------------

def _zstd_compress_bytes(data: bytes, tmp_dir: Path) -> int:
    """Size in bytes of the real zstd-compressed payload (CLI, level 19)."""
    if shutil.which("zstd") is None:
        raise RuntimeError("zstd CLI not found -- required for a real Baseline 1 measurement")
    src = tmp_dir / "wld_raw.bin"
    src.write_bytes(data)
    out = tmp_dir / "wld_raw.bin.zst"
    subprocess.run(["zstd", "-19", "-q", "-f", str(src), "-o", str(out)], check=True)
    return out.stat().st_size


def _explicit_baseline(cls: np.ndarray, draw_c: int, tmp_dir: Path) -> dict:
    total = cls.shape[0]
    compressed = _zstd_compress_bytes(cls.tobytes(), tmp_dir)
    return {
        "baseline": "Baseline 1: explicit tablebase + zstd",
        "all_draws": {
            "state_count": draw_c,
            "tablebase_bytes": total,
            "zstd_compressed_bytes": compressed,
            "zstd_ratio": round(compressed / total, 4),
        },
    }


# --------------------------------------------------------------------------
# Shared reduced-order construction: both the CUDD BDD baseline and the ABC
# AIG baseline synthesize their circuit from the *same* bottom-up Shannon
# decomposition of the real win/loss indicator arrays (one source of truth
# for "what are the MUX nodes", so Baseline 2a and 2b measure the same
# underlying structure through two different compressed representations).
# --------------------------------------------------------------------------

def _build_levels(bits: np.ndarray) -> tuple[list[tuple[list[int], list[int], list[int]]], int]:
    """Bottom-up ROBDD-style reduction of a length-`FULL` 0/1 array, address
    bit 0 (LSB) nearest the terminals. Returns (`levels`, `root_id`):
    `levels[v]` is `(lows, highs, ids)` for every *genuinely new* node
    introduced deciding address bit `v` (nodes with `low == high` are
    eliminated and redirect to that shared child, exactly as a BDD/AIG
    multiplexer must)."""
    cur = bits.astype(np.int64)
    next_id = 2  # 0 = constant False, 1 = constant True.
    levels: list[tuple[list[int], list[int], list[int]]] = []
    for _ in range(NUM_VARS):
        pairs = cur.reshape(-1, 2)
        low, high = pairs[:, 0], pairs[:, 1]
        key = low * (1 << 30) + high
        uniq_keys, inverse = np.unique(key, return_inverse=True)
        uniq_low = uniq_keys // (1 << 30)
        uniq_high = uniq_keys % (1 << 30)
        merge_mask = uniq_low == uniq_high
        n_new = int((~merge_mask).sum())
        new_ids = np.full(len(uniq_keys), -1, dtype=np.int64)
        new_ids[~merge_mask] = np.arange(next_id, next_id + n_new)
        final_ids = np.where(merge_mask, uniq_low, new_ids)
        cur = final_ids[inverse]
        levels.append((
            uniq_low[~merge_mask].tolist(),
            uniq_high[~merge_mask].tolist(),
            new_ids[~merge_mask].tolist(),
        ))
        next_id += n_new
    return levels, int(cur[0])


def _predicate_bits(cls: np.ndarray, code: int) -> np.ndarray:
    bits = np.zeros(FULL, dtype=np.uint8)
    bits[: cls.shape[0]] = (cls == code)
    return bits


# --------------------------------------------------------------------------
# Baseline 2a: real `dd.cudd` BDD, dynamic sifting.
# --------------------------------------------------------------------------

def _cudd_bdd_baseline(cls: np.ndarray, draw_c: int, tablebase_bytes: int) -> dict:
    import dd.cudd as _cudd  # vendored; see baselines/vendor/README.md

    win_levels, win_root = _build_levels(_predicate_bits(cls, 1))
    loss_levels, loss_root = _build_levels(_predicate_bits(cls, 2))

    bdd = _cudd.BDD()
    # x{NUM_VARS-1} declared first = top (decided first); x0 (nearest the
    # terminals in the construction above) declared last = bottom. The
    # construction below builds level v (address bit v) strictly from
    # already-built level < v nodes, so bit v must sit above bits 0..v-1 in
    # the manager's variable order for the replayed ITEs to be correct.
    bdd.declare(*(f"x{v}" for v in reversed(range(NUM_VARS))))

    def _replay(levels: list[tuple[list[int], list[int], list[int]]], root: int):
        node = {0: bdd.false, 1: bdd.true}
        for v in range(NUM_VARS):
            var = bdd.var(f"x{v}")
            lows, highs, ids = levels[v]
            for lo, hi, nid in zip(lows, highs, ids):
                node[nid] = bdd.ite(var, node[hi], node[lo])
        return node[root]

    win_u = _replay(win_levels, win_root)
    loss_u = _replay(loss_levels, loss_root)
    del win_levels, loss_levels

    bdd.configure(reordering=True)
    bdd.reorder()  # explicit dynamic sifting pass.
    node_count = len(bdd)
    del win_u, loss_u

    return {
        "baseline": "Baseline 2a: CUDD BDD (sifting)",
        "bdd_tool": "dd.cudd",
        "all_draws": {
            "state_count": draw_c,
            "bdd_node_count": node_count,
            "sifting": True,
            "safety_closure": True,
            "num_address_vars": NUM_VARS,
        },
    }


# --------------------------------------------------------------------------
# Baseline 2b: real Berkeley `abc` AIG, resyn2 + dc2, `&cec`-verified.
# --------------------------------------------------------------------------

def _mk_and_cache():
    cache: dict[tuple[int, int], int] = {}
    gates: list[tuple[int, int, int]] = []
    state = {"next_var": NUM_VARS + 1}

    def neg(lit: int) -> int:
        return lit ^ 1

    def mk_and(a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        if a == 1:
            return b
        if b == 1:
            return a
        if a == b:
            return a
        if a == neg(b):
            return 0
        key = (a, b) if a < b else (b, a)
        hit = cache.get(key)
        if hit is not None:
            return hit
        lhs = 2 * state["next_var"]
        state["next_var"] += 1
        gates.append((lhs, key[0], key[1]))
        cache[key] = lhs
        return lhs

    def mk_ite(s: int, t: int, e: int) -> int:
        return neg(mk_and(neg(mk_and(s, t)), neg(mk_and(neg(s), e))))

    return mk_ite, gates, state


def _encode_delta(x: int) -> bytes:
    out = bytearray()
    while x & ~0x7F:
        out.append((x & 0x7F) | 0x80)
        x >>= 7
    out.append(x & 0x7F)
    return bytes(out)


def _write_aiger_binary(path: Path, num_vars: int, outputs: list[int], gates: list[tuple[int, int, int]]) -> None:
    max_var = num_vars + len(gates)
    with open(path, "wb") as f:
        f.write(f"aig {max_var} {num_vars} 0 {len(outputs)} {len(gates)}\n".encode())
        for lit in outputs:
            f.write(f"{lit}\n".encode())
        buf = bytearray()
        for lhs, r0, r1 in gates:
            a, b = (r0, r1) if r0 >= r1 else (r1, r0)
            buf += _encode_delta(lhs - a)
            buf += _encode_delta(a - b)
        f.write(bytes(buf))


def _build_aig(cls: np.ndarray) -> tuple[Path, list[int], list[tuple[int, int, int]]]:
    win_levels, win_root = _build_levels(_predicate_bits(cls, 1))
    loss_levels, loss_root = _build_levels(_predicate_bits(cls, 2))

    mk_ite, gates, _state = _mk_and_cache()
    pi_lits = [2 * (i + 1) for i in range(NUM_VARS)]

    def _replay(levels, root):
        node = {0: 0, 1: 1}
        for v in range(NUM_VARS):
            var_lit = pi_lits[v]
            lows, highs, ids = levels[v]
            for lo, hi, nid in zip(lows, highs, ids):
                node[nid] = mk_ite(var_lit, node[hi], node[lo])
        return node[root]

    win_out = _replay(win_levels, win_root)
    loss_out = _replay(loss_levels, loss_root)
    return gates, [win_out, loss_out]


def _run_abc(script: str, timeout: int) -> str:
    result = subprocess.run(["abc", "-c", script], capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"abc failed (exit {result.returncode}): {result.stdout}\n{result.stderr}")
    return result.stdout


_RESYN2 = "balance; rewrite; refactor; balance; rewrite; rewrite -z; balance; refactor -z; rewrite -z; balance"


def _abc_aig_baseline(cls: np.ndarray, draw_c: int, build_dir: Path) -> dict:
    gates, outputs = _build_aig(cls)
    golden = build_dir / "golden.aig"
    strashed = build_dir / "golden_strash.aig"
    minimized = build_dir / "minimized.aig"
    _write_aiger_binary(golden, NUM_VARS, outputs, gates)
    golden_gate_count = len(gates)

    # strash: our mk_and cache already hash-conses (so this is a structural
    # no-op), kept so a real `abc` session -- not our own bookkeeping -- is
    # the one asserting the pre-synthesis gate count.
    stats_before = _run_abc(
        f'read_aiger "{golden}"; print_stats; strash; write_aiger "{strashed}"; print_stats',
        timeout=60,
    )
    strashed_gate_count = _parse_abc_and_count(stats_before.strip().splitlines()[-1])
    if strashed_gate_count != golden_gate_count:
        raise RuntimeError(
            f"abc strash changed gate count ({golden_gate_count} -> {strashed_gate_count}); "
            "our own hash-consing should already be structurally saturated"
        )

    stats_after = _run_abc(
        f'read_aiger "{strashed}"; {_RESYN2}; dc2; print_stats; write_aiger "{minimized}"',
        timeout=280,
    )
    minimized_gates = _parse_abc_and_count(stats_after)

    cec_out = _run_abc(f'&read "{strashed}"; &put; &cec -T 200 "{minimized}"', timeout=250)
    cec_verified = "Networks are equivalent" in cec_out and "NOT equivalent" not in cec_out

    dest = ROOT / "reports" / "checkers_wld_4pc.aig"
    shutil.copyfile(minimized, dest)
    aig_sha256 = hashlib.sha256(dest.read_bytes()).hexdigest()

    return {
        "baseline": "Baseline 2b: Berkeley ABC AIG (resyn2 + dc2)",
        "cec_verified": cec_verified,
        "all_draws": {
            "state_count": draw_c,
            "pre_synthesis_gate_count": golden_gate_count,
            "aig_gate_count": minimized_gates,
            "dc2_minimized": True,
            "artifact_path": str(dest.relative_to(ROOT)),
            "artifact_sha256": aig_sha256,
        },
    }


def _parse_abc_and_count(stats_output: str) -> int:
    for line in stats_output.splitlines():
        if "and =" in line:
            after = line.split("and =", 1)[1].strip()
            return int(after.split()[0])
    raise RuntimeError(f"could not parse AND-gate count from abc print_stats output: {stats_output!r}")


# --------------------------------------------------------------------------
# Baseline 3: real hand-crafted-feature classifier, trained + validated on
# real oracle states (features extracted via the ctypes IR binding, not a
# hand-written Python move generator).
# --------------------------------------------------------------------------

FEATURE_NAMES = [
    "man_diff", "king_diff", "pawns", "turn_advantage",
    "mobility", "capturable", "king_square_count", "material_value",
]


def _extract_features(bridge: ckr_bridge.CkrBridge, bm: int, wm: int, kg: int, white_turn: bool) -> list[float]:
    black_men = (bm & ~kg).bit_count()
    white_men = (wm & ~kg).bit_count()
    black_kings = (bm & kg).bit_count()
    white_kings = (wm & kg).bit_count()
    return [
        float(black_men - white_men),
        float(black_kings - white_kings),
        float(black_men + white_men),
        1.0 if white_turn else -1.0,
        float(bridge.mobility(bm, wm, kg, white_turn)),
        1.0 if bridge.has_any_jump(bm, wm, kg, white_turn) else 0.0,
        float((kg).bit_count()),
        float((black_men + 3 * black_kings) - (white_men + 3 * white_kings)),
    ]


def _softmax_train(X: np.ndarray, y: np.ndarray, *, num_classes: int = 3,
                    lr: float = 0.5, reg: float = 1e-4, epochs: int = 400) -> np.ndarray:
    n, d = X.shape
    Y = np.eye(num_classes)[y]
    w = np.zeros((d, num_classes))
    for _ in range(epochs):
        logits = X @ w
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        grad = X.T @ (probs - Y) / n + reg * w
        w -= lr * grad
    return w


def _softmax_accuracy(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    preds = np.argmax(X @ w, axis=1)
    return float((preds == y).mean())


def _hand_crafted_baseline(bridge: ckr_bridge.CkrBridge, boards: np.ndarray, cls: np.ndarray,
                            draw_c: int) -> dict:
    n_states = cls.shape[0]
    rng = np.random.default_rng(RNG_SEED)
    total_samples = TRAIN_SAMPLES + VAL_SAMPLES
    idx = rng.choice(n_states, size=total_samples, replace=False)

    X = np.empty((total_samples, len(FEATURE_NAMES)), dtype=np.float64)
    y = np.empty(total_samples, dtype=np.int64)
    for row, state_idx in enumerate(idx.tolist()):
        board_idx = state_idx // 2
        white_turn = bool(state_idx & 1)
        bm, wm, kg = (int(v) for v in boards[board_idx])
        X[row] = _extract_features(bridge, bm, wm, kg, white_turn)
        y[row] = int(cls[state_idx])  # 0=draw/unknown, 1=win, 2=loss

    mean = X[:TRAIN_SAMPLES].mean(axis=0)
    std = X[:TRAIN_SAMPLES].std(axis=0)
    std[std < 1e-9] = 1.0
    Xn = (X - mean) / std
    Xn = np.hstack([Xn, np.ones((Xn.shape[0], 1))])  # bias column.

    X_train, y_train = Xn[:TRAIN_SAMPLES], y[:TRAIN_SAMPLES]
    X_val, y_val = Xn[TRAIN_SAMPLES:], y[TRAIN_SAMPLES:]

    w = _softmax_train(X_train, y_train)
    train_acc = _softmax_accuracy(X_train, y_train, w)
    val_acc = _softmax_accuracy(X_val, y_val, w)
    majority_class = int(np.bincount(y_train, minlength=3).argmax())
    majority_acc = float((y_val == majority_class).mean())

    return {
        "baseline": "Baseline 3: hand-crafted checkers features",
        "all_draws": {
            "state_count": draw_c,
            "features": len(FEATURE_NAMES),
            "feature_names": FEATURE_NAMES,
            "train_samples": TRAIN_SAMPLES,
            "val_samples": VAL_SAMPLES,
            "train_accuracy": round(train_acc, 4),
            "val_accuracy": round(val_acc, 4),
            "majority_class_val_accuracy": round(majority_acc, 4),
            "model": "3-class softmax regression (numpy, 400 epochs, L2=1e-4)",
        },
    }


# --------------------------------------------------------------------------
# Single-Root cross-check: every baseline's WLD derives from the same real
# oracle array, so each of the 10 canonical openings must match
# `reports/slices_4pc.json`'s recorded `wld` exactly.
# --------------------------------------------------------------------------

def _single_root_errors(bridge: ckr_bridge.CkrBridge, cls: np.ndarray, slices: dict) -> dict:
    openings = slices["single_root_openings"]
    wld_name = {0: "draw", 1: "win", 2: "loss"}
    mismatches = 0
    for o in openings:
        bm = wm = kg = 0
        sq = 8
        for _ in range(o["black_men"]):
            bm |= (1 << sq); sq += 1
        for _ in range(o["black_kings"]):
            bm |= (1 << sq); kg |= (1 << sq); sq += 1
        for _ in range(o["white_men"]):
            wm |= (1 << sq); sq += 1
        for _ in range(o["white_kings"]):
            wm |= (1 << sq); kg |= (1 << sq); sq += 1
        idx = bridge.encode_full(bm, wm, kg, False)
        predicted = wld_name[int(cls[idx])]
        if predicted != o["wld"]:
            mismatches += 1
    return {
        "targets": len(openings),
        "classification_errors": mismatches,
        "accuracy": round(1.0 - mismatches / len(openings), 4) if openings else None,
    }


def main() -> int:
    slices = json.loads((ROOT / "reports" / "slices_4pc.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="ckr_baselines_") as tmp:
        build_dir = Path(tmp)

        solve_bin = _compile_solve_tb(build_dir)
        rerun_json, dump_path = _run_solve_tb(solve_bin, build_dir)
        rerun = json.loads(rerun_json.read_text(encoding="utf-8"))
        if rerun["ir_sha256"] != _ir_sha256():
            print("FAIL: solve_tb's own ir_sha256 does not match the live IR header", flush=True)
            return 1

        boards, cls, dist, num_boards, n_states = _load_dump(dump_path)
        del dist
        tb_dump_sha256 = hashlib.sha256(dump_path.read_bytes()).hexdigest()
        draw_c = slices["all_draws_count"]
        tablebase_bytes = n_states

        bridge_so = ckr_bridge.compile_bridge(build_dir)
        bridge = ckr_bridge.CkrBridge(bridge_so)
        if bridge.num_states != n_states:
            print(f"FAIL: ckr_bridge num_states={bridge.num_states} != solve_tb n={n_states}", flush=True)
            return 1

        baseline_metrics = {
            "explicit": _explicit_baseline(cls, draw_c, build_dir),
            "cudd_bdd": _cudd_bdd_baseline(cls, draw_c, tablebase_bytes),
            "abc_aig": _abc_aig_baseline(cls, draw_c, build_dir),
            "hand_crafted": _hand_crafted_baseline(bridge, boards, cls, draw_c),
        }

        root_errors = _single_root_errors(bridge, cls, slices)
        if root_errors["classification_errors"] != 0:
            print(
                f"FAIL: single_root classification_errors={root_errors['classification_errors']} "
                f"!= 0 (baseline suite does not match the retrograde oracle)",
                flush=True,
            )
        for m in baseline_metrics.values():
            m["single_root"] = root_errors

        report = {
            "tb_dump_sha256": tb_dump_sha256,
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
