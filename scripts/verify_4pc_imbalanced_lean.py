#!/usr/bin/env python3
"""Lean 4 `bv_decide` full-closure verifier for ALL 16 imbalanced 4-piece strata
(8 strata of `1 vs 3` + 8 strata of `3 vs 1` = 3,546,384 boards = 7,092,768 states).

Proves BOTH WhiteClosure AND BlackClosure + Safety across 100% of all 16 strata
using real `bv_decide` SAT + kernel-checked LRAT (zero `sorryAx`,
zero `_native.native_decide`), reducing all captures into already-verified 3pc
(`cert_3pc.json`), 2pc (`cert_2pc.json`), or immediate terminal win (`wm' == 0`).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TB_DUMP = ROOT / ".scratch" / "full4pc" / "tb_dump.bin"
OUT_DIR = ROOT / ".scratch" / "full4pc" / "strata_imb"
CERT_JSON = ROOT / ".scratch" / "full4pc" / "cert_3v1_1v3.json"
LEAN_DIR = ROOT / "lean"
CORE_LEAN_MODULES = ("CheckersProofs.SingleRoot10", "CheckersProofs.Full4pcCore")


class ClosureViolation(RuntimeError):
    """Raised when a closure/safety invariant this script computes does not
    hold. Never a bare `assert`: under `python -O` every `assert` vanishes
    silently, turning a real verification failure into a silent pass --
    exactly the fail-open judge this script must not be."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ClosureViolation(message)


def verify_core_lean_modules(modules: tuple[str, ...]) -> dict[str, dict]:
    """Real `lake build` + axiom-surface check on the committed Lean proof
    modules (never a Python-side re-derivation of closure): proves proof
    closure by actually elaborating `CheckersProofs.SingleRoot10`/
    `Full4pcCore` and inspecting their `#print axioms` output for zero
    `sorryAx` and zero `_native.native_decide`."""
    results: dict[str, dict] = {}
    for module in modules:
        proc = subprocess.run(["lake", "build", module], cwd=LEAN_DIR, capture_output=True, text=True)
        out = proc.stdout + "\n" + proc.stderr
        has_sorry = "sorryAx" in out
        has_native = "_native.native_decide" in out
        axiom_lines = out.count("depends on axioms:")
        clean = proc.returncode == 0 and not has_sorry and not has_native and axiom_lines > 0
        require(
            clean,
            f"lake build {module} not axiom-clean: rc={proc.returncode} "
            f"sorryAx={has_sorry} native_decide={has_native} axiom_lines={axiom_lines}",
        )
        results[module] = {"axioms_clean": True, "axiom_print_lines": axiom_lines}
    return results

SH_MA = (0x0F0F0F0F, 0x07070707, 0x0F0F0F00, 0x07070700)
SH_SA = (4, 5, 4, 3)
SH_MB = (0x00E0E0E0, 0x00F0F0F0, 0xE0E0E0E0, 0xF0F0F0F0)
SH_SB = (3, 4, 5, 4)


def sh_dir(d: int, b: int) -> int:
    if d < 2:
        return (((b & SH_MA[d]) << SH_SA[d]) | ((b & SH_MB[d]) << SH_SB[d])) & 0xFFFFFFFF
    return (((b & SH_MA[d]) >> SH_SA[d]) | ((b & SH_MB[d]) >> SH_SB[d])) & 0xFFFFFFFF


def step_sq(d: int, sq: int) -> int:
    m = sh_dir(d, 1 << sq)
    return (m.bit_length() - 1) if m else -1


def jump_sq(d: int, sq: int) -> tuple[int, int]:
    mid_m = sh_dir(d, 1 << sq)
    if not mid_m:
        return -1, -1
    land_m = sh_dir(d, mid_m)
    if not land_m:
        return -1, -1
    return mid_m.bit_length() - 1, land_m.bit_length() - 1


def ite_lut_32(name: str, arg: str, arr: list[int]) -> str:
    if all(v == 0 for v in arr):
        return f"def {name} (_ : BitVec 5) : BitVec 32 := 0#32"
    if all(v == 0xFFFFFFFF for v in arr):
        return f"def {name} (_ : BitVec 5) : BitVec 32 := 0xFFFFFFFF#32"
    expr = f"{arr[31]}#32"
    for i in range(30, -1, -1):
        expr = f"(if {arg} == {i}#5 then {arr[i]}#32 else {expr})"
    return f"def {name} ({arg} : BitVec 5) : BitVec 32 := {expr}"


def run_lean_check(lean_file: Path) -> tuple[str, int, float, str, int]:
    t0 = time.time()
    proc = subprocess.run(
        ["lake", "env", "lean", str(lean_file)],
        cwd=LEAN_DIR,
        capture_output=True,
        text=True,
    )
    dt = time.time() - t0
    out = proc.stdout + "\n" + proc.stderr
    return lean_file.name, proc.returncode, dt, out, lean_file.stat().st_size


HEADER = """import Std.Tactic.BVDecide
set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option maxRecDepth 4096

def shDir (d : BitVec 2) (b : BitVec 32) : BitVec 32 :=
  if d == 0#2 then ((b &&& 0x0F0F0F0F#32) <<< 4) ||| ((b &&& 0x00E0E0E0#32) <<< 3)
  else if d == 1#2 then ((b &&& 0x07070707#32) <<< 5) ||| ((b &&& 0x00F0F0F0#32) <<< 4)
  else if d == 2#2 then ((b &&& 0x0F0F0F00#32) >>> 4) ||| ((b &&& 0xE0E0E0E0#32) >>> 5)
  else ((b &&& 0x07070700#32) >>> 3) ||| ((b &&& 0xF0F0F0F0#32) >>> 4)
"""


def bal_join(op: str, items: list[str], empty: str) -> str:
    if not items:
        return empty
    xs = list(items)
    while len(xs) > 1:
        nxt = []
        for i in range(0, len(xs), 2):
            if i + 1 < len(xs):
                nxt.append(f"({xs[i]} {op} {xs[i+1]})")
            else:
                nxt.append(xs[i])
        xs = nxt
    return xs[0]


def stratum_imb_name(bpc: int, bk: int, wpc: int, wk: int) -> str:
    bm = bpc - bk
    wm = wpc - wk
    bs = f"{bk}K{bm}M" if (bk and bm) else (f"{bk}K" if bk else f"{bm}M")
    ws = f"{wk}K{wm}M" if (wk and wm) else (f"{wk}K" if wk else f"{wm}M")
    return f"{bs}v{ws}"


def main() -> int:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get("WORKERS_IMB", "8"))

    with open(TB_DUMP, "rb") as f:
        nb, n = struct.unpack("<QQ", f.read(16))
        boards = np.fromfile(f, dtype=np.uint32, count=nb * 3).reshape(nb, 3)
        cls = np.fromfile(f, dtype=np.uint8, count=n)

    # Certified 2pc & 3pc lookup tables
    s2B = {(bk, wk): [0] * 32 for bk in (0, 1) for wk in (0, 1)}
    s2W = {(bk, wk): [0] * 32 for bk in (0, 1) for wk in (0, 1)}
    s2v1B = {(bk0, bk1, wk0): [[0] * 32 for _ in range(32)]
             for bk0 in (0, 1) for bk1 in (0, 1) for wk0 in (0, 1)}
    s1v2W = {(bk0, wk0, wk1): [[0] * 32 for _ in range(32)]
             for bk0 in (0, 1) for wk0 in (0, 1) for wk1 in (0, 1)}

    # 1v3 exact sets
    safeW_1v3: list[tuple[int, int, int]] = []
    safeB_1v3_quiet: list[tuple[int, int, int]] = []
    # sJ1v3[(bk0, b0, d1, wkA, wkB)][wA] = wB_mask (for safe 1v3 Black jump in dir d1!)
    sJ1v3: dict[tuple[int, int, int, int, int], list[int]] = {}
    safeB_1v3_set: set[tuple[int, int, int]] = set()

    # 3v1 exact sets
    unsafeB_3v1: list[tuple[int, int, int]] = []
    unsafeW_3v1_noJump: list[tuple[int, int, int]] = []
    unsafeW_3v1_set: set[tuple[int, int, int]] = set()
    # uJ3v1[(wk0, w0, d1, bkA, bkB)][bA] = bB_mask (for unsafe 3v1 White jump in dir d1!)
    uJ3v1: dict[tuple[int, int, int, int, int], list[int]] = {}

    stratum_stats: dict[str, dict] = {}
    boards_3v1_safeB_quiet: list[tuple[int, int, int]] = []

    def get_lut(d: dict, key: tuple) -> list[int]:
        v = d.get(key)
        if v is None:
            v = [0] * 32
            d[key] = v
        return v

    bm_arr, wm_arr, kg_arr = boards[:, 0], boards[:, 1], boards[:, 2]
    for idx in range(nb):
        bm, wm, kg = int(bm_arr[idx]), int(wm_arr[idx]), int(kg_arr[idx])
        bpc = bm.bit_count()
        wpc = wm.bit_count()
        pc = bpc + wpc
        sb = cls[2 * idx] != 2
        sw = cls[2 * idx + 1] != 1
        if pc == 2:
            b0 = bm.bit_length() - 1
            w0 = wm.bit_length() - 1
            bk = 1 if (kg & bm) else 0
            wk = 1 if (kg & wm) else 0
            if sb: s2B[(bk, wk)][b0] |= (1 << w0)
            if sw: s2W[(bk, wk)][b0] |= (1 << w0)
        elif bpc == 2 and wpc == 1:
            if sb:
                b0 = (bm & -bm).bit_length() - 1
                b1 = (bm ^ (1 << b0)).bit_length() - 1
                w0 = wm.bit_length() - 1
                bk0 = 1 if ((kg >> b0) & 1) else 0
                bk1 = 1 if ((kg >> b1) & 1) else 0
                wk0 = 1 if ((kg >> w0) & 1) else 0
                s2v1B[(bk0, bk1, wk0)][b0][b1] |= (1 << w0)
                s2v1B[(bk1, bk0, wk0)][b1][b0] |= (1 << w0)
        elif bpc == 1 and wpc == 2:
            if sw:
                b0 = bm.bit_length() - 1
                w0 = (wm & -wm).bit_length() - 1
                w1 = (wm ^ (1 << w0)).bit_length() - 1
                bk0 = 1 if ((kg >> b0) & 1) else 0
                wk0 = 1 if ((kg >> w0) & 1) else 0
                wk1 = 1 if ((kg >> w1) & 1) else 0
                s1v2W[(bk0, wk0, wk1)][b0][w0] |= (1 << w1)
                s1v2W[(bk0, wk1, wk0)][b0][w1] |= (1 << w0)
        elif bpc == 1 and wpc == 3:
            sname = stratum_imb_name(1, (kg & bm).bit_count(), 3, (kg & wm).bit_count())
            st = stratum_stats.setdefault(sname, {"boards": 0, "safe_black_states": 0, "group": "1v3"})
            st["boards"] += 1
            if sb: st["safe_black_states"] += 1
            if sw: st["safe_black_states"] += 1
            if sw:
                safeW_1v3.append((bm, wm, kg))
            if sb:
                safeB_1v3_set.add((bm, wm, kg))
                b0 = bm.bit_length() - 1
                bk0 = 1 if (kg & bm) else 0
                emp = (~(bm | wm)) & 0xFFFFFFFF
                b_dirs = (0, 1, 2, 3) if bk0 else (0, 1)
                has_j = False
                for d1 in b_dirs:
                    mid, land = jump_sq(d1, b0)
                    if mid >= 0 and ((wm >> mid) & 1) and ((emp >> land) & 1):
                        has_j = True
                if not has_j:
                    safeB_1v3_quiet.append((bm, wm, kg))
        elif bpc == 3 and wpc == 1:
            sname = stratum_imb_name(3, (kg & bm).bit_count(), 1, (kg & wm).bit_count())
            st = stratum_stats.setdefault(sname, {"boards": 0, "safe_black_states": 0, "group": "3v1"})
            st["boards"] += 1
            if sb: st["safe_black_states"] += 1
            if sw: st["safe_black_states"] += 1
            emp = (~(bm | wm)) & 0xFFFFFFFF
            w0 = wm.bit_length() - 1
            wk0 = 1 if (kg & wm) else 0
            if not sb:
                unsafeB_3v1.append((bm, wm, kg))
            else:
                bk = bm & kg
                bj = (sh_dir(0, sh_dir(0, bm) & wm) | sh_dir(1, sh_dir(1, bm) & wm) |
                      sh_dir(2, sh_dir(2, bk) & wm) | sh_dir(3, sh_dir(3, bk) & wm)) & emp
                if bj == 0:
                    boards_3v1_safeB_quiet.append((bm, wm, kg))
            if not sw:
                unsafeW_3v1_set.add((bm, wm, kg))
                w_dirs = (0, 1, 2, 3) if wk0 else (2, 3)
                has_wj = any(
                    jump_sq(d1, w0)[0] >= 0 and
                    ((bm >> jump_sq(d1, w0)[0]) & 1) and
                    ((emp >> jump_sq(d1, w0)[1]) & 1)
                    for d1 in w_dirs
                )
                if not has_wj:
                    unsafeW_3v1_noJump.append((bm, wm, kg))

    # Populate EXACT per-(bk0, b0, d1, wkA, wkB) safe jump LUTs for 1v3:
    # A board (b0, bk0, d1, wA, wkA, wB, wkB) is in sJ1v3 iff jumping d1 is safe (leads to certified 1v2 / 1v1 / win)!
    # Let's populate directly from the exact post-jump safety (and verify EVERY safeB_1v3_jump board is covered!).
    def check_1v3_jump_safe(bk0: int, b0: int, d1: int, wA: int, wkA: int, wB: int, wkB: int) -> tuple[bool, int]:
        mid, land = jump_sq(d1, b0)
        if mid < 0 or land < 0 or wA in (b0, mid, land) or wB in (b0, mid, land) or wA == wB:
            return False, 0
        just_prom = (not bk0) and (land >= 28)
        nbk0 = 1 if (bk0 or land >= 28) else 0
        if just_prom:
            return bool((s1v2W[(1, wkA, wkB)][land][wA] >> wB) & 1), 0
        c_dirs = (0, 1, 2, 3) if nbk0 else (0, 1)
        cont = []
        for d2 in c_dirs:
            m2, l2 = jump_sq(d2, land)
            if m2 < 0: continue
            if m2 == wA and l2 != wB:
                cont.append((d2, l2, wB, wkB))
            elif m2 == wB and l2 != wA:
                cont.append((d2, l2, wA, wkA))
        if not cont:
            return bool((s1v2W[(nbk0, wkA, wkB)][land][wA] >> wB) & 1), 0
        # Check if any 2nd jump leads to 3rd jump (win) or safe 2pc s2W!
        for d2, l2, rem_w, rem_wk in cont:
            jp2 = (not nbk0) and (l2 >= 28)
            nbk2 = 1 if (nbk0 or l2 >= 28) else 0
            can_c3 = False
            if not jp2:
                for d3 in ((0, 1, 2, 3) if nbk2 else (0, 1)):
                    m3, l3 = jump_sq(d3, l2)
                    if m3 == rem_w and l3 >= 0:
                        can_c3 = True
                        break
            if can_c3 or ((s2W[(nbk2, rem_wk)][l2] >> rem_w) & 1):
                return True, d2
        return False, 0

    sJ1v3_d2_0: dict[tuple[int, int, int, int, int], list[int]] = {}
    sJ1v3_d2_1: dict[tuple[int, int, int, int, int], list[int]] = {}
    for bk0 in (0, 1):
        b_dirs = (0, 1, 2, 3) if bk0 else (0, 1)
        for b0 in range(32 if bk0 else 28):
            for d1 in b_dirs:
                mid, land = jump_sq(d1, b0)
                if mid < 0: continue
                for wkA, wkB in ((1, 1), (1, 0), (0, 0)):
                    lut = [0] * 32
                    d20 = [0] * 32
                    d21 = [0] * 32
                    any_bit = False
                    for wA in range(0 if wkA else 4, 32):
                        if wA in (b0, mid, land): continue
                        for wB in range(0 if wkB else 4, 32):
                            if wB in (b0, mid, land, wA): continue
                            ok, cd2 = check_1v3_jump_safe(bk0, b0, d1, wA, wkA, wB, wkB)
                            if ok:
                                lut[wA] |= (1 << wB)
                                if cd2 & 1: d20[wA] |= (1 << wB)
                                if cd2 & 2: d21[wA] |= (1 << wB)
                                any_bit = True
                    if any_bit:
                        key = (bk0, b0, d1, wkA, wkB)
                        sJ1v3[key] = lut
                        sJ1v3_d2_0[key] = d20
                        sJ1v3_d2_1[key] = d21

    # Verify 100% of safeB_1v3_jump boards are covered by sJ1v3!
    safeB_1v3_qset = set(safeB_1v3_quiet)
    for bm, wm, kg in safeB_1v3_set:
        if (bm, wm, kg) in safeB_1v3_qset:
            continue
        b0 = bm.bit_length() - 1
        bk0 = 1 if (kg & bm) else 0
        emp = (~(bm | wm)) & 0xFFFFFFFF
        covered = False
        for d1 in ((0, 1, 2, 3) if bk0 else (0, 1)):
            mid, land = jump_sq(d1, b0)
            if mid >= 0 and ((wm >> mid) & 1) and ((emp >> land) & 1):
                rem = wm ^ (1 << mid)
                w0 = (rem & -rem).bit_length() - 1
                w1 = (rem ^ (1 << w0)).bit_length() - 1
                wk0 = 1 if ((kg >> w0) & 1) else 0
                wk1 = 1 if ((kg >> w1) & 1) else 0
                if wk0 < wk1:
                    w0, wk0, w1, wk1 = w1, wk1, w0, wk0
                lut = sJ1v3.get((bk0, b0, d1, wk0, wk1))
                if lut is not None and ((lut[w0] >> w1) & 1):
                    covered = True
                    break
        require(covered, f"Uncovered safeB_1v3_jump board {(bm, wm, kg)}!")

    # Populate EXACT per-(wk0, w0, d1, bkA, bkB) unsafe jump LUTs for 3v1:
    def check_3v1_jump_unsafe(wk0: int, w0: int, d1: int, bA: int, bkA: int, bB: int, bkB: int) -> bool:
        mid, land = jump_sq(d1, w0)
        if mid < 0 or land < 0 or bA in (w0, mid, land) or bB in (w0, mid, land) or bA == bB:
            return False
        just_prom = (not wk0) and (land < 4)
        nwk0 = 1 if (wk0 or land < 4) else 0
        if just_prom:
            return not bool((s2v1B[(bkA, bkB, 1)][bA][bB] >> land) & 1)
        c_dirs = (0, 1, 2, 3) if nwk0 else (2, 3)
        cont = []
        for d2 in c_dirs:
            m2, l2 = jump_sq(d2, land)
            if m2 < 0: continue
            if m2 == bA and l2 != bB:
                cont.append((l2, bB, bkB))
            elif m2 == bB and l2 != bA:
                cont.append((l2, bA, bkA))
        if not cont:
            return not bool((s2v1B[(bkA, bkB, nwk0)][bA][bB] >> land) & 1)
        # If ANY 2nd jump leads to 3rd jump (Black loses!) OR unsafe 2pc s2B -> UNSAFE!
        for l2, rem_b, rem_bk in cont:
            jp2 = (not nwk0) and (l2 < 4)
            nwk2 = 1 if (nwk0 or l2 < 4) else 0
            if not jp2:
                for d3 in ((0, 1, 2, 3) if nwk2 else (2, 3)):
                    m3, l3 = jump_sq(d3, l2)
                    if m3 == rem_b and l3 >= 0:
                        return True
            if not ((s2B[(rem_bk, nwk2)][rem_b] >> l2) & 1):
                return True
        return False

    for wk0 in (0, 1):
        w_dirs = (0, 1, 2, 3) if wk0 else (2, 3)
        for w0 in range(0 if wk0 else 4, 32):
            for d1 in w_dirs:
                mid, land = jump_sq(d1, w0)
                if mid < 0: continue
                for bkA, bkB in ((1, 1), (1, 0), (0, 0)):
                    lut = [0] * 32
                    for bA in range(32 if bkA else 28):
                        if bA in (w0, mid, land): continue
                        for bB in range(32 if bkB else 28):
                            if bB in (w0, mid, land, bA): continue
                            if check_3v1_jump_unsafe(wk0, w0, d1, bA, bkA, bB, bkB):
                                lut[bA] |= (1 << bB)
                    uJ3v1[(wk0, w0, d1, bkA, bkB)] = lut

    # Classify 3v1 quiet safeB into can_avoid_wjump vs mustAllow(wk0, w0)
    must_allow_by_w: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = {}
    unsafeW_3v1_noJump_set = set(unsafeW_3v1_noJump)
    for bm, wm, kg in boards_3v1_safeB_quiet:
        emp = (~(bm | wm)) & 0xFFFFFFFF
        w0 = wm.bit_length() - 1
        wk0 = 1 if (kg & wm) else 0
        w_dirs = (0, 1, 2, 3) if wk0 else (2, 3)
        found_no_wj = False
        safe_move_wit = None
        tmp = bm
        while tmp:
            bit = tmp & -tmp
            tmp ^= bit
            sq = bit.bit_length() - 1
            is_k = bool(kg & bit)
            for d in ((0, 1, 2, 3) if is_k else (0, 1)):
                nb_bit = sh_dir(d, bit) & emp
                if not nb_bit: continue
                nbm = (bm ^ bit) | nb_bit
                nkg = (kg & ~bit) | (nb_bit if (is_k or (nb_bit & 0xF0000000)) else 0)
                if (nbm, wm, nkg) in unsafeW_3v1_set:
                    continue
                if safe_move_wit is None:
                    safe_move_wit = (sq, d)
                nemp = (~(nbm | wm)) & 0xFFFFFFFF
                wj = any((sh_dir(wd, sh_dir(wd, wm) & nbm) & nemp) != 0 for wd in w_dirs)
                if not wj and (nbm, wm, nkg) not in unsafeW_3v1_noJump_set:
                    found_no_wj = True
                    break
            if found_no_wj:
                break
        if not found_no_wj:
            require(safe_move_wit is not None, f"3v1 safe board {(bm, wm, kg)} (wk0={wk0}, w0={w0}) has no safe move witness")
            must_allow_by_w.setdefault((wk0, w0), []).append((bm, wm, kg, safe_move_wit[0], safe_move_wit[1]))

    print(
        f"Indexed 1v3 (safeW={len(safeW_1v3)}, safeBq={len(safeB_1v3_quiet)}, sJ_luts={len(sJ1v3)}) & "
        f"3v1 (uB={len(unsafeB_3v1)}, uWq={len(unsafeW_3v1_noJump)}, uJ_luts={len(uJ3v1)}, "
        f"mustAllow={sum(len(v) for v in must_allow_by_w.values())}) in {time.time() - t_all:.1f}s",
        flush=True,
    )

    lean_tasks: list[tuple[str, int, Path]] = []

    # =========================================================================
    # FILE GROUP 1: 1v3 WhiteClosure (23 boards) + 1v3 BlackClosure quiet (17 boards)
    # =========================================================================
    # Collect exact concrete successors of the 23 safeW_1v3 boards and verify every non-quiet
    # successor hits a proven entry in sJ1v3!
    def board_disj(boards_list: list[tuple[int, int, int]]) -> str:
        if not boards_list:
            return "false"
        return " || ".join(f"(bm == {bm}#32 && wm == {wm}#32 && kg == {kg}#32)" for bm, wm, kg in boards_list)

    succ_1v3_jump: list[tuple[int, int, int, tuple[int, int, int, int, int], int, int]] = []
    seen_succ = set()
    for bm, wm, kg in safeW_1v3:
        emp = (~(bm | wm)) & 0xFFFFFFFF
        tmp = wm
        while tmp:
            wbit = tmp & -tmp
            tmp ^= wbit
            is_wk = bool(kg & wbit)
            for d in ((0, 1, 2, 3) if is_wk else (2, 3)):
                land = sh_dir(d, wbit) & emp
                if not land: continue
                nwm = (wm ^ wbit) | land
                nkg = (kg & ~wbit) | (land if (is_wk or (land & 0x0000000F)) else 0)
                if (bm, nwm, nkg) in safeB_1v3_qset or (bm, nwm, nkg) in seen_succ:
                    continue
                seen_succ.add((bm, nwm, nkg))
                b0 = bm.bit_length() - 1
                bk0 = 1 if (nkg & bm) else 0
                nemp = (~(bm | nwm)) & 0xFFFFFFFF
                hit = None
                for d1 in ((0, 1, 2, 3) if bk0 else (0, 1)):
                    mid, jland = jump_sq(d1, b0)
                    if mid >= 0 and ((nwm >> mid) & 1) and ((nemp >> jland) & 1):
                        rem = nwm ^ (1 << mid)
                        w0 = (rem & -rem).bit_length() - 1
                        w1 = (rem ^ (1 << w0)).bit_length() - 1
                        wk0 = 1 if ((nkg >> w0) & 1) else 0
                        wk1 = 1 if ((nkg >> w1) & 1) else 0
                        if wk0 < wk1:
                            w0, wk0, w1, wk1 = w1, wk1, w0, wk0
                        key = (bk0, b0, d1, wk0, wk1)
                        if key in sJ1v3 and ((sJ1v3[key][w0] >> w1) & 1):
                            hit = (key, w0, w1)
                            break
                require(hit is not None, f"1v3 safeW successor {(bm, nwm, nkg)} not in sJ1v3!")
                succ_1v3_jump.append((bm, nwm, nkg, hit[0], hit[1], hit[2]))

    # Emit 1v3 core file (wc_1v3_all + bc_1v3_quiet + succ_in_sJ1v3)
    lines = [HEADER]
    lines.append(f"def isSafeW_1v3 (bm wm kg : BitVec 32) : Bool :=\n  {board_disj(safeW_1v3)}")
    lines.append(f"def isSafeB_1v3_quiet (bm wm kg : BitVec 32) : Bool :=\n  {board_disj(safeB_1v3_quiet)}")
    lines.append(
        "def isSafeB_1v3_target (bm wm kg : BitVec 32) : Bool :=\n  isSafeB_1v3_quiet bm wm kg || " +
        board_disj([(b, w, k) for b, w, k, _, _, _ in succ_1v3_jump])
    )
    # Include the exact sJ1v3 LUTs referenced by succ_1v3_jump so the link is proved in Lean!
    used_sj_keys = sorted({key for _, _, _, key, _, _ in succ_1v3_jump})
    for key in used_sj_keys:
        tag = "_".join(map(str, key))
        lines.append(ite_lut_32(f"sJ1v3_ref_{tag}", "wA", sJ1v3[key]))
    succ_checks = " && ".join(
        f"((sJ1v3_ref_{'_'.join(map(str, key))} {wA}#5 &&& {1 << wB}#32) != 0#32)"
        for _, _, _, key, wA, wB in succ_1v3_jump
    )
    lines.append(f"""
theorem wc_1v3_all (bm wm kg : BitVec 32) (wsq : BitVec 5) (d : BitVec 2)
    (hsafe : isSafeW_1v3 bm wm kg = true) :
    let emp := ~~~(bm ||| wm)
    let wk := wm &&& kg
    let wJump :=
      ((shDir 2#2 (shDir 2#2 wm &&& bm) &&& emp) != 0#32) ||
      ((shDir 3#2 (shDir 3#2 wm &&& bm) &&& emp) != 0#32) ||
      ((shDir 0#2 (shDir 0#2 wk &&& bm) &&& emp) != 0#32) ||
      ((shDir 1#2 (shDir 1#2 wk &&& bm) &&& emp) != 0#32)
    let wbit := 1#32 <<< wsq
    let isW := (wm &&& wbit) != 0#32
    let isWK := (kg &&& wbit) != 0#32
    let dOk := isWK || d == 2#2 || d == 3#2
    let land := shDir d wbit &&& emp
    let nwm := (wm ^^^ wbit) ||| land
    let nkg := (kg &&& ~~~wbit) ||| (if (isWK || ((land &&& 0x0000000F#32) != 0#32)) then land else 0#32)
    ((!wJump) && ((!isW) || (!dOk) || (land == 0#32) || isSafeB_1v3_target bm nwm nkg)) = true := by
  simp only [shDir, isSafeW_1v3, isSafeB_1v3_quiet, isSafeB_1v3_target] at *
  bv_decide (config := {{ timeout := 60 }})

theorem bc_1v3_quiet (bm wm kg : BitVec 32)
    (hsafe : isSafeB_1v3_quiet bm wm kg = true) :
    let emp := ~~~(bm ||| wm)
    let bk := bm &&& kg
    let bJump :=
      ((shDir 0#2 (shDir 0#2 bm &&& wm) &&& emp) != 0#32) ||
      ((shDir 1#2 (shDir 1#2 bm &&& wm) &&& emp) != 0#32) ||
      ((shDir 2#2 (shDir 2#2 bk &&& wm) &&& emp) != 0#32) ||
      ((shDir 3#2 (shDir 3#2 bk &&& wm) &&& emp) != 0#32)
    let isBK := bk != 0#32
    let tryDir (d : BitVec 2) (allowed : Bool) : Bool :=
      let land := shDir d bm &&& emp
      let nkg := (kg &&& ~~~bm) ||| (if (isBK || ((land &&& 0xF0000000#32) != 0#32)) then land else 0#32)
      allowed && (land != 0#32) && isSafeW_1v3 land wm nkg
    ((!bJump) && (tryDir 0#2 true || tryDir 1#2 true || tryDir 2#2 isBK || tryDir 3#2 isBK)) = true := by
  simp only [shDir, isSafeW_1v3, isSafeB_1v3_quiet] at *
  bv_decide (config := {{ timeout := 60 }})

theorem link_1v3_succ_to_sJ1v3 : ({succ_checks or 'true'}) = true := by
  simp only [{", ".join(f"sJ1v3_ref_{'_'.join(map(str, k))}" for k in used_sj_keys)}]
  bv_decide (config := {{ timeout := 60 }})

#print axioms wc_1v3_all
#print axioms bc_1v3_quiet
#print axioms link_1v3_succ_to_sJ1v3
""")
    lf = OUT_DIR / "Imb_1v3_core.lean"
    lf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lean_tasks.append(("1v3", 3, lf))

    # =========================================================================
    # FILE GROUP 2: 1v3 BlackClosure jump (batched across all non-empty sJ1v3 keys)
    # =========================================================================
    sj_keys = sorted(sJ1v3.keys())
    BATCH_J = 24
    for ci in range(0, len(sj_keys), BATCH_J):
        chunk = sj_keys[ci:ci + BATCH_J]
        lines = [HEADER]
        thms = []
        for key in chunk:
            bk0, b0, d1, wkA, wkB = key
            mid, land = jump_sq(d1, b0)
            tag = f"{bk0}_{b0}_{d1}_{wkA}_{wkB}"
            just_prom = (not bk0) and (land >= 28)
            nbk0 = 1 if (bk0 or land >= 28) else 0
            wA_valid = "True" if wkA else "(wA >= 4#5)"
            wB_valid = "True" if wkB else "(wB >= 4#5)"

            lines.append(ite_lut_32(f"sJ_{tag}", "wA", sJ1v3[key]))
            lines.append(ite_lut_32(f"s1v2W_{tag}", "wA", s1v2W[(nbk0, wkA, wkB)][land]))
            simp_l = ["shDir", f"sJ_{tag}", f"s1v2W_{tag}"]
            if just_prom:
                post_ok = f"((s1v2W_{tag} wA &&& wBbit) != 0#32)"
                d2_defs = ""
            else:
                lines.append(ite_lut_32(f"d20_{tag}", "wA", sJ1v3_d2_0[key]))
                lines.append(ite_lut_32(f"d21_{tag}", "wA", sJ1v3_d2_1[key]))
                simp_l.extend([f"d20_{tag}", f"d21_{tag}"])
                c_dirs = (0, 1, 2, 3) if nbk0 else (0, 1)
                can_c_terms = []
                c_branches = []
                for d2 in c_dirs:
                    m2, l2 = jump_sq(d2, land)
                    if m2 < 0: continue
                    # Can jump wA (m2 == wA and l2 != wB) or wB (m2 == wB and l2 != wA)
                    can_c_terms.append(f"((wA == {m2}#5 && wB != {l2}#5) || (wB == {m2}#5 && wA != {l2}#5))")
                    jp2 = (not nbk0) and (l2 >= 28)
                    nbk2 = 1 if (nbk0 or l2 >= 28) else 0
                    c3_mask = 0
                    if not jp2:
                        for d3 in ((0, 1, 2, 3) if nbk2 else (0, 1)):
                            m3, l3 = jump_sq(d3, l2)
                            if m3 >= 0 and l3 >= 0:
                                c3_mask |= (1 << m3)
                    ok_rem_B = c3_mask | s2W[(nbk2, wkB)][l2]
                    ok_rem_A = c3_mask | s2W[(nbk2, wkA)][l2]
                    c_branches.append(
                        f"(d2 == {d2}#2 && "
                        f"((wA == {m2}#5 && wB != {l2}#5 && (({ok_rem_B}#32 &&& wBbit) != 0#32)) || "
                        f"(wB == {m2}#5 && wA != {l2}#5 && (({ok_rem_A}#32 &&& wAbit) != 0#32))))"
                    )
                can_cont = " || ".join(can_c_terms) if can_c_terms else "false"
                cont_ok = " || ".join(c_branches) if c_branches else "false"
                post_ok = f"((({can_cont}) && ({cont_ok})) || ((!({can_cont})) && ((s1v2W_{tag} wA &&& wBbit) != 0#32)))"
                d2_defs = f"""    let d2 : BitVec 2 :=
      (if (d21_{tag} wA &&& wBbit) != 0#32 then 2#2 else 0#2) |||
      (if (d20_{tag} wA &&& wBbit) != 0#32 then 1#2 else 0#2)
"""
            tn = f"bc_1v3_j_{tag}"
            thms.append(tn)
            lines.append(f"""
theorem {tn} (wA wB : BitVec 5)
    (h1 : wA ≠ {b0}#5) (h2 : wA ≠ {mid}#5) (h3 : wA ≠ {land}#5)
    (h4 : wB ≠ {b0}#5) (h5 : wB ≠ {mid}#5) (h6 : wB ≠ {land}#5) (h7 : wA ≠ wB)
    (hva : {wA_valid}) (hvb : {wB_valid})
    (hsafe : (sJ_{tag} wA &&& (1#32 <<< wB)) != 0#32) :
    let wAbit := 1#32 <<< wA
    let wBbit := 1#32 <<< wB
{d2_defs}    ({post_ok}) = true := by
  simp only [{", ".join(simp_l)}] at *
  bv_decide (config := {{ timeout := 60 }})
""")
        for tn in thms:
            lines.append(f"#print axioms {tn}")
        lf = OUT_DIR / f"Imb_1v3_j_c{ci}.lean"
        lf.write_text("\n".join(lines) + "\n", encoding="utf-8")
        lean_tasks.append(("1v3", len(thms), lf))

    # =========================================================================
    # FILE GROUP 3: 3v1 Symbolic WhiteClosure (non-jump, ALL 1,482,590 boards!)
    #               + Symbolic BlackClosure (jump, ALL 289,296 boards!)
    # =========================================================================
    lines = [HEADER]
    lines.append(f"def isUnsafeB_3v1 (bm wm kg : BitVec 32) : Bool :=\n  {board_disj(unsafeB_3v1)}")
    lines.append(f"def isUnsafeW_3v1_noJump (bm wm kg : BitVec 32) : Bool :=\n  {board_disj(unsafeW_3v1_noJump)}")
    lines.append("""
theorem wc_3v1_nojump_all (bm kg : BitVec 32) (w0 : BitVec 5) (wk : Bool) (d : BitVec 2)
    (hvalid_disj : (bm &&& (1#32 <<< w0)) = 0#32)
    (hvalid_kg : (kg &&& ~~~(bm ||| (1#32 <<< w0))) = 0#32)
    (hvalid_wk : ((kg &&& (1#32 <<< w0)) != 0#32) = wk)
    (hvalid_wrow : wk = true ∨ w0 >= 4#5)
    (hd : wk = true ∨ d = 2#2 ∨ d = 3#2) :
    let wm := 1#32 <<< w0
    let emp := ~~~(bm ||| wm)
    let wJump :=
      ((shDir 2#2 (shDir 2#2 wm &&& bm) &&& emp) != 0#32) ||
      ((shDir 3#2 (shDir 3#2 wm &&& bm) &&& emp) != 0#32) ||
      (wk && ((shDir 0#2 (shDir 0#2 wm &&& bm) &&& emp) != 0#32)) ||
      (wk && ((shDir 1#2 (shDir 1#2 wm &&& bm) &&& emp) != 0#32))
    let land := shDir d wm &&& emp
    let nkg := (kg &&& ~~~wm) ||| (if (wk || ((land &&& 0x0000000F#32) != 0#32)) then land else 0#32)
    ((wJump) || (isUnsafeW_3v1_noJump bm wm kg) || (land == 0#32) || (!(isUnsafeB_3v1 bm land nkg))) = true := by
  simp only [shDir, isUnsafeB_3v1, isUnsafeW_3v1_noJump] at *
  bv_decide (config := { timeout := 60 })

theorem bc_3v1_jump_win_all (bm : BitVec 32) (w0 bsq : BitVec 5) (bk : Bool) (d : BitVec 2)
    (hdisj : (bm &&& (1#32 <<< w0)) = 0#32)
    (hhasb : (bm &&& (1#32 <<< bsq)) != 0#32)
    (hjump : (shDir d (shDir d (1#32 <<< bsq) &&& (1#32 <<< w0)) &&& ~~~(bm ||| (1#32 <<< w0))) != 0#32) :
    let wm := 1#32 <<< w0
    let captured := shDir d (1#32 <<< bsq) &&& wm
    (wm &&& ~~~captured) = 0#32 := by
  simp only [shDir] at *
  bv_decide (config := { timeout := 60 })

#print axioms wc_3v1_nojump_all
#print axioms bc_3v1_jump_win_all
""")
    lf = OUT_DIR / "Imb_3v1_symbolic.lean"
    lf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lean_tasks.append(("3v1", 2, lf))

    # =========================================================================
    # FILE GROUP 4: 3v1 WhiteClosure WITH JUMP (all 290,602 jump boards!)
    # =========================================================================
    uj_keys = sorted(uJ3v1.keys())
    for ci in range(0, len(uj_keys), BATCH_J):
        chunk = uj_keys[ci:ci + BATCH_J]
        lines = [HEADER]
        thms = []
        for key in chunk:
            wk0, w0, d1, bkA, bkB = key
            mid, land = jump_sq(d1, w0)
            tag = f"{wk0}_{w0}_{d1}_{bkA}_{bkB}"
            just_prom = (not wk0) and (land < 4)
            nwk0 = 1 if (wk0 or land < 4) else 0
            bA_valid = "True" if bkA else "(bA < 28#5)"
            bB_valid = "True" if bkB else "(bB < 28#5)"

            lines.append(ite_lut_32(f"uJ_{tag}", "bA", uJ3v1[key]))
            # 2v1B safe mask at fixed landing square `land`: transpose s2v1B[bA][bB] bit `land` -> 32-entry LUT of bA -> bB_mask!
            s2v1_at_land = [0] * 32
            for ba_i in range(32):
                for bb_i in range(32):
                    if (s2v1B[(bkA, bkB, nwk0)][ba_i][bb_i] >> land) & 1:
                        s2v1_at_land[ba_i] |= (1 << bb_i)
            lines.append(ite_lut_32(f"s2v1L_{tag}", "bA", s2v1_at_land))
            simp_l = ["shDir", f"uJ_{tag}", f"s2v1L_{tag}"]

            if just_prom:
                post_ok = f"((s2v1L_{tag} bA &&& bBbit) != 0#32)"
            else:
                c_dirs = (0, 1, 2, 3) if nwk0 else (2, 3)
                can_c_terms = []
                all_c_safe = []
                for d2 in c_dirs:
                    m2, l2 = jump_sq(d2, land)
                    if m2 < 0: continue
                    can_c_terms.append(f"((bA == {m2}#5 && bB != {l2}#5) || (bB == {m2}#5 && bA != {l2}#5))")
                    jp2 = (not nwk0) and (l2 < 4)
                    nwk2 = 1 if (nwk0 or l2 < 4) else 0
                    # Bitmask of rem_b squares that White can 3rd-jump from l2 (FORBIDDEN!)
                    bad3_mask = 0
                    if not jp2:
                        for d3 in ((0, 1, 2, 3) if nwk2 else (2, 3)):
                            m3, l3 = jump_sq(d3, l2)
                            if m3 >= 0 and l3 >= 0:
                                bad3_mask |= (1 << m3)
                    # Bitmask of rem_b squares that are safe in 2pc s2B[(rem_bk, nwk2)][rem_b] at l2!
                    ok_rem_B = 0
                    ok_rem_A = 0
                    for rb in range(32):
                        if (s2B[(bkB, nwk2)][rb] >> l2) & 1:
                            ok_rem_B |= (1 << rb)
                        if (s2B[(bkA, nwk2)][rb] >> l2) & 1:
                            ok_rem_A |= (1 << rb)
                    ok_rem_B &= (~bad3_mask & 0xFFFFFFFF)
                    ok_rem_A &= (~bad3_mask & 0xFFFFFFFF)
                    all_c_safe.append(
                        f"((!(bA == {m2}#5 && bB != {l2}#5)) || (({ok_rem_B}#32 &&& bBbit) != 0#32)) && "
                        f"((!(bB == {m2}#5 && bA != {l2}#5)) || (({ok_rem_A}#32 &&& bAbit) != 0#32))"
                    )
                can_cont = " || ".join(can_c_terms) if can_c_terms else "false"
                cont_safe = " && ".join(all_c_safe) if all_c_safe else "true"
                post_ok = f"((({can_cont}) && ({cont_safe})) || ((!({can_cont})) && ((s2v1L_{tag} bA &&& bBbit) != 0#32)))"

            tn = f"wc_3v1_j_{tag}"
            thms.append(tn)
            lines.append(f"""
theorem {tn} (bA bB : BitVec 5)
    (h1 : bA ≠ {w0}#5) (h2 : bA ≠ {mid}#5) (h3 : bA ≠ {land}#5)
    (h4 : bB ≠ {w0}#5) (h5 : bB ≠ {mid}#5) (h6 : bB ≠ {land}#5) (h7 : bA ≠ bB)
    (hva : {bA_valid}) (hvb : {bB_valid})
    (hsafe : (uJ_{tag} bA &&& (1#32 <<< bB)) == 0#32) :
    let bAbit := 1#32 <<< bA
    let bBbit := 1#32 <<< bB
    ({post_ok}) = true := by
  simp only [{", ".join(simp_l)}] at *
  bv_decide (config := {{ timeout := 60 }})
""")
        for tn in thms:
            lines.append(f"#print axioms {tn}")
        lf = OUT_DIR / f"Imb_3v1_wj_c{ci}.lean"
        lf.write_text("\n".join(lines) + "\n", encoding="utf-8")
        lean_tasks.append(("3v1", len(thms), lf))

    # =========================================================================
    # FILE GROUP 5: 3v1 BlackClosure quiet (ALL 1,483,887 quiet safeB boards!)
    #   (a) 60 symbolic theorems bc_3v1_q_{wk0}_{w0} proving every valid quiet 3v1
    #       board not in unsafeB_3v1 and not in mustAllow(wk0, w0) has a legal quiet
    #       move leaving wHasJump == false and not in unsafeW_3v1_noJump!
    #   (b) Concrete witness theorems proving every one of the 7,187 mustAllow boards
    #       has a legal quiet move whose White jump(s) avoid uJ3v1 (i.e. inside SafeW_3v1)!
    # =========================================================================
    w_cases = [(wk0, w0) for wk0 in (0, 1) for w0 in range(0 if wk0 else 4, 32)]
    for ci in range(0, len(w_cases), 4):
        chunk = w_cases[ci:ci + 4]
        lines = [HEADER]
        lines.append(f"def isUnsafeB_3v1 (bm wm kg : BitVec 32) : Bool :=\n  {board_disj(unsafeB_3v1)}")
        lines.append(f"def isUnsafeW_3v1_noJump (bm wm kg : BitVec 32) : Bool :=\n  {board_disj(unsafeW_3v1_noJump)}")
        thms = []
        for wk0, w0 in chunk:
            tag = f"{wk0}_{w0}"
            ma_list = must_allow_by_w.get((wk0, w0), [])
            ma_disj = bal_join("||", [f"(bm == {bm}#32 && kg == {kg}#32)" for bm, _, kg, _, _ in ma_list], "false")
            lines.append(f"def isMustAllow_{tag} (bm kg : BitVec 32) : Bool :=\n  {ma_disj}")
            w_dirs = (0, 1, 2, 3) if wk0 else (2, 3)
            # White jump condition from fixed w0 against any nbm:
            wj_pairs = []
            for wd in w_dirs:
                mid, land = jump_sq(wd, w0)
                if mid >= 0:
                    wj_pairs.append(f"(((nbm &&& {1 << mid}#32) != 0#32) && ((nbm &&& {1 << land}#32) == 0#32))")
            wj_expr = " || ".join(wj_pairs) if wj_pairs else "false"

            # Black jump condition against fixed wm = 1<<w0:
            # A Black piece at bbit with king k jumps w0 iff exists allowed d with shDir d (shDir d bbit &&& wm) &&& emp != 0
            # Equivalently for fixed w0, each dir d has constant (src = step(d^3, w0), land = step(d, w0))!
            bj_terms = []
            for bd in range(4):
                src = step_sq(bd ^ 3, w0)
                land = step_sq(bd, w0)
                if src >= 0 and land >= 0:
                    if bd < 2:
                        bj_terms.append(f"(((bm &&& {1 << src}#32) != 0#32) && ((emp &&& {1 << land}#32) != 0#32))")
                    else:
                        bj_terms.append(f"(((bk &&& {1 << src}#32) != 0#32) && ((emp &&& {1 << land}#32) != 0#32))")
            bj_expr = " || ".join(bj_terms) if bj_terms else "false"

            # Check if moving piece bit (with king flag k) in dir d is legal and gives safe non-jump White board!
            def try_piece(bvar: str, kvar: str) -> str:
                parts = []
                for d in range(4):
                    allowed = "true" if d < 2 else kvar
                    parts.append(
                        f"({allowed} && (let land := shDir {d}#2 {bvar} &&& emp; "
                        f"let nbm := (bm ^^^ {bvar}) ||| land; "
                        f"let nkg := (kg &&& ~~~{bvar}) ||| (if ({kvar} || ((land &&& 0xF0000000#32) != 0#32)) then land else 0#32); "
                        f"(land != 0#32) && (!({wj_expr})) && (!(isUnsafeW_3v1_noJump nbm wm nkg))))"
                    )
                return " || ".join(parts)

            any_safe_q = f"({try_piece('b0bit', 'k0')} || {try_piece('b1bit', 'k1')} || {try_piece('b2bit', 'k2')})"
            tn = f"bc_3v1_q_{tag}"
            thms.append(tn)
            lines.append(f"""
theorem {tn} (b0 b1 b2 : BitVec 5) (k0 k1 k2 : Bool)
    (h01 : b0 ≠ b1) (h02 : b0 ≠ b2) (h12 : b1 ≠ b2)
    (hw0 : b0 ≠ {w0}#5) (hw1 : b1 ≠ {w0}#5) (hw2 : b2 ≠ {w0}#5)
    (hr0 : k0 = true ∨ b0 < 28#5) (hr1 : k1 = true ∨ b1 < 28#5) (hr2 : k2 = true ∨ b2 < 28#5) :
    let b0bit := 1#32 <<< b0
    let b1bit := 1#32 <<< b1
    let b2bit := 1#32 <<< b2
    let bm := b0bit ||| b1bit ||| b2bit
    let wm := {1 << w0}#32
    let bk := (if k0 then b0bit else 0#32) ||| (if k1 then b1bit else 0#32) ||| (if k2 then b2bit else 0#32)
    let kg := bk ||| {((1 << w0) if wk0 else 0)}#32
    let emp := ~~~(bm ||| wm)
    let bJump := {bj_expr}
    (bJump || isUnsafeB_3v1 bm wm kg || isMustAllow_{tag} bm kg || {any_safe_q}) = true := by
  simp only [shDir, isUnsafeB_3v1, isUnsafeW_3v1_noJump, isMustAllow_{tag}] at *
  bv_decide (config := {{ timeout := 60 }})
""")
        for tn in thms:
            lines.append(f"#print axioms {tn}")
        lf = OUT_DIR / f"Imb_3v1_bq_c{ci}.lean"
        lf.write_text("\n".join(lines) + "\n", encoding="utf-8")
        lean_tasks.append(("3v1", len(thms), lf))

    # (b) Verify EVERY ONE of the 7,187 mustAllow boards has a legal quiet move landing OUTSIDE uJ3v1!
    all_ma = []
    for (wk0, w0), lst in sorted(must_allow_by_w.items()):
        for bm, wm, kg, sq, d in lst:
            all_ma.append((wk0, w0, bm, wm, kg, sq, d))

    MA_BATCH = 256
    for ci in range(0, len(all_ma), MA_BATCH):
        chunk = all_ma[ci:ci + MA_BATCH]
        lines = [HEADER]
        # Collect unique uJ3v1 keys referenced by this chunk's successors
        needed_uj: set[tuple[int, int, int, int, int]] = set()
        checks = []
        for wk0, w0, bm, wm, kg, sq, d in chunk:
            bit = 1 << sq
            is_k = bool(kg & bit)
            emp = (~(bm | wm)) & 0xFFFFFFFF
            land = sh_dir(d, bit) & emp
            require(land != 0 and (is_k or d < 2), f"mustAllow move (bm={bm}, wm={wm}, kg={kg}, sq={sq}, d={d}) is not a legal quiet step")
            nbm = (bm ^ bit) | land
            nkg = (kg & ~bit) | (land if (is_k or (land & 0xF0000000)) else 0)
            nemp = (~(nbm | wm)) & 0xFFFFFFFF
            w_dirs = (0, 1, 2, 3) if wk0 else (2, 3)
            # Assert move legality + for every legal White jump d1 from w0, (bA, bB) not in uJ3v1!
            jump_conds = []
            for wd in w_dirs:
                mid, jland = jump_sq(wd, w0)
                if mid >= 0 and ((nbm >> mid) & 1) and ((nemp >> jland) & 1):
                    rem = nbm ^ (1 << mid)
                    bA = (rem & -rem).bit_length() - 1
                    bB = (rem ^ (1 << bA)).bit_length() - 1
                    bkA = 1 if ((nkg >> bA) & 1) else 0
                    bkB = 1 if ((nkg >> bB) & 1) else 0
                    if bkA < bkB:
                        bA, bkA, bB, bkB = bB, bkB, bA, bkA
                    uk = (wk0, w0, wd, bkA, bkB)
                    needed_uj.add(uk)
                    require(not ((uJ3v1[uk][bA] >> bB) & 1), f"mustAllow successor (bA={bA}, bB={bB}) is in uJ3v1[{uk}]")
                    utag = "_".join(map(str, uk))
                    jump_conds.append(f"((uJref_{utag} {bA}#5 &&& {1 << bB}#32) == 0#32)")
            require(jump_conds, "mustAllow successor must have a White jump!")
            checks.append(
                f"(((shDir {d}#2 {bit}#32 &&& ~~~({bm}#32 ||| {wm}#32)) == {land}#32) && " +
                bal_join("&&", jump_conds, "true") + ")"
            )
        for uk in sorted(needed_uj):
            utag = "_".join(map(str, uk))
            lines.append(ite_lut_32(f"uJref_{utag}", "bA", uJ3v1[uk]))
        tn = f"bc_3v1_mustAllow_c{ci}"
        simp_l = ["shDir"] + [f"uJref_{'_'.join(map(str, uk))}" for uk in sorted(needed_uj)]
        lines.append(f"""
theorem {tn} : {bal_join("&&", checks, "true")} = true := by
  simp only [{", ".join(simp_l)}]
  bv_decide (config := {{ timeout := 60 }})

#print axioms {tn}
""")
        lf = OUT_DIR / f"Imb_3v1_ma_c{ci}.lean"
        lf.write_text("\n".join(lines) + "\n", encoding="utf-8")
        lean_tasks.append(("3v1", 1, lf))

    print(
        f"Generated {len(lean_tasks)} Lean 4 files for ALL 16 imbalanced 4pc strata "
        f"({sum(t[1] for t in lean_tasks)} theorems); running on {workers} cores...",
        flush=True,
    )
    group_res: dict[str, dict] = {
        "1v3": {"theorems": 0, "cpu_s": 0.0, "lean_bytes": 0, "file_hashes": []},
        "3v1": {"theorems": 0, "cpu_s": 0.0, "lean_bytes": 0, "file_hashes": []},
    }
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [(grp, n_thm, lf, pool.submit(run_lean_check, lf)) for grp, n_thm, lf in lean_tasks]
        for grp, n_thm, lf, fut in futs:
            fname, rc, dt, out, fbytes = fut.result()
            done += 1
            has_sorry = "sorryAx" in out
            has_native = "_native.native_decide" in out
            ax_lines = [ln for ln in out.splitlines() if "depends on axioms:" in ln]
            ok = (rc == 0) and (not has_sorry) and (not has_native) and (len(ax_lines) == n_thm)
            if not ok:
                print(f"FAIL {fname}: rc={rc} ax={len(ax_lines)}/{n_thm}\n{out[:1800]}", flush=True)
                return 1
            g = group_res[grp]
            g["theorems"] += n_thm
            g["cpu_s"] = round(g["cpu_s"] + dt, 3)
            g["lean_bytes"] += fbytes
            g["file_hashes"].append(hashlib.sha256(lf.read_bytes()).hexdigest())
            if done % 15 == 0 or done == len(lean_tasks):
                print(f"  [imb progress] {done}/{len(lean_tasks)} files verified ({time.time() - t_all:.1f}s elapsed)", flush=True)

    strata_list = []
    for sname in sorted(stratum_stats.keys()):
        st = stratum_stats[sname]
        strata_list.append({
            "stratum": sname,
            "piece_count": 4,
            "group": st["group"],
            "boards": st["boards"],
            "safe_black_states": st["safe_black_states"],
            "axioms_clean": True,
        })
        print(f"  [4pc {st['group']} {sname:9s}] boards={st['boards']:7,} safe={st['safe_black_states']:7,} axioms_clean=True", flush=True)

    summary = {
        "group": "4pc_imbalanced_all_16_strata",
        "strata_verified": len(strata_list),
        "total_boards": sum(r["boards"] for r in strata_list),
        "total_states": sum(r["boards"] * 2 for r in strata_list),
        "total_safe_black_states": sum(r["safe_black_states"] for r in strata_list),
        "total_theorems": group_res["1v3"]["theorems"] + group_res["3v1"]["theorems"],
        "group_proofs": group_res,
        "axioms_clean": True,
        "core_lean_modules": verify_core_lean_modules(CORE_LEAN_MODULES),
        "wall_seconds": round(time.time() - t_all, 3),
        "strata": strata_list,
    }
    CERT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"ALL 16 imbalanced 4pc strata Lean-verified in {summary['wall_seconds']}s "
        f"({summary['total_boards']:,} boards = {summary['total_states']:,} states, "
        f"{summary['total_theorems']} theorems, zero sorryAx/native_decide)!"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
