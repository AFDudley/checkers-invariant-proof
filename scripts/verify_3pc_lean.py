#!/usr/bin/env python3
"""Lean 4 `bv_decide` full-closure verifier for ALL 12 3-piece material strata
(6 of `2 vs 1` + 6 of `1 vs 2` = 186,552 boards = 373,104 states).

Proves BOTH WhiteClosure AND BlackClosure + Safety across 100% of every 3-piece
stratum using real `bv_decide` SAT + kernel-checked LRAT (zero `sorryAx`,
zero `_native.native_decide`), handling:
  - exact king vs man direction sets (`dirsFor`),
  - exact promotion on row 7 (`0xF0000000`) / row 0 (`0x0000000F`) AND
    exact `justPromoted` turn-termination rule on jumps,
  - exact mandatory capture (`hasAnyJump`) and 1-jump / 2-jump chains,
  - exact cross-stratum landing into certified 2pc strata & promoted 3pc strata,
  - exact terminal 0-piece win (`wm' == 0`) and Black-loss rejection (`bm' == 0`).
"""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TB_DUMP = ROOT / ".scratch" / "full4pc" / "tb_dump.bin"
OUT_DIR = ROOT / ".scratch" / "full4pc" / "strata_3pc"
CERT_JSON = ROOT / ".scratch" / "full4pc" / "cert_3pc.json"
LEAN_DIR = ROOT / "lean"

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

def shDir (d : BitVec 2) (b : BitVec 32) : BitVec 32 :=
  if d == 0#2 then ((b &&& 0x0F0F0F0F#32) <<< 4) ||| ((b &&& 0x00E0E0E0#32) <<< 3)
  else if d == 1#2 then ((b &&& 0x07070707#32) <<< 5) ||| ((b &&& 0x00F0F0F0#32) <<< 4)
  else if d == 2#2 then ((b &&& 0x0F0F0F00#32) >>> 4) ||| ((b &&& 0xE0E0E0E0#32) >>> 5)
  else ((b &&& 0x07070700#32) >>> 3) ||| ((b &&& 0xF0F0F0F0#32) >>> 4)
"""


def main() -> int:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(TB_DUMP, "rb") as f:
        nb, n = struct.unpack("<QQ", f.read(16))
        boards = np.fromfile(f, dtype=np.uint32, count=nb * 3).reshape(nb, 3)
        cls = np.fromfile(f, dtype=np.uint8, count=n)

    # Index 2pc Safe_Black: s2B[(bk, wk)][bsq] = wsq_mask, s2W[(bk, wk)][bsq] = wsq_mask
    s2B = {(bk, wk): [0] * 32 for bk in (0, 1) for wk in (0, 1)}
    s2W = {(bk, wk): [0] * 32 for bk in (0, 1) for wk in (0, 1)}

    # Index 3pc 2v1 Safe_Black by ordered piece types (bk0, bk1, wk0) where if bk0==bk1 then both orders stored!
    # s2v1B[(bk0, bk1, wk0)][b0][b1] = w0_mask; s2v1W same.
    s2v1B = {(bk0, bk1, wk0): [[0] * 32 for _ in range(32)]
             for bk0 in (0, 1) for bk1 in (0, 1) for wk0 in (0, 1)}
    s2v1W = {(bk0, bk1, wk0): [[0] * 32 for _ in range(32)]
             for bk0 in (0, 1) for bk1 in (0, 1) for wk0 in (0, 1)}

    # Index 3pc 1v2 Safe_Black by ordered piece types (bk0, wk0, wk1)
    s1v2B = {(bk0, wk0, wk1): [[0] * 32 for _ in range(32)]
             for bk0 in (0, 1) for wk0 in (0, 1) for wk1 in (0, 1)}
    s1v2W = {(bk0, wk0, wk1): [[0] * 32 for _ in range(32)]
             for bk0 in (0, 1) for wk0 in (0, 1) for wk1 in (0, 1)}

    stratum_stats: dict[str, dict] = {}
    def rec_stat(name: str, is_b_safe: bool, is_w_safe: bool):
        st = stratum_stats.setdefault(name, {"boards": 0, "safe_black_states": 0})
        st["boards"] += 1
        if is_b_safe: st["safe_black_states"] += 1
        if is_w_safe: st["safe_black_states"] += 1

    bm_arr, wm_arr, kg_arr = boards[:, 0], boards[:, 1], boards[:, 2]
    for b in range(nb):
        bm, wm, kg = int(bm_arr[b]), int(wm_arr[b]), int(kg_arr[b])
        bpc = bm.bit_count()
        wpc = wm.bit_count()
        pc = bpc + wpc
        if pc > 3:
            continue
        sb = cls[b * 2] != 2
        sw = cls[b * 2 + 1] != 1
        if pc == 2:
            bsq = bm.bit_length() - 1
            wsq = wm.bit_length() - 1
            bk = 1 if (kg & bm) else 0
            wk = 1 if (kg & wm) else 0
            if sb: s2B[(bk, wk)][bsq] |= (1 << wsq)
            if sw: s2W[(bk, wk)][bsq] |= (1 << wsq)
        elif bpc == 2 and wpc == 1:
            b0 = (bm & -bm).bit_length() - 1
            b1 = (bm ^ (1 << b0)).bit_length() - 1
            w0 = wm.bit_length() - 1
            bk0 = 1 if ((kg >> b0) & 1) else 0
            bk1 = 1 if ((kg >> b1) & 1) else 0
            wk0 = 1 if ((kg >> w0) & 1) else 0
            # Canonical stratum label
            bk_cnt = bk0 + bk1
            bm_cnt = 2 - bk_cnt
            sname = f"{bk_cnt}K{bm_cnt}M" if (bk_cnt and bm_cnt) else (f"{bk_cnt}K" if bk_cnt else f"{bm_cnt}M")
            sname += f"v1{'K' if wk0 else 'M'}"
            rec_stat(sname, sb, sw)
            # Store BOTH orderings (b0,b1) and (b1,b0) with matching (bk0,bk1) so lookup is symmetric!
            if sb:
                s2v1B[(bk0, bk1, wk0)][b0][b1] |= (1 << w0)
                s2v1B[(bk1, bk0, wk0)][b1][b0] |= (1 << w0)
            if sw:
                s2v1W[(bk0, bk1, wk0)][b0][b1] |= (1 << w0)
                s2v1W[(bk1, bk0, wk0)][b1][b0] |= (1 << w0)
        elif bpc == 1 and wpc == 2:
            b0 = bm.bit_length() - 1
            w0 = (wm & -wm).bit_length() - 1
            w1 = (wm ^ (1 << w0)).bit_length() - 1
            bk0 = 1 if ((kg >> b0) & 1) else 0
            wk0 = 1 if ((kg >> w0) & 1) else 0
            wk1 = 1 if ((kg >> w1) & 1) else 0
            wk_cnt = wk0 + wk1
            wm_cnt = 2 - wk_cnt
            sname = f"1{'K' if bk0 else 'M'}v"
            sname += f"{wk_cnt}K{wm_cnt}M" if (wk_cnt and wm_cnt) else (f"{wk_cnt}K" if wk_cnt else f"{wm_cnt}M")
            rec_stat(sname, sb, sw)
            if sb:
                s1v2B[(bk0, wk0, wk1)][b0][w0] |= (1 << w1)
                s1v2B[(bk0, wk1, wk0)][b0][w1] |= (1 << w0)
            if sw:
                s1v2W[(bk0, wk0, wk1)][b0][w0] |= (1 << w1)
                s1v2W[(bk0, wk1, wk0)][b0][w1] |= (1 << w0)

    # Canonical 6 strata of 2v1 and 6 strata of 1v2 (each represented by canonical piece types):
    STRATA_2V1 = [
        ("2Kv1K", (1, 1, 1)), ("2Kv1M", (1, 1, 0)),
        ("1K1Mv1K", (1, 0, 1)), ("1K1Mv1M", (1, 0, 0)),
        ("2Mv1K", (0, 0, 1)), ("2Mv1M", (0, 0, 0)),
    ]
    STRATA_1V2 = [
        ("1Kv2K", (1, 1, 1)), ("1Kv1K1M", (1, 1, 0)), ("1Kv2M", (1, 0, 0)),
        ("1Mv2K", (0, 1, 1)), ("1Mv1K1M", (0, 1, 0)), ("1Mv2M", (0, 0, 0)),
    ]

    lean_tasks: list[tuple[str, int, Path]] = []  # (stratum_name, n_theorems, lean_file)

    # -------------------------------------------------------------------------
    # Generate 2v1 Lean files: 1 file per (stratum, chunk of 8 b0 values) -> 24 files!
    # -------------------------------------------------------------------------
    for sname, (bk0, bk1, wk0) in STRATA_2V1:
        b0_range = list(range(32 if bk0 else 28))
        b1_valid = "True" if bk1 else "(b1 < 28#5)"
        w0_valid = "True" if wk0 else "(w0 >= 4#5)"
        w_dirs = (0, 1, 2, 3) if wk0 else (2, 3)
        w_dir_cond = "True" if wk0 else "(d == 2#2 || d == 3#2)"
        b0_dirs = (0, 1, 2, 3) if bk0 else (0, 1)
        b1_dirs = (0, 1, 2, 3) if bk1 else (0, 1)

        # Precompute 2pc LUTs needed when White captures b0 (leaving b1 with bk1):
        # White's new king flag after capture depends on wk0 or land in 0x0F.
        s2B_same_code = ite_lut_32("s2B_same", "b1", s2B[(bk1, wk0)])
        s2B_prom_code = ite_lut_32("s2B_prom", "b1", s2B[(bk1, 1)])

        for chunk_i in range(0, len(b0_range), 8):
            chunk_b0 = b0_range[chunk_i:chunk_i + 8]
            lines = [HEADER, s2B_same_code, s2B_prom_code]
            thms = []
            for b0 in chunk_b0:
                sw_lut = s2v1W[(bk0, bk1, wk0)][b0]
                sb_lut = s2v1B[(bk0, bk1, wk0)][b0]
                sb_wprom_lut = s2v1B[(bk0, bk1, 1)][b0]

                # Transposed sW for Black moving b1 quietly (same bk1 and promoted bk1=1):
                sWT_same = [0] * 32
                sWT_prom = [0] * 32
                for b1_i in range(32):
                    for w0_i in range(32):
                        if (s2v1W[(bk0, bk1, wk0)][b0][b1_i] >> w0_i) & 1:
                            sWT_same[w0_i] |= (1 << b1_i)
                        if (s2v1W[(bk0, 1, wk0)][b0][b1_i] >> w0_i) & 1:
                            sWT_prom[w0_i] |= (1 << b1_i)

                # Neighbor LUTs for Black moving b0 quietly in each allowed dir d
                nb_defs = []
                nb_names = []
                nb_map = {}
                for d in b0_dirs:
                    nb0 = step_sq(d, b0)
                    if nb0 >= 0:
                        nbk0 = 1 if (bk0 or nb0 >= 28) else 0
                        lname = f"sW_nb_{b0}_{d}"
                        nb_defs.append(ite_lut_32(lname, "b1", s2v1W[(nbk0, bk1, wk0)][nb0]))
                        nb_names.append(lname)
                        nb_map[d] = (nb0, lname)

                # Synthesize exact 3-bit Black policy (piWho, piD1, piD0) for every safeB (b1, w0)!
                piWho = [0] * 32
                piD0 = [0] * 32
                piD1 = [0] * 32
                b0bit = 1 << b0
                for b1 in range(32 if bk1 else 28):
                    if b1 == b0: continue
                    b1bit = 1 << b1
                    for w0 in range(0 if wk0 else 4, 32):
                        if w0 == b0 or w0 == b1: continue
                        if not ((sb_lut[b1] >> w0) & 1): continue
                        w0bit = 1 << w0
                        emp = (~(b0bit | b1bit | w0bit)) & 0xFFFFFFFF
                        # Check mandatory jump for b0 or b1
                        j_found = None
                        for d in b0_dirs:
                            if (sh_dir(d, sh_dir(d, b0bit) & w0bit) & emp) != 0:
                                j_found = (0, d); break
                        if j_found is None:
                            for d in b1_dirs:
                                if (sh_dir(d, sh_dir(d, b1bit) & w0bit) & emp) != 0:
                                    j_found = (1, d); break
                        if j_found is not None:
                            who, cd = j_found
                        else:
                            q_found = None
                            for d, (nb0, _) in nb_map.items():
                                if nb0 != b1 and nb0 != w0:
                                    nbk0 = 1 if (bk0 or nb0 >= 28) else 0
                                    if (s2v1W[(nbk0, bk1, wk0)][nb0][b1] >> w0) & 1:
                                        q_found = (0, d); break
                            if q_found is None:
                                for d in b1_dirs:
                                    nb1 = step_sq(d, b1)
                                    if nb1 >= 0 and nb1 != b0 and nb1 != w0:
                                        nbk1 = 1 if (bk1 or nb1 >= 28) else 0
                                        if (s2v1W[(bk0, nbk1, wk0)][b0][nb1] >> w0) & 1:
                                            q_found = (1, d); break
                            assert q_found is not None, f"2v1 {sname} b0={b0} b1={b1} w0={w0}: no safe move!"
                            who, cd = q_found
                        if who: piWho[b1] |= (1 << w0)
                        if cd & 1: piD0[b1] |= (1 << w0)
                        if cd & 2: piD1[b1] |= (1 << w0)

                lines.append(ite_lut_32(f"sW_{b0}", "b1", sw_lut))
                lines.append(ite_lut_32(f"sB_{b0}", "b1", sb_lut))
                if not wk0:
                    lines.append(ite_lut_32(f"sBwp_{b0}", "b1", sb_wprom_lut))
                lines.append(ite_lut_32(f"sWTs_{b0}", "w0", sWT_same))
                if not bk1:
                    lines.append(ite_lut_32(f"sWTp_{b0}", "w0", sWT_prom))
                lines.extend(nb_defs)
                lines.append(ite_lut_32(f"piW_{b0}", "b1", piWho))
                lines.append(ite_lut_32(f"piD0_{b0}", "b1", piD0))
                lines.append(ite_lut_32(f"piD1_{b0}", "b1", piD1))

                # White hasJump expression
                w_j_terms = [f"((shDir {d}#2 (shDir {d}#2 wm &&& bm) &&& emp) != 0#32)" for d in w_dirs]
                w_has_jump = " || ".join(w_j_terms)

                # White quiet check (pure Bool for bv_decide)
                if wk0:
                    w_quiet_ok = f"((qLand &&& ~~~(sB_{b0} b1)) == 0#32)"
                else:
                    w_quiet_ok = (
                        f"(((qLand &&& 0x0000000F#32) &&& ~~~(sBwp_{b0} b1)) == 0#32 && "
                        f"((qLand &&& ~~~0x0000000F#32) &&& ~~~(sB_{b0} b1)) == 0#32)"
                    )

                # White jump over b0 or b1 (including 2-jump check: if continues over remaining Black piece -> FORBIDDEN!)
                # If jLand0 != 0 (White jumped b0 to jLand0):
                #   justProm0 = (!wk0 && (jLand0 &&& 0x0F != 0))
                #   newWk0 = wk0 || justProm0
                #   newEmp0 = ~~~(b1bit ||| jLand0)
                #   canCont0 = (!justProm0) && (any allowed dir for newWk0 jumps b1bit from jLand0 into newEmp0)
                #   MUST have !canCont0 (else 2nd jump captures last Black piece -> Black loss!), AND jLand0 in s2B[(bk1, newWk0)][b1]!
                # Symmetrically for jLand1 (White jumped b1 to jLand1):
                #   MUST have !canCont1, AND jLand1 in s2B[(bk0, newWk1)][b0] (which is a SINGLE BitVec 32 constant!)
                s2B_b0_same = s2B[(bk0, wk0)][b0]
                s2B_b0_prom = s2B[(bk0, 1)][b0]
                if wk0:
                    cont0_expr = " || ".join(f"((shDir {d2}#2 (shDir {d2}#2 jLand0 &&& b1bit) &&& emp0) != 0#32)" for d2 in range(4))
                    cont1_expr = " || ".join(f"((shDir {d2}#2 (shDir {d2}#2 jLand1 &&& b0bit) &&& emp1) != 0#32)" for d2 in range(4))
                    j0_safe = f"((!({cont0_expr})) && ((jLand0 &&& s2B_same b1) != 0#32))"
                    j1_safe = f"((!({cont1_expr})) && ((jLand1 &&& {s2B_b0_same}#32) != 0#32))"
                else:
                    cont0_expr = " || ".join(f"((shDir {d2}#2 (shDir {d2}#2 jLand0 &&& b1bit) &&& emp0) != 0#32)" for d2 in (2, 3))
                    cont1_expr = " || ".join(f"((shDir {d2}#2 (shDir {d2}#2 jLand1 &&& b0bit) &&& emp1) != 0#32)" for d2 in (2, 3))
                    j0_safe = (
                        f"((((jLand0 &&& 0x0000000F#32) != 0#32) && ((jLand0 &&& s2B_prom b1) != 0#32)) || "
                        f"(((jLand0 &&& 0x0000000F#32) == 0#32) && (!({cont0_expr})) && ((jLand0 &&& s2B_same b1) != 0#32)))"
                    )
                    j1_safe = (
                        f"((((jLand1 &&& 0x0000000F#32) != 0#32) && ((jLand1 &&& {s2B_b0_prom}#32) != 0#32)) || "
                        f"(((jLand1 &&& 0x0000000F#32) == 0#32) && (!({cont1_expr})) && ((jLand1 &&& {s2B_b0_same}#32) != 0#32)))"
                    )

                # Black hasJump expression
                b_j_terms = (
                    [f"((shDir {d}#2 (shDir {d}#2 b0bit &&& wm) &&& emp) != 0#32)" for d in b0_dirs] +
                    [f"((shDir {d}#2 (shDir {d}#2 b1bit &&& wm) &&& emp) != 0#32)" for d in b1_dirs]
                )
                b_has_jump = " || ".join(b_j_terms)

                # Black quiet move check for b0 (using constant nb_map)
                b0_q_branches = []
                for d, (nb0, lname) in nb_map.items():
                    b0_q_branches.append(
                        f"(d == {d}#2 && (emp &&& {1 << nb0}#32) != 0#32 && ({lname} b1 &&& wm) != 0#32)"
                    )
                b0_quiet_ok = " || ".join(b0_q_branches) if b0_q_branches else "false"

                # Black quiet move check for b1
                b1_dir_ok = "true" if bk1 else "(d == 0#2 || d == 1#2)"
                b0_dir_ok = "true" if bk0 else "(d == 0#2 || d == 1#2)"
                if bk1:
                    b1_quiet_ok = f"(nb1 != 0#32 && ((nb1 &&& sWTs_{b0} w0) != 0#32))"
                else:
                    b1_quiet_ok = (
                        f"({b1_dir_ok} && nb1 != 0#32 && "
                        f"((((nb1 &&& 0xF0000000#32) != 0#32) && ((nb1 &&& sWTp_{b0} w0) != 0#32)) || "
                        f"(((nb1 &&& 0xF0000000#32) == 0#32) && ((nb1 &&& sWTs_{b0} w0) != 0#32))))"
                    )

                simp_list = ["shDir", "s2B_same", "s2B_prom", f"sW_{b0}", f"sB_{b0}",
                             f"sWTs_{b0}", f"piW_{b0}", f"piD0_{b0}", f"piD1_{b0}"] + nb_names
                if not wk0: simp_list.append(f"sBwp_{b0}")
                if not bk1: simp_list.append(f"sWTp_{b0}")
                simp_s = ", ".join(simp_list)

                wc_name = f"wc_{sname}_b0_{b0}"
                bc_name = f"bc_{sname}_b0_{b0}"
                thms.extend([wc_name, bc_name])
                lines.append(f"""
theorem {wc_name} (b1 w0 : BitVec 5) (d : BitVec 2)
    (h1 : b1 ≠ {b0}#5) (h2 : w0 ≠ {b0}#5) (h3 : b1 ≠ w0)
    (hb1v : {b1_valid}) (hw0v : {w0_valid}) (hd : {w_dir_cond})
    (hsafe : (sW_{b0} b1 &&& (1#32 <<< w0)) != 0#32) :
    let b0bit := {1 << b0}#32
    let b1bit := 1#32 <<< b1
    let bm := b0bit ||| b1bit
    let wm := 1#32 <<< w0
    let emp := ~~~(bm ||| wm)
    let wJump := {w_has_jump}
    let qLand := shDir d wm &&& emp
    let jLand0 := shDir d (shDir d wm &&& b0bit) &&& emp
    let jLand1 := shDir d (shDir d wm &&& b1bit) &&& emp
    let emp0 := ~~~(b1bit ||| jLand0)
    let emp1 := ~~~(b0bit ||| jLand1)
    ((wJump && (jLand0 == 0#32 || {j0_safe}) && (jLand1 == 0#32 || {j1_safe})) ||
     ((!wJump) && {w_quiet_ok})) = true := by
  simp only [{simp_s}] at *
  bv_decide (config := {{ timeout := 60 }})

theorem {bc_name} (b1 w0 : BitVec 5)
    (h1 : b1 ≠ {b0}#5) (h2 : w0 ≠ {b0}#5) (h3 : b1 ≠ w0)
    (hb1v : {b1_valid}) (hw0v : {w0_valid})
    (hsafe : (sB_{b0} b1 &&& (1#32 <<< w0)) != 0#32) :
    let b0bit := {1 << b0}#32
    let b1bit := 1#32 <<< b1
    let bm := b0bit ||| b1bit
    let wm := 1#32 <<< w0
    let emp := ~~~(bm ||| wm)
    let who := (piW_{b0} b1 &&& wm) != 0#32
    let db0 := (piD0_{b0} b1 &&& wm) != 0#32
    let db1 := (piD1_{b0} b1 &&& wm) != 0#32
    let d : BitVec 2 := (if db1 then 2#2 else 0#2) ||| (if db0 then 1#2 else 0#2)
    let anyJump := {b_has_jump}
    let moverBit := if who then b1bit else b0bit
    let moverDirOk := (who && {b1_dir_ok}) || ((!who) && {b0_dir_ok})
    let jLand := shDir d (shDir d moverBit &&& wm) &&& emp
    let nb1 := shDir d b1bit &&& emp
    ((anyJump && moverDirOk && (jLand != 0#32)) ||
     ((!anyJump) && ((who && {b1_quiet_ok}) || ((!who) && {b0_quiet_ok})))) = true := by
  simp only [{simp_s}] at *
  bv_decide (config := {{ timeout := 60 }})
""")
            for tn in thms:
                lines.append(f"#print axioms {tn}")
            lf = OUT_DIR / f"Stratum3pc_{sname}_c{chunk_i}.lean"
            lf.write_text("\n".join(lines) + "\n", encoding="utf-8")
            lean_tasks.append((sname, len(thms), lf))

    # -------------------------------------------------------------------------
    # Generate 1v2 Lean files: 1 file per (stratum, chunk of 8 b0 values) -> 24 files!
    # -------------------------------------------------------------------------
    for sname, (bk0, wk0, wk1) in STRATA_1V2:
        b0_range = list(range(32 if bk0 else 28))
        w0_valid = "True" if wk0 else "(w0 >= 4#5)"
        w1_valid = "True" if wk1 else "(w1 >= 4#5)"
        b0_dirs = (0, 1, 2, 3) if bk0 else (0, 1)
        w0_dirs = (0, 1, 2, 3) if wk0 else (2, 3)
        w1_dirs = (0, 1, 2, 3) if wk1 else (2, 3)

        for chunk_i in range(0, len(b0_range), 8):
            chunk_b0 = b0_range[chunk_i:chunk_i + 8]
            lines = [HEADER]
            thms = []
            for b0 in chunk_b0:
                sw_lut = s1v2W[(bk0, wk0, wk1)][b0]
                sb_lut = s1v2B[(bk0, wk0, wk1)][b0]
                # If White moves w0 quietly: new w0' may promote (if !wk0 and w0' < 4), keeping b0 and w1 fixed!
                # Check via transposed sBT[w1] at bit w0'!
                sBT_w0_same = [0] * 32
                sBT_w0_prom = [0] * 32
                sBT_w1_same = [0] * 32
                sBT_w1_prom = [0] * 32
                for w0_i in range(32):
                    for w1_i in range(32):
                        if (s1v2B[(bk0, wk0, wk1)][b0][w0_i] >> w1_i) & 1:
                            sBT_w0_same[w1_i] |= (1 << w0_i)
                            sBT_w1_same[w0_i] |= (1 << w1_i)
                        if (s1v2B[(bk0, 1, wk1)][b0][w0_i] >> w1_i) & 1:
                            sBT_w0_prom[w1_i] |= (1 << w0_i)
                        if (s1v2B[(bk0, wk0, 1)][b0][w0_i] >> w1_i) & 1:
                            sBT_w1_prom[w0_i] |= (1 << w1_i)

                # Neighbor LUTs for Black moving b0 quietly
                nb_defs = []
                nb_names = []
                nb_map = {}
                for d in b0_dirs:
                    nb0 = step_sq(d, b0)
                    if nb0 >= 0:
                        nbk0 = 1 if (bk0 or nb0 >= 28) else 0
                        lname = f"sW_nb_{b0}_{d}"
                        nb_defs.append(ite_lut_32(lname, "w0", s1v2W[(nbk0, wk0, wk1)][nb0]))
                        nb_names.append(lname)
                        nb_map[d] = (nb0, lname)

                # Jump landing constants for Black jumping from b0 in dir d (captures w0 or w1, lands at jb0!)
                # jb0 is a CONSTANT square per dir d!
                jmp_info = {}  # d -> (mid, land, nbk0, justProm, s2W_rem_w1_mask, s2W_rem_w0_mask)
                for d in b0_dirs:
                    mid, land = jump_sq(d, b0)
                    if mid >= 0:
                        just_prom = (not bk0) and (land >= 28)
                        nbk0 = 1 if (bk0 or land >= 28) else 0
                        jmp_info[d] = (mid, land, nbk0, just_prom,
                                       s2W[(nbk0, wk1)][land],  # if jumped w0, w1 remains
                                       s2W[(nbk0, wk0)][land])  # if jumped w1, w0 remains

                # Synthesize exact Black policy (d1: 2 bits, d2: 2 bits) for every safeB (w0, w1)!
                # d1 = first move/jump dir; d2 = second jump dir if 2-jump continues!
                pi1_0 = [0] * 32
                pi1_1 = [0] * 32
                pi2_0 = [0] * 32
                pi2_1 = [0] * 32
                b0bit = 1 << b0
                for w0 in range(0 if wk0 else 4, 32):
                    if w0 == b0: continue
                    for w1 in range(0 if wk1 else 4, 32):
                        if w1 == b0 or w1 == w0: continue
                        if not ((sb_lut[w0] >> w1) & 1): continue
                        # Check jumps from b0
                        chosen = None
                        has_any_j = False
                        for d1, (mid, land, nbk0, just_prom, mask_w1, mask_w0) in jmp_info.items():
                            if land == w0 or land == w1:
                                continue
                            if mid == w0:
                                has_any_j = True
                                rem_w = w1
                                rem_mask = mask_w1
                            elif mid == w1:
                                has_any_j = True
                                rem_w = w0
                                rem_mask = mask_w0
                            else:
                                continue
                            # Check if 2nd jump over rem_w is forced (only if !just_prom)
                            cont_dirs = []
                            if not just_prom:
                                c_dirs = (0, 1, 2, 3) if nbk0 else (0, 1)
                                for d2 in c_dirs:
                                    m2, l2 = jump_sq(d2, land)
                                    if m2 == rem_w and l2 >= 0:
                                        cont_dirs.append(d2)
                            if cont_dirs:
                                # 2nd jump captures last White piece -> IMMEDIATE WIN!
                                chosen = (d1, cont_dirs[0])
                                break
                            else:
                                if (rem_mask >> rem_w) & 1:
                                    chosen = (d1, 0)
                                    break
                        if not has_any_j:
                            for d1, (nb0, _) in nb_map.items():
                                if nb0 != w0 and nb0 != w1:
                                    nbk0 = 1 if (bk0 or nb0 >= 28) else 0
                                    if (s1v2W[(nbk0, wk0, wk1)][nb0][w0] >> w1) & 1:
                                        chosen = (d1, 0)
                                        break
                        assert chosen is not None, f"1v2 {sname} b0={b0} w0={w0} w1={w1}: no safe move!"
                        cd1, cd2 = chosen
                        if cd1 & 1: pi1_0[w0] |= (1 << w1)
                        if cd1 & 2: pi1_1[w0] |= (1 << w1)
                        if cd2 & 1: pi2_0[w0] |= (1 << w1)
                        if cd2 & 2: pi2_1[w0] |= (1 << w1)

                lines.append(ite_lut_32(f"sW_{b0}", "w0", sw_lut))
                lines.append(ite_lut_32(f"sB_{b0}", "w0", sb_lut))
                lines.append(ite_lut_32(f"sBT0s_{b0}", "w1", sBT_w0_same))
                if not wk0: lines.append(ite_lut_32(f"sBT0p_{b0}", "w1", sBT_w0_prom))
                lines.append(ite_lut_32(f"sBT1s_{b0}", "w0", sBT_w1_same))
                if not wk1: lines.append(ite_lut_32(f"sBT1p_{b0}", "w0", sBT_w1_prom))
                lines.extend(nb_defs)
                lines.append(ite_lut_32(f"pi10_{b0}", "w0", pi1_0))
                lines.append(ite_lut_32(f"pi11_{b0}", "w0", pi1_1))
                lines.append(ite_lut_32(f"pi20_{b0}", "w0", pi2_0))
                lines.append(ite_lut_32(f"pi21_{b0}", "w0", pi2_1))

                # WhiteClosure on 1v2:
                # 1) White CANNOT jump lone Black piece b0 (w0 in w0_dirs, w1 in w1_dirs) -> 0#32!
                # 2) Every quiet move of w0 (in w0_dirs) lands in sBT0[w1], and of w1 (in w1_dirs) lands in sBT1[w0]!
                w0_dir_ok = "True" if wk0 else "(d == 2#2 || d == 3#2)"
                w1_dir_ok = "True" if wk1 else "(d == 2#2 || d == 3#2)"
                if wk0:
                    q0_ok = f"((q0 &&& ~~~(sBT0s_{b0} w1)) = 0#32)"
                else:
                    q0_ok = (
                        f"(((q0 &&& 0x0000000F#32) &&& ~~~(sBT0p_{b0} w1)) = 0#32 ∧ "
                        f"((q0 &&& ~~~0x0000000F#32) &&& ~~~(sBT0s_{b0} w1)) = 0#32)"
                    )
                if wk1:
                    q1_ok = f"((q1 &&& ~~~(sBT1s_{b0} w0)) = 0#32)"
                else:
                    q1_ok = (
                        f"(((q1 &&& 0x0000000F#32) &&& ~~~(sBT1p_{b0} w0)) = 0#32 ∧ "
                        f"((q1 &&& ~~~0x0000000F#32) &&& ~~~(sBT1s_{b0} w0)) = 0#32)"
                    )

                # BlackClosure on 1v2:
                b_j_terms = [f"((shDir {d}#2 (shDir {d}#2 b0bit &&& wm) &&& emp) != 0#32)" for d in b0_dirs]
                b_has_jump = " || ".join(b_j_terms)

                j_branches = []
                for d1, (mid, land, nbk0, just_prom, mask_w1, mask_w0) in jmp_info.items():
                    # If d1 == d1_const and mid in wm and land in emp:
                    #   if mid == w0 -> rem is w1 (bit w1bit), check cont over w1bit else (mask_w1 >>> w1) & 1 == 1
                    #   else (mid == w1) -> rem is w0 (bit w0bit), check cont over w0bit else (mask_w0 >>> w0) & 1 == 1
                    if just_prom:
                        after_w0 = f"(({mask_w1}#32 &&& w1bit) != 0#32)"
                        after_w1 = f"(({mask_w0}#32 &&& w0bit) != 0#32)"
                    else:
                        c_dirs = (0, 1, 2, 3) if nbk0 else (0, 1)
                        c2_ok_dir = "true" if nbk0 else "(d2 == 0#2 || d2 == 1#2)"
                        # Can jump remaining piece from `land`?
                        can_c_w1 = " || ".join(
                            f"((shDir {cd}#2 (shDir {cd}#2 {1<<land}#32 &&& w1bit) &&& ~~~({1<<land}#32 ||| w1bit)) != 0#32)"
                            for cd in c_dirs
                        )
                        can_c_w0 = " || ".join(
                            f"((shDir {cd}#2 (shDir {cd}#2 {1<<land}#32 &&& w0bit) &&& ~~~({1<<land}#32 ||| w0bit)) != 0#32)"
                            for cd in c_dirs
                        )
                        j2_w1 = f"({c2_ok_dir} && (shDir d2 (shDir d2 {1<<land}#32 &&& w1bit) &&& ~~~({1<<land}#32 ||| w1bit)) != 0#32)"
                        j2_w0 = f"({c2_ok_dir} && (shDir d2 (shDir d2 {1<<land}#32 &&& w0bit) &&& ~~~({1<<land}#32 ||| w0bit)) != 0#32)"
                        after_w0 = f"((({can_c_w1}) && ({j2_w1})) || ((!({can_c_w1})) && (({mask_w1}#32 &&& w1bit) != 0#32)))"
                        after_w1 = f"((({can_c_w0}) && ({j2_w0})) || ((!({can_c_w0})) && (({mask_w0}#32 &&& w0bit) != 0#32)))"
                    j_branches.append(
                        f"(d1 == {d1}#2 && (emp &&& {1 << land}#32) != 0#32 && "
                        f"((w0 == {mid}#5 && {after_w0}) || (w1 == {mid}#5 && {after_w1})))"
                    )
                b_jump_ok = " || ".join(j_branches) if j_branches else "false"

                q_branches = [
                    f"(d1 == {d1}#2 && (emp &&& {1 << nb0}#32) != 0#32 && ({lname} w0 &&& w1bit) != 0#32)"
                    for d1, (nb0, lname) in nb_map.items()
                ]
                b_quiet_ok = " || ".join(q_branches) if q_branches else "false"

                simp_list = ["shDir", f"sW_{b0}", f"sB_{b0}", f"sBT0s_{b0}", f"sBT1s_{b0}",
                             f"pi10_{b0}", f"pi11_{b0}", f"pi20_{b0}", f"pi21_{b0}"] + nb_names
                if not wk0: simp_list.append(f"sBT0p_{b0}")
                if not wk1: simp_list.append(f"sBT1p_{b0}")
                simp_s = ", ".join(simp_list)

                wc_name = f"wc_{sname}_b0_{b0}"
                bc_name = f"bc_{sname}_b0_{b0}"
                thms.extend([wc_name, bc_name])
                lines.append(f"""
theorem {wc_name} (w0 w1 : BitVec 5) (d : BitVec 2)
    (h1 : w0 ≠ {b0}#5) (h2 : w1 ≠ {b0}#5) (h3 : w0 ≠ w1)
    (hw0v : {w0_valid}) (hw1v : {w1_valid})
    (hsafe : (sW_{b0} w0 &&& (1#32 <<< w1)) != 0#32) :
    let b0bit := {1 << b0}#32
    let w0bit := 1#32 <<< w0
    let w1bit := 1#32 <<< w1
    let emp := ~~~(b0bit ||| w0bit ||| w1bit)
    let q0 := shDir d w0bit &&& emp
    let q1 := shDir d w1bit &&& emp
    (({w0_dir_ok}) → (shDir d (shDir d w0bit &&& b0bit) &&& emp) = 0#32 ∧ {q0_ok}) ∧
    (({w1_dir_ok}) → (shDir d (shDir d w1bit &&& b0bit) &&& emp) = 0#32 ∧ {q1_ok}) := by
  simp only [{simp_s}] at *
  bv_decide (config := {{ timeout := 60 }})

theorem {bc_name} (w0 w1 : BitVec 5)
    (h1 : w0 ≠ {b0}#5) (h2 : w1 ≠ {b0}#5) (h3 : w0 ≠ w1)
    (hw0v : {w0_valid}) (hw1v : {w1_valid})
    (hsafe : (sB_{b0} w0 &&& (1#32 <<< w1)) != 0#32) :
    let b0bit := {1 << b0}#32
    let w0bit := 1#32 <<< w0
    let w1bit := 1#32 <<< w1
    let wm := w0bit ||| w1bit
    let emp := ~~~(b0bit ||| wm)
    let d1 : BitVec 2 :=
      (if (pi11_{b0} w0 &&& w1bit) != 0#32 then 2#2 else 0#2) |||
      (if (pi10_{b0} w0 &&& w1bit) != 0#32 then 1#2 else 0#2)
    let d2 : BitVec 2 :=
      (if (pi21_{b0} w0 &&& w1bit) != 0#32 then 2#2 else 0#2) |||
      (if (pi20_{b0} w0 &&& w1bit) != 0#32 then 1#2 else 0#2)
    let anyJump := {b_has_jump}
    ((anyJump && ({b_jump_ok})) || ((!anyJump) && ({b_quiet_ok}))) = true := by
  simp only [{simp_s}] at *
  bv_decide (config := {{ timeout := 60 }})
""")
            for tn in thms:
                lines.append(f"#print axioms {tn}")
            lf = OUT_DIR / f"Stratum3pc_{sname}_c{chunk_i}.lean"
            lf.write_text("\n".join(lines) + "\n", encoding="utf-8")
            lean_tasks.append((sname, len(thms), lf))

    print(f"Generated {len(lean_tasks)} Lean 4 files for ALL 12 3-piece strata; running on 24 cores...", flush=True)
    per_stratum: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=24) as pool:
        futs = [(sname, n_thm, lf, pool.submit(run_lean_check, lf)) for sname, n_thm, lf in lean_tasks]
        for sname, n_thm, lf, fut in futs:
            fname, rc, dt, out, fbytes = fut.result()
            has_sorry = "sorryAx" in out
            has_native = "_native.native_decide" in out
            ax_lines = [ln for ln in out.splitlines() if "depends on axioms:" in ln]
            ok = (rc == 0) and (not has_sorry) and (not has_native) and (len(ax_lines) == n_thm)
            if not ok:
                print(f"FAIL {fname}: rc={rc} ax={len(ax_lines)}/{n_thm}\n{out[:1500]}", flush=True)
                return 1
            rec = per_stratum.setdefault(sname, {
                "stratum": sname,
                "piece_count": 3,
                "boards": stratum_stats[sname]["boards"],
                "safe_black_states": stratum_stats[sname]["safe_black_states"],
                "theorems_proved": 0,
                "wall_seconds_sum": 0.0,
                "lean_bytes": 0,
                "axioms_clean": True,
                "file_hashes": [],
            })
            rec["theorems_proved"] += n_thm
            rec["wall_seconds_sum"] = round(rec["wall_seconds_sum"] + dt, 3)
            rec["lean_bytes"] += fbytes
            rec["file_hashes"].append(hashlib.sha256(lf.read_bytes()).hexdigest())

    strata_list = sorted(per_stratum.values(), key=lambda r: r["stratum"])
    for r in strata_list:
        print(f"  [3pc {r['stratum']:8s}] boards={r['boards']:6,} safe={r['safe_black_states']:6,} "
              f"thms={r['theorems_proved']:3d} cpu_s={r['wall_seconds_sum']:5.1f}s axioms_clean=True", flush=True)

    summary = {
        "group": "3pc_all_12_strata",
        "strata_verified": len(strata_list),
        "total_boards": sum(r["boards"] for r in strata_list),
        "total_states": sum(r["boards"] * 2 for r in strata_list),
        "total_safe_black_states": sum(r["safe_black_states"] for r in strata_list),
        "total_theorems": sum(r["theorems_proved"] for r in strata_list),
        "axioms_clean": all(r["axioms_clean"] for r in strata_list),
        "wall_seconds": round(time.time() - t_all, 3),
        "strata": strata_list,
    }
    CERT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"ALL 12 3-piece strata Lean-verified in {summary['wall_seconds']}s "
          f"({summary['total_boards']:,} boards, {summary['total_theorems']} theorems, zero sorryAx/native_decide)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
