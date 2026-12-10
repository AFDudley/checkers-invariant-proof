#!/usr/bin/env python3
"""Lean 4 `bv_decide` full-closure verifier for ALL 4 2-piece material strata
(`1Kv1K`, `1Kv1M`, `1Mv1K`, `1Mv1M` -- 3,488 boards = 6,976 states).

Proves BOTH WhiteClosure AND BlackClosure + Safety for 100% of every 2-piece
stratum using real `bv_decide` SAT + kernel-checked LRAT (zero `sorryAx`,
zero `_native.native_decide`), handling:
  - exact king vs man direction sets (`dirsFor`),
  - exact promotion on row 7 (`0xF0000000`) for Black men and row 0
    (`0x0000000F`) for White men (cross-stratum transitions!),
  - exact mandatory capture rule (`hasAnyJump`),
  - exact terminal 0-piece win (Black captures White's lone piece) and
    rejection of White capturing Black's lone piece.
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
OUT_DIR = ROOT / ".scratch" / "full4pc" / "strata_2pc"
CERT_JSON = ROOT / ".scratch" / "full4pc" / "cert_2pc.json"
LEAN_DIR = ROOT / "lean"

# 2pc strata keys: (bm_u, bk, wm_u, wk)
STRATA_2PC = [
    ("1Kv1K", (0, 1, 0, 1)),
    ("1Kv1M", (0, 1, 1, 0)),
    ("1Mv1K", (1, 0, 0, 1)),
    ("1Mv1M", (1, 0, 1, 0)),
]

SH_MA = (0x0F0F0F0F, 0x07070707, 0x0F0F0F00, 0x07070700)
SH_SA = (4, 5, 4, 3)
SH_MB = (0x00E0E0E0, 0x00F0F0F0, 0xE0E0E0E0, 0xF0F0F0F0)
SH_SB = (3, 4, 5, 4)


def sh_dir(d: int, b: int) -> int:
    if d < 2:
        return (((b & SH_MA[d]) << SH_SA[d]) | ((b & SH_MB[d]) << SH_SB[d])) & 0xFFFFFFFF
    return (((b & SH_MA[d]) >> SH_SA[d]) | ((b & SH_MB[d]) >> SH_SB[d])) & 0xFFFFFFFF


def ite_lut_32(name: str, arg: str, arr: list[int]) -> str:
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


def main() -> int:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(TB_DUMP, "rb") as f:
        nb, n = struct.unpack("<QQ", f.read(16))
        boards = np.fromfile(f, dtype=np.uint32, count=nb * 3).reshape(nb, 3)
        cls = np.fromfile(f, dtype=np.uint8, count=n)

    # Extract exact safeB[stratum][bsq] (mask of wsq) and safeW[stratum][bsq] (mask of wsq)
    safeB: dict[str, list[int]] = {name: [0] * 32 for name, _ in STRATA_2PC}
    safeW: dict[str, list[int]] = {name: [0] * 32 for name, _ in STRATA_2PC}
    board_counts: dict[str, int] = {name: 0 for name, _ in STRATA_2PC}
    safe_counts: dict[str, int] = {name: 0 for name, _ in STRATA_2PC}

    comp_to_name = {comp: name for name, comp in STRATA_2PC}

    bm_arr, wm_arr, kg_arr = boards[:, 0], boards[:, 1], boards[:, 2]
    for b in range(nb):
        bm, wm, kg = int(bm_arr[b]), int(wm_arr[b]), int(kg_arr[b])
        if (bm | wm).bit_count() != 2:
            continue
        comp = ((bm & ~kg).bit_count(), (bm & kg).bit_count(),
                (wm & ~kg).bit_count(), (wm & kg).bit_count())
        name = comp_to_name.get(comp)
        if name is None:
            continue
        bsq = bm.bit_length() - 1
        wsq = wm.bit_length() - 1
        board_counts[name] += 1
        if cls[b * 2] != 2:
            safeB[name][bsq] |= (1 << wsq)
            safe_counts[name] += 1
        if cls[b * 2 + 1] != 1:
            safeW[name][bsq] |= (1 << wsq)
            safe_counts[name] += 1

    # Synthesize exact 2-bit policy direction (piD0[bsq], piD1[bsq] bitmasks over wsq)
    # for EVERY safe Black-turn board in each 2pc stratum!
    piD0: dict[str, list[int]] = {name: [0] * 32 for name, _ in STRATA_2PC}
    piD1: dict[str, list[int]] = {name: [0] * 32 for name, _ in STRATA_2PC}

    for name, (bm_u, bk, wm_u, wk) in STRATA_2PC:
        b_is_king = bk == 1
        w_is_king = wk == 1
        b_dirs = (0, 1, 2, 3) if b_is_king else (0, 1)
        prom_name = ("1Kv1K" if w_is_king else "1Kv1M")
        for bsq in range(32):
            if not b_is_king and bsq >= 28:
                continue
            for wsq in range(32):
                if bsq == wsq or (not w_is_king and wsq < 4):
                    continue
                if not ((safeB[name][bsq] >> wsq) & 1):
                    continue
                bbit = 1 << bsq
                wbit = 1 << wsq
                emp = (~(bbit | wbit)) & 0xFFFFFFFF
                # Check if Black has any jump
                jump_dirs = [d for d in b_dirs if (sh_dir(d, sh_dir(d, bbit) & wbit) & emp) != 0]
                if jump_dirs:
                    chosen_d = jump_dirs[0]  # captures lone White piece -> immediate Black win!
                else:
                    chosen_d = -1
                    for d in b_dirs:
                        nb_bit = sh_dir(d, bbit) & emp
                        if nb_bit == 0:
                            continue
                        nbsq = nb_bit.bit_length() - 1
                        target_stratum = prom_name if (not b_is_king and nbsq >= 28) else name
                        if (safeW[target_stratum][nbsq] >> wsq) & 1:
                            chosen_d = d
                            break
                    assert chosen_d >= 0, f"no safe move for {name} bsq={bsq} wsq={wsq}"
                if chosen_d & 1:
                    piD0[name][bsq] |= (1 << wsq)
                if chosen_d & 2:
                    piD1[name][bsq] |= (1 << wsq)

    # Emit one Lean file per 2pc stratum (4 files verified in parallel via bv_decide!)
    header = """import Std.Tactic.BVDecide

def shDir (d : BitVec 2) (b : BitVec 32) : BitVec 32 :=
  if d == 0#2 then ((b &&& 0x0F0F0F0F#32) <<< 4) ||| ((b &&& 0x00E0E0E0#32) <<< 3)
  else if d == 1#2 then ((b &&& 0x07070707#32) <<< 5) ||| ((b &&& 0x00F0F0F0#32) <<< 4)
  else if d == 2#2 then ((b &&& 0x0F0F0F00#32) >>> 4) ||| ((b &&& 0xE0E0E0E0#32) >>> 5)
  else ((b &&& 0x07070700#32) >>> 3) ||| ((b &&& 0xF0F0F0F0#32) >>> 4)
"""
    # Shared safeB/safeW LUT definitions (needed for cross-stratum promotions: 1Mv1M->1Kv1M, 1Mv1K->1Kv1K, 1Kv1M->1Kv1K)
    lut_defs = []
    for sname, _ in STRATA_2PC:
        lut_defs.append(ite_lut_32(f"sB_{sname}", "bsq", safeB[sname]))
        lut_defs.append(ite_lut_32(f"sW_{sname}", "bsq", safeW[sname]))
    lut_block = "\n".join(lut_defs)

    lean_files = []
    for name, (bm_u, bk, wm_u, wk) in STRATA_2PC:
        b_is_king = bk == 1
        w_is_king = wk == 1
        b_prom_name = "1Kv1K" if w_is_king else "1Kv1M"
        w_prom_name = "1Kv1K" if b_is_king else "1Mv1K"

        b_valid_hyp = "True" if b_is_king else "(bsq < 28#5)"
        w_valid_hyp = "True" if w_is_king else "(wsq >= 4#5)"

        # White legal direction condition
        w_dir_cond = "True" if w_is_king else "(d == 2#2 || d == 3#2)"
        # White quiet landing validity: if !w_is_king and landing in row 0 (0x0000000F), check sB_{w_prom_name} else sB_{name}
        if w_is_king:
            w_quiet_check = f"((land &&& ~~~(sB_{name} bsq)) = 0#32)"
        else:
            w_quiet_check = (
                f"(((land &&& 0x0000000F#32) &&& ~~~(sB_{w_prom_name} bsq)) = 0#32 ∧ "
                f"((land &&& ~~~0x0000000F#32) &&& ~~~(sB_{name} bsq)) = 0#32)"
            )

        # Black legal jump check across Black's allowed directions
        if b_is_king:
            b_has_jump = (
                "((shDir 0#2 (shDir 0#2 bm &&& wm) &&& emp) != 0#32 || "
                "(shDir 1#2 (shDir 1#2 bm &&& wm) &&& emp) != 0#32 || "
                "(shDir 2#2 (shDir 2#2 bm &&& wm) &&& emp) != 0#32 || "
                "(shDir 3#2 (shDir 3#2 bm &&& wm) &&& emp) != 0#32)"
            )
            b_dir_ok = "True"
        else:
            b_has_jump = (
                "((shDir 0#2 (shDir 0#2 bm &&& wm) &&& emp) != 0#32 || "
                "(shDir 1#2 (shDir 1#2 bm &&& wm) &&& emp) != 0#32)"
            )
            b_dir_ok = "(d == 0#2 || d == 1#2)"

        # For Black quiet move to new square bit `nbBit`, check membership in sW_{target}[nbsq] via
        # `((sW_target_T wsq &&& nbBit) != 0#32)`!
        # WAIT A SECOND! Transpose sW[nbsq] (bit wsq) -> sWT[wsq] (bit nbsq) so checking
        # "nbBit lands on a safe nbsq for this wsq" is a SINGLE bitmask AND `(sWT wsq &&& nbBit) != 0#32`!!
        sWT_same = [0] * 32
        sWT_prom = [0] * 32
        for bsq2 in range(32):
            for wsq2 in range(32):
                if (safeW[name][bsq2] >> wsq2) & 1:
                    sWT_same[wsq2] |= (1 << bsq2)
                if (safeW[b_prom_name][bsq2] >> wsq2) & 1:
                    sWT_prom[wsq2] |= (1 << bsq2)

        if b_is_king:
            b_quiet_safe = f"((nbBit &&& sWT_{name} wsq) != 0#32)"
            extra_luts = ite_lut_32(f"sWT_{name}", "wsq", sWT_same)
            extra_simp = f"sWT_{name}"
        else:
            b_quiet_safe = (
                f"((((nbBit &&& 0xF0000000#32) &&& sWT_{b_prom_name}_for_{name} wsq) != 0#32) ∨ "
                f"(((nbBit &&& ~~~0xF0000000#32) &&& sWT_{name} wsq) != 0#32))"
            )
            extra_luts = (
                ite_lut_32(f"sWT_{name}", "wsq", sWT_same) + "\n" +
                ite_lut_32(f"sWT_{b_prom_name}_for_{name}", "wsq", sWT_prom)
            )
            extra_simp = f"sWT_{name}, sWT_{b_prom_name}_for_{name}"

        pi_luts = (
            ite_lut_32(f"piD0_{name}", "bsq", piD0[name]) + "\n" +
            ite_lut_32(f"piD1_{name}", "bsq", piD1[name])
        )

        simp_names = ", ".join(
            ["shDir"] + [f"sB_{s}" for s, _ in STRATA_2PC] + [f"sW_{s}" for s, _ in STRATA_2PC] +
            [f"piD0_{name}", f"piD1_{name}", extra_simp]
        )

        lean_src = f"""{header}
{lut_block}
{extra_luts}
{pi_luts}

-- Complete WhiteClosure over ALL boards in 2-piece stratum {name}
theorem white_closure_{name} (bsq wsq : BitVec 5) (d : BitVec 2)
    (hne : bsq ≠ wsq)
    (hbv : {b_valid_hyp})
    (hwv : {w_valid_hyp})
    (hd : {w_dir_cond})
    (hsafe : ((sW_{name} bsq >>> wsq) &&& 1#32) = 1#32) :
    let bm := 1#32 <<< bsq
    let wm := 1#32 <<< wsq
    let emp := ~~~(bm ||| wm)
    let land := shDir d wm &&& emp
    -- White cannot capture Black's lone piece (would be a Black loss):
    (shDir d (shDir d wm &&& bm) &&& emp) = 0#32 ∧
    -- Every legal quiet White move lands in Safe_Black (same or promoted 2pc stratum):
    {w_quiet_check} := by
  simp only [{simp_names}] at *
  bv_decide

-- Complete BlackClosure + Safety over ALL boards in 2-piece stratum {name}
theorem black_closure_{name} (bsq wsq : BitVec 5)
    (hne : bsq ≠ wsq)
    (hbv : {b_valid_hyp})
    (hwv : {w_valid_hyp})
    (hsafe : ((sB_{name} bsq >>> wsq) &&& 1#32) = 1#32) :
    let bm := 1#32 <<< bsq
    let wm := 1#32 <<< wsq
    let emp := ~~~(bm ||| wm)
    let b0 := ((piD0_{name} bsq >>> wsq) &&& 1#32) == 1#32
    let b1 := ((piD1_{name} bsq >>> wsq) &&& 1#32) == 1#32
    let d : BitVec 2 := (if b1 then 2#2 else 0#2) ||| (if b0 then 1#2 else 0#2)
    let anyJump := {b_has_jump}
    let jumpLand := shDir d (shDir d bm &&& wm) &&& emp
    let nbBit := shDir d bm &&& emp
    {b_dir_ok} ∧
    (if anyJump then jumpLand != 0#32
     else nbBit != 0#32 ∧ {b_quiet_safe}) := by
  simp only [{simp_names}] at *
  bv_decide

#print axioms white_closure_{name}
#print axioms black_closure_{name}
"""
        lf = OUT_DIR / f"Stratum2pc_{name}.lean"
        lf.write_text(lean_src, encoding="utf-8")
        lean_files.append((name, lf))

    results = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = [(name, lf, pool.submit(run_lean_check, lf)) for name, lf in lean_files]
        for name, lf, fut in futs:
            fname, rc, dt, out, fbytes = fut.result()
            has_sorry = "sorryAx" in out
            has_native = "_native.native_decide" in out
            ax_lines = [ln for ln in out.splitlines() if "depends on axioms:" in ln]
            ok = (rc == 0) and (not has_sorry) and (not has_native) and (len(ax_lines) == 2)
            print(f"  [2pc {name:6s}] boards={board_counts[name]:4d} safe={safe_counts[name]:4d} "
                  f"rc={rc} time={dt:.2f}s axioms_clean={ok} ({len(ax_lines)} thms)", flush=True)
            if not ok:
                print("FAIL OUTPUT:\n", out[:1200])
                return 1
            results.append({
                "stratum": name,
                "piece_count": 2,
                "boards": board_counts[name],
                "safe_black_states": safe_counts[name],
                "theorems_proved": 2,
                "wall_seconds": round(dt, 3),
                "axioms_clean": True,
                "lean_bytes": fbytes,
                "sha256": hashlib.sha256(lf.read_bytes()).hexdigest(),
            })

    summary = {
        "group": "2pc_all_4_strata",
        "strata_verified": len(results),
        "total_boards": sum(r["boards"] for r in results),
        "total_states": sum(r["boards"] * 2 for r in results),
        "total_safe_black_states": sum(r["safe_black_states"] for r in results),
        "total_theorems": sum(r["theorems_proved"] for r in results),
        "axioms_clean": all(r["axioms_clean"] for r in results),
        "wall_seconds": round(time.time() - t_all, 3),
        "strata": results,
    }
    CERT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"ALL 4 2-piece strata Lean-verified in {summary['wall_seconds']}s "
          f"({summary['total_boards']} boards, {summary['total_theorems']} theorems, zero sorryAx/native_decide)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
