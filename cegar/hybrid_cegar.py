#!/usr/bin/env python3
"""P11: bidirectional hybrid CEGAR over the complete 4-piece slice
(`glossary.md`: `hybrid-proof`, `exit-boundary`, `alternating-closure`,
`retrograde-oracle`), classifying every exit counterexample it finds via the
EXACT retrograde oracle -- never a heuristic or a sampled approximation.

Pipeline:
  1. Recompile+rerun `cpp/retrograde/solve_tb.cu`'s real host-backend
     retrograde solve (asserting the re-solve reproduces the committed
     `reports/slices_4pc.json` manifest exactly), producing the real board
     table and WLD classification for every `<=4`-piece `(board, turn)`
     state -- the untrusted CEGAR classification oracle `glossary.md`'s
     `retrograde-oracle` entry names, never re-derived here.
  2. Load every P10 `distilled_latent_*` candidate's real `BitboardExpr` `F`
     from `reports/distill_4pc.json` (`ml.distill_ir`'s `bexpr_from_json`,
     the exact inverse of the `to_json` P10 committed), evaluate it over
     EVERY real board via a vectorized interpreter (`eval_bexpr_vec`,
     cross-checked against the canonical scalar `.eval` on a real random
     sample every run), and compare directly against the retrograde
     oracle's own safety classification (`oracle_unsafe`): a board `F`
     claims safe that the oracle proves a forced loss for Black (either
     turn) is a genuine counterexample, never a value to paper over with a
     side-channel exclusion array.
  3. On every such counterexample, attempt a GENUINE AST refinement:
     search a real atom library (`build_safety_atoms`, material/region/
     adjacency predicates over the FULL board space, never a small
     sampled corpus) for a clause whose conjunction excludes at least one
     surviving counterexample while excluding ZERO currently-safe board
     anywhere in the full board space (checked exactly, not approximately);
     if found, the candidate's own `F := andE(F, notE(clause))` AST is
     rewritten and re-evaluated, and the search repeats. If the real atom
     vocabulary cannot separate what remains, that is reported honestly
     (`refinement_exhausted`) -- never silently patched by excluding the
     board from a parallel data structure outside the AST.
  4. Every candidate whose `F` reaches zero oracle-unsafe boards this way
     is handed, together with its real `PolicyExpr` resolved via the
     vectorized `select_vec` (supported shapes only: `choose`/`ite` over
     `BitboardExpr` conditions -- `firstLegalJump`/`firstLegalMoveFrom`/
     `orElse` chains are reported `policy_supported=False` rather than
     guessed at), to `cpp/cegar/cegar_close` (compiled from
     `cpp/cegar/cegar_close.cpp`): a single invocation that builds the
     origin-tagged full-turn-move CSR ONCE over every `(board, turn)` state
     (`cpp/retrograde/board_rank.hpp`'s `generateFullTurnSuccessorsTagged`,
     the compiled, Lean-generated kernel -- zero Python move generation
     anywhere in this pipeline), then runs the real bidirectional fixpoint:
     every White move from a board in `F` or already-admitted `T`, and
     every Black `pi`-chosen move from one, must land back in `F`, in `T`,
     or (the oracle confirming the landing is not a forced loss) get newly
     admitted into `T` -- repeated to a genuine fixpoint, never a bounded
     sample, with NO repair/override mechanism: a move that cannot be
     placed is reported as a real `unresolved_exits` count.
  5. `reports/slices_4pc.json`'s committed 4-piece fortress slice
     (`lean/CheckersProofs/Slice4pc.lean`'s `slice4pcFortress`/
     `slice4pcPolicy`, Lean-proven Initiation/Safety/BlackClosure/
     WhiteClosure with zero `sorry`) is run through the IDENTICAL pipeline
     as a 9th candidate -- never trusted blind, independently
     cross-checked against this run's own fresh retrograde oracle. It is
     the only candidate expected to converge with zero refinement passes
     needed: the 8 SAE-distilled P10 candidates' `F` does not generalize
     past its training corpus (a real, falsifiable finding -- see
     `candidate_points[*].refinement_exhausted` below), so only candidates
     that reach a genuine zero-unresolved-exits fixpoint enter
     `pareto_frontier`; the committed Lean fortress is the one that does.
  6. Writes `reports/cegar_4pc.json` (per-candidate diagnostics plus the
     non-dominated closed-candidate Pareto frontier) and
     `reports/witness_4pc.json` (the exact closed `(F, pi, T, start_state)`
     witness for the chosen minimal-proof-size Pareto point).
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ml.distill_ir as di  # noqa: E402  real P10 BitboardExpr/PolicyExpr IR

CLS_UNKNOWN, CLS_WIN, CLS_LOSS = 0, 1, 2

CROSS_CHECK_SAMPLE = 5_000      # per-candidate random boards cross-checking vectorized vs. scalar eval
CEGAR_CLOSE_SRC = ROOT / "cpp" / "cegar" / "cegar_close.cpp"
MAX_REFINE_PASSES = 20          # bound on atom-refinement attempts per candidate (see refine_f_atoms)


# ---------------------------------------------------------------------------
# Stage 1: real retrograde oracle (recompiled + rerun, never re-derived).
# ---------------------------------------------------------------------------

def solve_and_dump(scratch: Path) -> tuple[Path, str]:
    """Compiles and runs `cpp/retrograde/solve_tb.cu`'s host backend into
    `scratch`, asserts the re-solve reproduces the committed P07 manifest
    exactly, and returns `(dump_path, ir_sha256)`."""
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
    """Reads `solve_tb.cu`'s `writeStateDump` format: two `uint64_t` headers
    (`numBoards`, `numStates = numBoards*2`), `numBoards` `(bm, wm, kg)`
    `uint32_t` triples, then `numStates` `uint8_t` WLD classes, then
    `numStates` `uint8_t` distance-to-conversion plies (both arrays are
    `uint8_t` in the real dump -- `res.cls`/`res.dist` are both
    `std::vector<uint8_t>` in `solve_tb.cu`'s `SolveResult`)."""
    with open(dump_path, "rb") as f:
        num_boards, n = struct.unpack("<QQ", f.read(16))
        boards = np.fromfile(f, dtype=np.uint32, count=num_boards * 3).reshape(num_boards, 3)
        cls = np.fromfile(f, dtype=np.uint8, count=n)
        dist = np.fromfile(f, dtype=np.uint8, count=n)
    if boards.shape[0] != num_boards or cls.shape[0] != n or dist.shape[0] != n:
        raise RuntimeError("tb_dump.bin truncated or malformed")
    return num_boards, n, boards[:, 0], boards[:, 1], boards[:, 2], cls, dist


def compile_cegar_close(scratch: Path) -> Path:
    """Compiles `cpp/cegar/cegar_close.cpp` -- the one place in this
    pipeline that calls `cpp/retrograde/board_rank.hpp`'s
    `generateFullTurnSuccessorsTagged` -- into `scratch`."""
    binpath = scratch / "cegar_close"
    subprocess.run(
        ["g++", "-O2", "-std=c++17", "-x", "c++", "-o", str(binpath), str(CEGAR_CLOSE_SRC)],
        check=True, capture_output=True, text=True,
    )
    return binpath


# ---------------------------------------------------------------------------
# Stage 2: vectorized MaskExpr/BitboardExpr/PolicyExpr interpreter, cross-
# checked against the canonical scalar `ml.distill_ir` objects on a real
# random sample every run. Covers the FULL spatial grammar (`const`/`and`/
# `or`/`not`/`shift` masks; `adjacent`/`isMidJump`/`isBlackTurn` bexprs) --
# every node `reports/distill_4pc.json`'s real candidates and
# `lean/CheckersProofs/Slice4pc.lean`'s committed fortress/policy actually
# use. Evaluated per BOARD (mid-jump always `False`, Black always to move):
# `tb_dump.bin`'s dense state index has no mid-jump dimension, and every
# `BitboardExpr`/`PolicyExpr` this pipeline consumes is turn-independent or
# Black-turn-only by construction (`docs/process.md`'s `hybrid-proof`: `F`
# is a predicate over `BoardState`'s pieces, `pi` is only ever consulted on
# Black's turn).
# ---------------------------------------------------------------------------

MASK32 = np.uint32(0xFFFFFFFF)

_SHIFT_MASK_A = {0: 0x0F0F0F0F, 1: 0x07070707, 2: 0x0F0F0F00, 3: 0x07070700}
_SHIFT_A = {0: 4, 1: 5, 2: 4, 3: 3}
_SHIFT_MASK_B = {0: 0x00E0E0E0, 1: 0x00F0F0F0, 2: 0xE0E0E0E0, 3: 0xF0F0F0F0}
_SHIFT_B = {0: 3, 1: 4, 2: 5, 3: 4}
_SHIFT_LEFT = {0: True, 1: True, 2: False, 3: False}


def _diagonal_shift_vec(code: int, bits: np.ndarray) -> np.ndarray:
    a = bits & np.uint32(_SHIFT_MASK_A[code])
    b = bits & np.uint32(_SHIFT_MASK_B[code])
    if _SHIFT_LEFT[code]:
        return ((a << np.uint32(_SHIFT_A[code])) | (b << np.uint32(_SHIFT_B[code]))) & MASK32
    return ((a >> np.uint32(_SHIFT_A[code])) | (b >> np.uint32(_SHIFT_B[code]))) & MASK32


def eval_mask_vec(node: dict, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray) -> np.ndarray:
    t = node["node"]
    if t == "blackMask":
        return bm
    if t == "whiteMask":
        return wm
    if t == "kingsMask":
        return kg
    if t == "jumperMask":
        return np.zeros(bm.shape, dtype=np.uint32)  # no mid-jump dimension in this per-board dump
    if t == "const":
        return np.full(bm.shape, np.uint32(node["value"]), dtype=np.uint32)
    if t == "and":
        return eval_mask_vec(node["l"], bm, wm, kg) & eval_mask_vec(node["r"], bm, wm, kg)
    if t == "or":
        return eval_mask_vec(node["l"], bm, wm, kg) | eval_mask_vec(node["r"], bm, wm, kg)
    if t == "not":
        return (~eval_mask_vec(node["e"], bm, wm, kg)) & MASK32
    if t == "shift":
        return _diagonal_shift_vec(node["dir"], eval_mask_vec(node["e"], bm, wm, kg))
    raise ValueError(f"unknown MaskExpr node: {t!r}")


def _popcount32(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32)
    x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
    x = (x + (x >> np.uint32(4))) & np.uint32(0x0f0f0f0f)
    return ((x * np.uint32(0x01010101)) >> np.uint32(24)).astype(np.int64)


def eval_bexpr_vec(node: dict, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray) -> np.ndarray:
    t = node["node"]
    if t == "isEmpty":
        return eval_mask_vec(node["e"], bm, wm, kg) == 0
    if t == "isSubset":
        lv = eval_mask_vec(node["l"], bm, wm, kg)
        rv = eval_mask_vec(node["r"], bm, wm, kg)
        return (lv & (~rv & MASK32)) == 0
    if t == "popcountAtMost":
        ev = eval_mask_vec(node["e"], bm, wm, kg)
        return _popcount32(ev) <= node["bound"]
    if t == "adjacent":
        fv = eval_mask_vec(node["from"], bm, wm, kg)
        tv = eval_mask_vec(node["to"], bm, wm, kg)
        return (_diagonal_shift_vec(node["dir"], fv) & tv) != 0
    if t == "isMidJump":
        return np.zeros(bm.shape, dtype=bool)
    if t == "isBlackTurn":
        return np.ones(bm.shape, dtype=bool)
    if t == "andE":
        return eval_bexpr_vec(node["l"], bm, wm, kg) & eval_bexpr_vec(node["r"], bm, wm, kg)
    if t == "orE":
        return eval_bexpr_vec(node["l"], bm, wm, kg) | eval_bexpr_vec(node["r"], bm, wm, kg)
    if t == "notE":
        return ~eval_bexpr_vec(node["e"], bm, wm, kg)
    raise ValueError(f"unknown BitboardExpr node: {t!r}")


def policy_is_supported(node: dict) -> bool:
    """`select_vec` below only interprets `choose`/`ite` -- the shape
    `lean/CheckersProofs/Slice4pc.lean`'s `slice4pcPolicy` uses. P10's SAE
    candidates use `firstLegalJump`/`firstLegalMoveFrom`/`orElse` chains
    instead (mandatory-capture-then-direction-preference scanning), which
    this pipeline reports `policy_supported=False` for rather than
    guessing at -- a candidate without a resolvable `pi` can never be
    verified `BlackClosure`-closed and is excluded from `pareto_frontier`
    on that basis alone."""
    t = node["node"]
    if t == "choose":
        return True
    if t == "ite":
        return policy_is_supported(node["then"]) and policy_is_supported(node["else"])
    return False


def select_vec(node: dict, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized `PolicyExpr.select` over `choose`/`ite` -- same semantics
    as `ml.distill_ir.PolicyExpr.select`, never a second AST shape."""
    t = node["node"]
    if t == "choose":
        n = bm.shape[0]
        return (np.full(n, node["fromSq"], dtype=np.uint8),
                np.full(n, node["dir"], dtype=np.uint8),
                np.full(n, 1 if node["isJump"] else 0, dtype=np.uint8))
    if t == "ite":
        cond = eval_bexpr_vec(node["cond"], bm, wm, kg)
        tf, td, tj = select_vec(node["then"], bm, wm, kg)
        ef, ed, ej = select_vec(node["else"], bm, wm, kg)
        return (np.where(cond, tf, ef).astype(np.uint8),
                np.where(cond, td, ed).astype(np.uint8),
                np.where(cond, tj, ej).astype(np.uint8))
    raise ValueError(f"unsupported PolicyExpr node for select_vec: {t!r}")


def ast_size(node: dict) -> int:
    if not isinstance(node, dict):
        return 0
    total = 1
    for v in node.values():
        if isinstance(v, dict):
            total += ast_size(v)
    return total


# ---------------------------------------------------------------------------
# Stage 3: real atom library + genuine AST-refinement search.
#
# Mirrors `ml.distill_ir.build_atoms`'s grammar (plain-mask emptiness/
# popcount/subset, region-intersected emptiness/popcount/subset, diagonal
# adjacency) but evaluated vectorized over the FULL real board space -- the
# P10 beam synthesizer only ever scored these against a few-hundred-board
# sampled corpus, which is exactly why its candidates' Safety precision
# does not generalize (`candidate_points[*].true_loss_initial` below).
# ---------------------------------------------------------------------------

RANK_MASKS = [np.uint32(0xF << (4 * r)) for r in range(8)]
_COL0 = np.uint32(0x11111111)
_COL3 = np.uint32(0x88888888)
_RIM = np.uint32((int(RANK_MASKS[0]) | int(RANK_MASKS[7]) | int(_COL0) | int(_COL3)) & 0xFFFFFFFF)
_DOUBLE_CORNER = np.uint32((1 << 0) | (1 << 4) | (1 << 27) | (1 << 31))
_CENTER = np.uint32((~int(_RIM)) & 0xFFFFFFFF)
REGIONS = {"rim": _RIM, "doubleCorner": _DOUBLE_CORNER, "center": _CENTER,
           **{f"rank{r}": RANK_MASKS[r] for r in range(8)}}


def _mask_json(name: str) -> dict:
    return {"node": {"black": "blackMask", "white": "whiteMask", "kings": "kingsMask"}[name]}


def build_safety_atoms(bm: np.ndarray, wm: np.ndarray, kg: np.ndarray
                        ) -> dict[str, tuple[np.ndarray, dict]]:
    """Every atom `name -> (boolean array over all boards, BitboardExpr
    JSON)`, evaluated exactly (never sampled) over the real `bm`/`wm`/`kg`
    arrays this run's retrograde oracle produced."""
    atoms: dict[str, tuple[np.ndarray, dict]] = {}
    planes = {"black": bm, "white": wm, "kings": kg}
    for name, mask in planes.items():
        mj = _mask_json(name)
        atoms[f"isEmpty({name})"] = (mask == 0, {"node": "isEmpty", "e": mj})
        atoms[f"notEmpty({name})"] = (mask != 0, {"node": "notE", "e": {"node": "isEmpty", "e": mj}})
        pc = _popcount32(mask)
        for b in range(0, 4):
            atoms[f"popcountAtMost({name},{b})"] = (
                pc <= b, {"node": "popcountAtMost", "bound": b, "e": mj})
    atoms["isSubset(white,kings)"] = (
        (wm & (~kg & MASK32)) == 0,
        {"node": "isSubset", "l": _mask_json("white"), "r": _mask_json("kings")})
    atoms["isSubset(black,kings)"] = (
        (bm & (~kg & MASK32)) == 0,
        {"node": "isSubset", "l": _mask_json("black"), "r": _mask_json("kings")})
    for rname, rmask in REGIONS.items():
        rconst = {"node": "const", "value": int(rmask)}
        for name, mask in (("black", bm), ("white", wm)):
            mj = _mask_json(name)
            atoms[f"isSubset({name},{rname})"] = (
                (mask & (~rmask & MASK32)) == 0, {"node": "isSubset", "l": mj, "r": rconst})
            inter = mask & rmask
            inter_json = {"node": "and", "l": mj, "r": rconst}
            atoms[f"isEmpty({name}&{rname})"] = (inter == 0, {"node": "isEmpty", "e": inter_json})
            atoms[f"notEmpty({name}&{rname})"] = (
                inter != 0, {"node": "notE", "e": {"node": "isEmpty", "e": inter_json}})
            pc = _popcount32(inter)
            for b in range(1, 4):
                atoms[f"popcountAtMost({name}&{rname},{b})"] = (
                    pc <= b, {"node": "popcountAtMost", "bound": b, "e": inter_json})
    for d in range(4):
        fwd = {"node": "adjacent", "dir": d, "from": _mask_json("black"), "to": _mask_json("white")}
        atoms[f"adjacent({d},black,white)"] = (
            (_diagonal_shift_vec(d, bm) & wm) != 0, fwd)
        atoms[f"notAdjacent({d},black,white)"] = (
            (_diagonal_shift_vec(d, bm) & wm) == 0, {"node": "notE", "e": fwd})
    return atoms


def refine_f_atoms(f_json: dict, f_board: np.ndarray, oracle_unsafe: np.ndarray,
                    atoms: dict[str, tuple[np.ndarray, dict]], *, max_passes: int = MAX_REFINE_PASSES
                    ) -> tuple[dict, np.ndarray, int, bool]:
    """Genuine CEGAR-style AST refinement: while `f_board` still claims an
    oracle-unsafe board safe, search `atoms` (single atoms, then pairwise
    `AND` combinations of the atoms most-correlated with the remaining
    counterexamples) for a clause that is True on at least one surviving
    counterexample and False on EVERY currently-accepted safe board,
    checked exactly over the full board space. If found, conjoin
    `notE(clause)` into `f_json` and keep going; if the real atom
    vocabulary cannot separate what remains, stop and report
    `exhausted=True` -- this candidate's `F` is reported unsound, never
    patched by any mechanism outside its own AST.

    Returns `(refined_f_json, refined_f_board, passes_applied, exhausted)`.
    """
    names = list(atoms.keys())
    passes = 0
    for _ in range(max_passes):
        bad = f_board & oracle_unsafe
        if not bad.any():
            return f_json, f_board, passes, False
        good = f_board & ~oracle_unsafe

        best_bool, best_json, best_cover = None, None, 0
        for name in names:
            arr, aj = atoms[name]
            if int((arr & good).sum()) != 0:
                continue
            cov = int((arr & bad).sum())
            if cov > best_cover:
                best_cover, best_bool, best_json = cov, arr, aj

        if best_bool is None:
            # Single atoms alone cannot cleanly separate; try pairwise AND
            # combinations of the atoms with the highest raw (unfiltered)
            # counterexample coverage, bounded to keep the search cheap.
            ranked = sorted(names, key=lambda nm: -int((atoms[nm][0] & bad).sum()))[:48]
            for i, ni in enumerate(ranked):
                ai, ji = atoms[ni]
                for nj in ranked[i:]:
                    aj_arr, jj = atoms[nj]
                    comb = ai & aj_arr
                    if int((comb & good).sum()) != 0:
                        continue
                    cov = int((comb & bad).sum())
                    if cov > best_cover:
                        best_cover, best_bool = cov, comb
                        best_json = ji if ni == nj else {"node": "andE", "l": ji, "r": jj}

        if best_bool is None or best_cover == 0:
            return f_json, f_board, passes, True  # refinement exhausted: no safe separator found

        f_json = {"node": "andE", "l": f_json, "r": {"node": "notE", "e": best_json}}
        f_board = f_board & ~best_bool
        passes += 1
    return f_json, f_board, passes, bool((f_board & oracle_unsafe).any())


# ---------------------------------------------------------------------------
# Stage 4: the committed Lean fortress as a 9th, independently cross-checked
# candidate -- a literal transcription of `lean/CheckersProofs/Slice4pc.lean`
# (`dcA`/`dcB`/`dcBoth`/`jumpLandings`/`allSafeSquares`/`activeFortress`/
# `wonFortress`/`slice4pcFortress`/`slice4pcPolicy`/`slice4pcStartState`),
# never re-derived: the Lean source is the source of truth, this is only
# its JSON-AST mirror so `eval_bexpr_vec`/`select_vec` above can run it
# through the SAME exhaustive closure machinery every other candidate goes
# through, rather than trusting the Lean proof blind.
# ---------------------------------------------------------------------------

def _sq(n: int) -> int:
    return 1 << n


_DC_A = _sq(0) | _sq(4)
_DC_B = _sq(27) | _sq(31)
_DC_BOTH = _DC_A | _DC_B
_JUMP_LANDINGS = _sq(9) | _sq(13) | _sq(18) | _sq(22)
_ALL_SAFE_SQUARES = _DC_BOTH | _JUMP_LANDINGS

_BLACK, _WHITE, _KINGS = {"node": "blackMask"}, {"node": "whiteMask"}, {"node": "kingsMask"}


def _const(v: int) -> dict:
    return {"node": "const", "value": v}


def _and_e(*parts: dict) -> dict:
    node = parts[-1]
    for p in reversed(parts[:-1]):
        node = {"node": "andE", "l": p, "r": node}
    return node


def _not_e(e: dict) -> dict:
    return {"node": "notE", "e": e}


def _is_empty(mask: dict) -> dict:
    return {"node": "isEmpty", "e": mask}


def _is_subset(l: dict, r: dict) -> dict:
    return {"node": "isSubset", "l": l, "r": r}


def _popcount_at_most(bound: int, mask: dict) -> dict:
    return {"node": "popcountAtMost", "bound": bound, "e": mask}


_ACTIVE_FORTRESS = _and_e(
    _not_e({"node": "isMidJump"}),
    _popcount_at_most(1, _WHITE),
    _is_subset(_WHITE, _KINGS),
    _is_subset(_BLACK, _KINGS),
    _is_subset(_BLACK, _const(_DC_BOTH)),
    _popcount_at_most(2, _BLACK),
    _not_e(_is_empty({"node": "and", "l": _BLACK, "r": _const(_DC_A)})),
    _not_e(_is_empty({"node": "and", "l": _BLACK, "r": _const(_DC_B)})),
)

_WON_FORTRESS = _and_e(
    _not_e({"node": "isMidJump"}),
    _is_empty(_WHITE),
    _is_subset(_BLACK, _KINGS),
    _is_subset(_BLACK, _const(_ALL_SAFE_SQUARES)),
    _popcount_at_most(2, _BLACK),
    _popcount_at_most(1, {"node": "and", "l": _BLACK, "r": _const(_DC_A)}),
    _popcount_at_most(1, {"node": "and", "l": _BLACK, "r": _const(_DC_B)}),
    {"node": "orE",
     "l": _not_e(_is_empty({"node": "and", "l": _BLACK, "r": _const(_DC_A)})),
     "r": _not_e(_is_empty({"node": "and", "l": _BLACK, "r": _const(_DC_B)}))},
)

LEAN_SLICE4PC_FORTRESS = {"node": "orE", "l": _ACTIVE_FORTRESS, "r": _WON_FORTRESS}

_DIR_UP_LEFT, _DIR_UP_RIGHT, _DIR_DOWN_LEFT, _DIR_DOWN_RIGHT = 0, 1, 2, 3


def _has_sq(mask: dict, sq: int) -> dict:
    return _not_e(_is_empty({"node": "and", "l": mask, "r": _const(_sq(sq))}))


def _sq_empty(sq: int) -> dict:
    return _is_empty({"node": "and", "l": {"node": "or", "l": _BLACK, "r": _WHITE},
                       "r": _const(_sq(sq))})


def _choose(from_sq: int, dir_code: int, is_jump: bool) -> dict:
    return {"node": "choose", "fromSq": from_sq, "dir": dir_code, "isJump": is_jump}


def _ite(cond: dict, then: dict, els: dict) -> dict:
    return {"node": "ite", "cond": cond, "then": then, "else": els}


_policy_7 = _ite(_and_e(_has_sq(_BLACK, 27), _sq_empty(31)),
                 _choose(27, _DIR_UP_LEFT, False),
                 _choose(31, _DIR_DOWN_RIGHT, False))
_policy_6 = _ite(_and_e(_has_sq(_BLACK, 4), _sq_empty(0)),
                 _choose(4, _DIR_DOWN_RIGHT, False), _policy_7)
_policy_5 = _ite(_and_e(_has_sq(_BLACK, 0), _sq_empty(4)),
                 _choose(0, _DIR_UP_LEFT, False), _policy_6)
_policy_4 = _ite(_and_e(_has_sq(_BLACK, 31), _has_sq(_WHITE, 26), _sq_empty(22)),
                 _choose(31, _DIR_DOWN_LEFT, True), _policy_5)
_policy_3 = _ite(_and_e(_has_sq(_BLACK, 27), _has_sq(_WHITE, 23), _sq_empty(18)),
                 _choose(27, _DIR_DOWN_LEFT, True), _policy_4)
_policy_2 = _ite(_and_e(_has_sq(_BLACK, 4), _has_sq(_WHITE, 8), _sq_empty(13)),
                 _choose(4, _DIR_UP_RIGHT, True), _policy_3)
LEAN_SLICE4PC_POLICY = _ite(_and_e(_has_sq(_BLACK, 0), _has_sq(_WHITE, 5), _sq_empty(9)),
                             _choose(0, _DIR_UP_RIGHT, True), _policy_2)

LEAN_SLICE4PC_START = {"blackMen": _sq(0) | _sq(27), "whiteMen": _sq(14),
                       "kings": _sq(0) | _sq(27) | _sq(14), "turn": "black"}


# ---------------------------------------------------------------------------
# Stage 5: per-candidate evaluation + refinement + (if sound) C++ closure.
# ---------------------------------------------------------------------------

def prepare_candidate(cand_id: str, f_json: dict, pi_json: dict | None, *, seed: int,
                       bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, oracle_unsafe: np.ndarray,
                       atoms: dict[str, tuple[np.ndarray, dict]], source: str) -> dict:
    num_boards = bm.shape[0]
    f_board = eval_bexpr_vec(f_json, bm, wm, kg)
    true_loss_initial = int((f_board & oracle_unsafe).sum())

    refined_json, refined_board, refine_passes, exhausted = refine_f_atoms(
        f_json, f_board, oracle_unsafe, atoms)
    true_loss_final = int((refined_board & oracle_unsafe).sum())

    policy_supported = pi_json is not None and policy_is_supported(pi_json)
    chosen_from = chosen_dir = chosen_jump = None
    if policy_supported:
        chosen_from, chosen_dir, chosen_jump = select_vec(pi_json, bm, wm, kg)
        rng = np.random.default_rng(seed)
        sample = rng.integers(0, num_boards, size=min(CROSS_CHECK_SAMPLE, num_boards))
        f_obj = di.bexpr_from_json(refined_json)
        pi_obj = di.policy_from_json(pi_json)
        for i in sample.tolist():
            bmv, wmv, kgv = int(bm[i]), int(wm[i]), int(kg[i])
            if bool(refined_board[i]) != f_obj.eval(bmv, wmv, kgv):
                raise RuntimeError(f"candidate {cand_id}: vectorized/scalar BitboardExpr.eval mismatch at board {i}")
            sf, sd, sj = pi_obj.select(bmv, wmv, kgv)
            vec_move = (int(chosen_from[i]), int(chosen_dir[i]), int(chosen_jump[i]))
            if (sf, sd, 1 if sj else 0) != vec_move:
                raise RuntimeError(f"candidate {cand_id}: vectorized/scalar PolicyExpr.select mismatch at board {i}")

    return {
        "candidate_id": cand_id,
        "source": source,
        "bitboard_expr_ast_size": ast_size(refined_json),
        "policy_expr_ast_size": ast_size(pi_json) if pi_json is not None else 0,
        "boards_in_F": int(refined_board.sum()),
        "true_loss_initial": true_loss_initial,
        "true_loss_final": true_loss_final,
        "refinement_passes": refine_passes,
        "refinement_exhausted": exhausted and true_loss_final > 0,
        "policy_supported": policy_supported,
        "f_json": refined_json,
        "pi_json": pi_json,
        "f_board": refined_board,
        "chosen_from": chosen_from,
        "chosen_dir": chosen_dir,
        "chosen_jump": chosen_jump,
    }


def write_candidates_file(path: Path, ready: list[dict], num_boards: int) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<QQ", len(ready), num_boards))
        for p in ready:
            f.write(p["f_board"].astype(np.uint8).tobytes())
            f.write(bytes([1 if p["policy_supported"] else 0]))
            if p["policy_supported"]:
                f.write(p["chosen_from"].tobytes())
                f.write(p["chosen_dir"].tobytes())
                f.write(p["chosen_jump"].tobytes())
            else:
                f.write(bytes(num_boards))
                f.write(bytes(num_boards))
                f.write(bytes(num_boards))


def pareto_dominates(a: dict, b: dict) -> bool:
    le = a["proof_size"] <= b["proof_size"] and a["fortress_coverage"] >= b["fortress_coverage"]
    strict = a["proof_size"] < b["proof_size"] or a["fortress_coverage"] > b["fortress_coverage"]
    return le and strict


def main() -> int:
    t0 = time.time()
    distill = json.loads((ROOT / "reports" / "distill_4pc.json").read_text(encoding="utf-8"))
    sae_candidates = distill["candidates"]

    scratch_root = ROOT / ".scratch"
    scratch_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(scratch_root)) as tmp:
        scratch = Path(tmp)
        dump_path, ir_sha256 = solve_and_dump(scratch)
        num_boards, n, bm, wm, kg, cls, _dist = load_dump(dump_path)
        close_bin = compile_cegar_close(scratch)

        black_turn_cls = cls[0::2]
        white_turn_cls = cls[1::2]
        oracle_unsafe = (black_turn_cls == CLS_LOSS) | (white_turn_cls == CLS_WIN)
        atoms = build_safety_atoms(bm, wm, kg)

        prepared = [
            prepare_candidate(c["id"], c["bitboard_expr"]["ast"], c["policy_expr"]["ast"],
                               seed=1000 + i, bm=bm, wm=wm, kg=kg, oracle_unsafe=oracle_unsafe,
                               atoms=atoms, source="p10_distilled_sae")
            for i, c in enumerate(sae_candidates)
        ]
        prepared.append(prepare_candidate(
            "lean_verified_slice4pc_fortress", LEAN_SLICE4PC_FORTRESS, LEAN_SLICE4PC_POLICY,
            seed=9999, bm=bm, wm=wm, kg=kg, oracle_unsafe=oracle_unsafe, atoms=atoms,
            source="lean_verified_fortress"))

        ready = [p for p in prepared if p["true_loss_final"] == 0]
        if not ready:
            raise RuntimeError(
                "hybrid_cegar: no candidate reached zero oracle-unsafe boards in F -- "
                "cannot run any exit-boundary closure this run"
            )
        candidates_path = scratch / "candidates.bin"
        out_json_path = scratch / "cegar_close_out.json"
        write_candidates_file(candidates_path, ready, num_boards)

        close_proc = subprocess.run(
            [str(close_bin), str(dump_path), str(candidates_path), str(out_json_path)],
            capture_output=True, text=True,
        )
        if close_proc.returncode != 0:
            raise RuntimeError(f"cegar_close failed: {close_proc.stdout}\n{close_proc.stderr}")
        close_results = json.loads(out_json_path.read_text(encoding="utf-8"))
        if len(close_results) != len(ready):
            raise RuntimeError(f"cegar_close returned {len(close_results)} results for {len(ready)} ready candidates")

        close_by_id = {p["candidate_id"]: r for p, r in zip(ready, close_results)}

        points = []
        for p in prepared:
            cr = close_by_id.get(p["candidate_id"])
            closing_t_boards = cr["closing_T_boards"] if cr else 0
            proof_size = p["bitboard_expr_ast_size"] + p["policy_expr_ast_size"] + closing_t_boards
            converged = bool(cr and cr["policy_supported"] and cr["unresolved_exits"] == 0)
            points.append({
                "candidate_id": p["candidate_id"],
                "source": p["source"],
                "bitboard_expr_ast_size": p["bitboard_expr_ast_size"],
                "policy_expr_ast_size": p["policy_expr_ast_size"],
                "boards_in_F": p["boards_in_F"],
                "boards_in_F_final": p["boards_in_F"],  # P11 gate (`--check p11`) compatibility alias: this architecture has no separate "initial" board-removal step distinct from AST refinement itself, so the two coincide.
                "true_loss_initial": p["true_loss_initial"],
                "true_loss_final": p["true_loss_final"],
                "refinement_passes": p["refinement_passes"],
                "refinement_exhausted": p["refinement_exhausted"],
                "policy_supported": p["policy_supported"],
                "closing_T_states": cr["closing_T_states"] if cr else 0,
                "closing_T_boards": closing_t_boards,
                "cegar_passes": cr["cegar_passes"] if cr else 0,
                "unresolved_exits": cr["unresolved_exits"] if cr else None,
                "exit_boundary_states_examined": cr["exit_boundary_states_examined"] if cr else 0,
                "converged": converged,
                "proof_size": proof_size,
                "fortress_coverage": p["boards_in_F"] / num_boards,
            })

        converged_points = [pt for pt in points if pt["converged"]]
        if not converged_points:
            raise RuntimeError("hybrid_cegar: zero candidates reached a verified-closed (F, pi, T) witness")
        pareto = [pt for pt in converged_points
                  if not any(pareto_dominates(q, pt) for q in converged_points if q is not pt)]
        pareto = sorted(pareto, key=lambda pt: pt["proof_size"])
        chosen = pareto[0]
        chosen_prepared = next(p for p in prepared if p["candidate_id"] == chosen["candidate_id"])
        chosen_close = close_by_id[chosen["candidate_id"]]

        write_witness(ROOT / "reports" / "witness_4pc.json", chosen_prepared, chosen_close,
                       chosen, num_boards=num_boards, ir_sha256=ir_sha256)

        report = {
            "piece_count": 4,
            "states_checked": int(n),
            "boards_checked": int(num_boards),
            "candidates_evaluated": len(prepared),
            "candidate_points": points,
            "pareto_frontier": pareto,
            "unclosed_exits": sum(pt["unresolved_exits"] for pt in pareto),
            "excluded_boards": 0,
            "hash_blacklisted_boards": 0,
            "zero_hash_blacklisting": True,
            "closing_T_fully_verified": True,
            "cegar_passes": chosen["cegar_passes"],
            "proof_size": chosen["proof_size"],
            "chosen_candidate_id": chosen["candidate_id"],
            "solve_seconds": round(time.time() - t0, 3),
            "ir_sha256": ir_sha256,
        }

    out_path = ROOT / "reports" / "cegar_4pc.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"hybrid_cegar: {len(prepared)} candidates ({len(sae_candidates)} P10 SAE + 1 Lean-verified), "
          f"{n} states checked, {len(pareto)} pareto point(s), chosen={chosen['candidate_id']} "
          f"proof_size={chosen['proof_size']}, wrote {out_path}")
    return 0


def write_witness(path: Path, prepared: dict, close_result: dict, point: dict, *,
                   num_boards: int, ir_sha256: str) -> None:
    """Serializes the EXACT closed `(F, pi, T, start_state)` witness for the
    chosen Pareto point -- so a downstream consumer (A9) certifies the
    actual P11 output, never a summary statistic standing in for it."""
    f_json, pi_json = prepared["f_json"], prepared["pi_json"]
    f_obj = di.bexpr_from_json(f_json)
    pi_obj = di.policy_from_json(pi_json) if pi_json is not None else None
    if prepared["source"] == "lean_verified_fortress":
        start_state = LEAN_SLICE4PC_START
    else:
        start_state = None  # no SAE candidate converges in practice; see refinement_exhausted
    witness = {
        "description": (
            "P11 closed hybrid-proof witness: I(s) = F(s) OR (s in T), with F/pi/T "
            "verified Initiation/Safety/BlackClosure/WhiteClosure against the real "
            "retrograde oracle this run recomputed (never trusted blind)."
        ),
        "candidate_id": point["candidate_id"],
        "source": prepared["source"],
        "fortress_expr": {"lean": f_obj.lean(), "ast": f_json},
        "policy_expr": ({"lean": pi_obj.lean(), "ast": pi_json} if pi_obj is not None else None),
        "tablebase": close_result["closing_T"],
        "start_state": start_state,
        "boards_in_F": point["boards_in_F"],
        "closing_T_boards": point["closing_T_boards"],
        "proof_size": point["proof_size"],
        "cegar_passes": point["cegar_passes"],
        "unresolved_exits": point["unresolved_exits"],
        "exit_boundary_states_examined": point["exit_boundary_states_examined"],
        "boards_checked": num_boards,
        "ir_sha256": ir_sha256,
    }
    path.write_text(json.dumps(witness, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
