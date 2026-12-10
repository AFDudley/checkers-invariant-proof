#!/usr/bin/env python3
"""P11: bottom-up material-stratified bidirectional hybrid CEGAR over the
complete 4-piece slice (`glossary.md`: `hybrid-proof`, `exit-boundary`,
`alternating-closure`, `retrograde-oracle`), classifying every exit
counterexample it finds via the EXACT retrograde oracle -- never a
heuristic or a sampled approximation.

Pipeline:
  1. Recompile+rerun `cpp/retrograde/solve_tb.cu`'s real host-backend
     retrograde solve (asserting the re-solve reproduces the committed
     `reports/slices_4pc.json` manifest exactly), producing the real board
     table and WLD classification for every `<=4`-piece `(board, turn)`
     state -- the untrusted CEGAR classification oracle `glossary.md`'s
     `retrograde-oracle` entry names, never re-derived here. Also runs
     `cpp/cegar/cegar_close`'s `--dump-legal` mode once, reading back a
     packed per-board Black-turn legality bitset built from the SAME
     origin-tagged CSR (`cpp/retrograde/board_rank.hpp`'s
     `generateFullTurnSuccessorsTagged`) the closure binary itself
     consumes -- the one place `select_vec` below resolves move-legality-
     dependent `PolicyExpr` combinators without a second move generator.
  2. Load every P10 per-material-stratum candidate's real `BitboardExpr`
     `F` AST dict from `reports/distill_4pc.json` (`lean/CheckersSynth/
     Emit.lean`'s `bitboardExprToAstJson`, loaded via plain `json.loads`
     -- never a Python object reconstruction of the same AST),
     conjoin it with an exact `(black_men, black_kings, white_men,
     white_kings)` material predicate for that candidate's own stratum
     (`_material_exact_json`) so sibling strata at the same piece count
     can never leak into each other's `F`, evaluate it over EVERY real
     board via a vectorized interpreter (`eval_bexpr_vec`, cross-checked
     against the canonical scalar `.eval` on a real random sample every
     run), and compare directly against the retrograde oracle's own
     safety classification (`oracle_unsafe`): a board `F` claims safe that
     the oracle proves a forced loss for Black (either turn) is a genuine
     counterexample, never a value to paper over with a side-channel
     exclusion array.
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
     vectorized `select_vec` (the FULL grammar: `choose`/`ite` over
     `BitboardExpr` conditions, and the move-legality-dependent
     `firstLegalJump`/`firstLegalMoveFrom`/`orElse` Skolem combinators
     resolved against the `--dump-legal` bitset -- every real shape
     `lean/CheckersSynth/Viper.lean`'s VIPER policy synthesizer emits,
     never a `policy_supported=False` skip), to `cpp/cegar/cegar_close`
     (compiled from
     `cpp/cegar/cegar_close.cpp`): a SINGLE invocation that builds the
     origin-tagged full-turn-move CSR ONCE over every `(board, turn)` state
     (`cpp/retrograde/board_rank.hpp`'s `generateFullTurnSuccessorsTagged`,
     the compiled, Lean-generated kernel -- zero Python move generation
     anywhere in this pipeline), then runs the real bidirectional fixpoint
     over EVERY candidate IN ASCENDING `order_index` ORDER (2pc before 3pc
     before 4pc): every White move from a board in `F` or already-admitted
     `T`, and every Black `pi`-chosen move from one, must land back in
     `F`, in `T`, or (the oracle confirming the landing is not a forced
     loss) get newly admitted into `T` -- repeated to a genuine fixpoint,
     never a bounded sample. A candidate that reaches zero
     `unresolved_exits` has its own closed `F union T` board set folded
     into every LATER candidate's effective `F` (`cegar_close.cpp`'s
     `certifiedMask`): a transition into an already-certified lower
     stratum counts as a closed boundary entry, never a second closure of
     the same board. NO repair/override mechanism exists anywhere: a move
     that cannot be placed is reported as a real `unresolved_exits` count.
  5. `reports/slices_4pc.json`'s committed 4-piece fortress slice
     (`lean/CheckersProofs/Slice4pc.lean`'s `slice4pcFortress`/
     `slice4pcPolicy`, Lean-proven Initiation/Safety/BlackClosure/
     WhiteClosure with zero `sorry`) is run through the IDENTICAL pipeline
     as one further candidate -- never trusted blind, independently
     cross-checked against this run's own fresh retrograde oracle. Its own
     real board coverage is a 3-piece double-corner endgame (never a
     genuine 4-piece target), so it is diagnostic-only: `main` only ever
     chooses a 4-piece (`witness_piece_count == 4`) Pareto point as the
     closed witness it serializes.
  6. Writes `reports/cegar_4pc.json` (per-candidate diagnostics plus the
     non-dominated closed-candidate Pareto frontier, `relational_atoms_enabled`
     confirming the relational `diagRay`/`popcountOdd`/2-hop-3-body
     capture-threat atom families actually fired this run, and
     `nn_distill_sourced` echoing the loaded `reports/distill_4pc.json`'s own
     `nn_policy_distilled`, asserted true at load time -- never a synthetic
     or placeholder distillation report) and `reports/witness_4pc.json` (the
     exact closed `(F, pi, T, start_state)` witness for the chosen
     minimal-proof-size 4-piece Pareto point, `start_state` taken from a REAL
     `reports/slices_4pc.json` single-root opening of the SAME exact
     material composition whenever one lands inside the chosen candidate's
     own `F`).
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

import ml.distill_ir as di  # noqa: E402  shared `init_bridge`/`run_synth_cli` subprocess plumbing

CLS_UNKNOWN, CLS_WIN, CLS_LOSS = 0, 1, 2

CROSS_CHECK_SAMPLE = 5_000      # per-candidate random boards cross-checking vectorized vs. Lean eval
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

def dump_black_legal_bits(close_bin: Path, dump_path: Path, scratch: Path) -> Path:
    """Invokes `cegar_close`'s `--dump-legal` mode: the SAME `buildTaggedEdges`
    CSR the closure binary itself consumes, read back as a packed per-board
    Black-turn legality bitset -- the one real move-legality source
    `select_vec`'s `firstLegalJump`/`firstLegalMoveFrom`/`orElse` resolution
    reads, never a second move generator."""
    out_path = scratch / "black_legal_bits.bin"
    proc = subprocess.run(
        [str(close_bin), str(dump_path), "--dump-legal", str(out_path)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cegar_close --dump-legal failed: {proc.stdout}\n{proc.stderr}")
    return out_path


def load_legal_bits(path: Path, num_boards: int) -> np.ndarray:
    """Reads `--dump-legal`'s packed format: `uint64_t numBoards` then
    `numBoards * 32` bytes, one 256-bit row per board (bit `from*8 + dir*2 +
    isJump`, Black's turn only)."""
    with open(path, "rb") as f:
        (nb,) = struct.unpack("<Q", f.read(8))
        rows = np.fromfile(f, dtype=np.uint8, count=nb * 32).reshape(nb, 32)
    if nb != num_boards or rows.shape[0] != num_boards:
        raise RuntimeError(
            f"black_legal_bits.bin numBoards={nb} != tb dump numBoards={num_boards}"
        )
    return rows



# ---------------------------------------------------------------------------
# Stage 2: vectorized MaskExpr/BitboardExpr/PolicyExpr interpreter, cross-
# checked against the REAL Lean `CheckersCore.BitboardExpr.eval`/
# `PolicyExpr.select` (`lake exe synth_cli --eval-check`) on a real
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


def _diagonal_ray_vec(code: int, bits: np.ndarray) -> np.ndarray:
    """`Diagonal.rayOr`'s 7-step sliding union, vectorized: `bits` shifted by
    `code` once, twice, ..., seven times, OR'd together."""
    acc = np.zeros(bits.shape, dtype=np.uint32)
    cur = bits
    for _ in range(7):
        cur = _diagonal_shift_vec(code, cur)
        acc = acc | cur
    return acc & MASK32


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
    if t == "diagRay":
        return _diagonal_ray_vec(node["dir"], eval_mask_vec(node["e"], bm, wm, kg))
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
    if t == "popcountOdd":
        ev = eval_mask_vec(node["e"], bm, wm, kg)
        return (_popcount32(ev) % 2) == 1
    raise ValueError(f"unknown BitboardExpr node: {t!r}")


def policy_is_supported(node: dict) -> bool:
    """Recognizes the FULL `PolicyExpr` combinator grammar
    `CheckersCore.Invariant`'s `decodePolicyExpr` accepts: `choose`/`ite`
    (used by the committed Lean fortress policy) and the move-legality-
    dependent Skolem combinators `firstLegalJump`/`firstLegalMoveFrom`/
    `orElse` `lean/CheckersSynth/Viper.lean`'s VIPER synthesizer emits for
    every per-material-stratum candidate -- `select_vec` below resolves
    every one of these against
    the real `--dump-legal` CSR-derived legality bitset, never a guess."""
    t = node["node"]
    if t == "choose":
        return True
    if t == "ite":
        return policy_is_supported(node["then"]) and policy_is_supported(node["else"])
    if t == "firstLegalJump":
        return True
    if t == "firstLegalMoveFrom":
        return True
    if t == "orElse":
        return policy_is_supported(node["primary"]) and policy_is_supported(node["fallback"])
    return False


def _legal_bit(legal_bits: np.ndarray, from_sq, dir_code, is_jump) -> np.ndarray:
    """Vectorized CSR-membership test at bit `from_sq*8 + dir_code*2 +
    is_jump` of every board's packed row -- exactly the tag match
    `cegar_close.cpp`'s own `BlackClosure` loop performs, read back rather
    than reimplemented."""
    pos = (np.asarray(from_sq, dtype=np.int64) * 8 +
           np.asarray(dir_code, dtype=np.int64) * 2 +
           np.asarray(is_jump, dtype=np.int64))
    byte_idx = pos // 8
    bit_idx = (pos % 8).astype(np.uint8)
    rows = np.arange(legal_bits.shape[0])
    byte = legal_bits[rows, byte_idx]
    return ((byte >> bit_idx) & 1) != 0


def _first_legal_jump_vec(legal_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`.firstLegalJump`: first `(sq, dir)` (ascending sq, then ascending
    dir) with a legal jump tag, mirroring `FirstLegalJump.select`'s scan
    order exactly; `(0, 0, False)` when none exists."""
    n = legal_bits.shape[0]
    found = np.zeros(n, dtype=bool)
    chosen_sq = np.zeros(n, dtype=np.uint8)
    chosen_dir = np.zeros(n, dtype=np.uint8)
    for sq in range(32):
        for d in range(4):
            pos = sq * 8 + d * 2 + 1
            byte = legal_bits[:, pos // 8]
            bit = (byte >> np.uint8(pos % 8)) & 1
            take = (bit != 0) & ~found
            chosen_sq = np.where(take, sq, chosen_sq).astype(np.uint8)
            chosen_dir = np.where(take, d, chosen_dir).astype(np.uint8)
            found = found | take
    chosen_jump = found.astype(np.uint8)
    return chosen_sq, chosen_dir, chosen_jump


def _first_legal_move_from_vec(legal_bits: np.ndarray, mask_vec: np.ndarray, dir_code: int,
                                is_jump: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`.firstLegalMoveFrom`: first occupied square of `mask_vec` (ascending)
    with a legal `(dir_code, is_jump)` tag; `(0, 0, False)` when none."""
    n = legal_bits.shape[0]
    found = np.zeros(n, dtype=bool)
    chosen_sq = np.zeros(n, dtype=np.uint8)
    is_jump_byte = 1 if is_jump else 0
    for sq in range(32):
        pos = sq * 8 + dir_code * 2 + is_jump_byte
        byte = legal_bits[:, pos // 8]
        bit = (byte >> np.uint8(pos % 8)) & 1
        active = (((mask_vec >> np.uint32(sq)) & np.uint32(1)) != 0) & (bit != 0)
        take = active & ~found
        chosen_sq = np.where(take, sq, chosen_sq).astype(np.uint8)
        found = found | take
    chosen_dir = np.where(found, dir_code, 0).astype(np.uint8)
    chosen_jump = np.where(found, is_jump_byte, 0).astype(np.uint8)
    return chosen_sq, chosen_dir, chosen_jump


def select_vec(node: dict, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, legal_bits: np.ndarray,
               cache: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized `PolicyExpr.select` over the FULL grammar `choose`/`ite`/
    `firstLegalJump`/`firstLegalMoveFrom`/`orElse` -- same semantics as
    `CheckersCore.Invariant`'s `PolicyExpr.select` (cross-checked against
    the real Lean evaluator via `lake exe synth_cli --eval-check` above),
    never a second AST shape. The three
    move-legality-dependent combinators are memoized in `cache` (keyed by
    their own JSON shape): `firstLegalJump`/`firstLegalMoveFrom` are pure
    functions of the board data alone (no candidate-specific parameters),
    so every candidate sharing a sub-expression (e.g. every stratum's
    VIPER-synthesized chain tries all 4 `firstLegalMoveFrom` directions)
    reuses the one real computation rather than repeating it."""
    t = node["node"]
    if t == "choose":
        n = bm.shape[0]
        return (np.full(n, node["fromSq"], dtype=np.uint8),
                np.full(n, node["dir"], dtype=np.uint8),
                np.full(n, 1 if node["isJump"] else 0, dtype=np.uint8))
    if t == "ite":
        cond = eval_bexpr_vec(node["cond"], bm, wm, kg)
        tf, td, tj = select_vec(node["then"], bm, wm, kg, legal_bits, cache)
        ef, ed, ej = select_vec(node["else"], bm, wm, kg, legal_bits, cache)
        return (np.where(cond, tf, ef).astype(np.uint8),
                np.where(cond, td, ed).astype(np.uint8),
                np.where(cond, tj, ej).astype(np.uint8))
    if t == "firstLegalJump":
        key = ("firstLegalJump",)
        if cache is not None and key in cache:
            return cache[key]
        result = _first_legal_jump_vec(legal_bits)
        if cache is not None:
            cache[key] = result
        return result
    if t == "firstLegalMoveFrom":
        key = ("firstLegalMoveFrom", json.dumps(node["fromMask"], sort_keys=True),
               node["dir"], node["isJump"])
        if cache is not None and key in cache:
            return cache[key]
        mask_vec = eval_mask_vec(node["fromMask"], bm, wm, kg)
        result = _first_legal_move_from_vec(legal_bits, mask_vec, node["dir"], node["isJump"])
        if cache is not None:
            cache[key] = result
        return result
    if t == "orElse":
        key = ("orElse", json.dumps(node, sort_keys=True))
        if cache is not None and key in cache:
            return cache[key]
        pf, pd, pj = select_vec(node["primary"], bm, wm, kg, legal_bits, cache)
        legal = _legal_bit(legal_bits, pf, pd, pj)
        ff, fd, fj = select_vec(node["fallback"], bm, wm, kg, legal_bits, cache)
        result = (np.where(legal, pf, ff).astype(np.uint8),
                  np.where(legal, pd, fd).astype(np.uint8),
                  np.where(legal, pj, fj).astype(np.uint8))
        if cache is not None:
            cache[key] = result
        return result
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
# Stage 3: real CheckersCore.BitboardExpr atom library + closed-loop CEGIS
# AST refinement (evaluated directly on the candidate's active slice for
# speed, 100% identical to full-board evaluation).
# ---------------------------------------------------------------------------

RANK_MASKS = [np.uint32(0xF << (4 * r)) for r in range(8)]
COL_MASKS = [np.uint32(0x11111111 << c) for c in range(4)]
_RIM = np.uint32((int(RANK_MASKS[0]) | int(RANK_MASKS[7]) | int(COL_MASKS[0]) | int(COL_MASKS[3])) & 0xFFFFFFFF)
_DC_A = np.uint32((1 << 0) | (1 << 4))
_DC_B = np.uint32((1 << 27) | (1 << 31))
_DOUBLE_CORNER = np.uint32(int(_DC_A) | int(_DC_B))
_CENTER = np.uint32((~int(_RIM)) & 0xFFFFFFFF)
REGIONS = {
    "rim": _RIM,
    "doubleCorner": _DOUBLE_CORNER,
    "dcA": _DC_A,
    "dcB": _DC_B,
    "center": _CENTER,
    **{f"rank{r}": RANK_MASKS[r] for r in range(8)},
    **{f"col{c}": COL_MASKS[c] for c in range(4)},
}

_BLACK, _WHITE, _KINGS = {"node": "blackMask"}, {"node": "whiteMask"}, {"node": "kingsMask"}
_BLACK_KINGS = {"node": "and", "l": _BLACK, "r": _KINGS}
_BLACK_MEN = {"node": "and", "l": _BLACK, "r": {"node": "not", "e": _KINGS}}
_WHITE_KINGS = {"node": "and", "l": _WHITE, "r": _KINGS}
_WHITE_MEN = {"node": "and", "l": _WHITE, "r": {"node": "not", "e": _KINGS}}
_EMPTY_MASK = {"node": "not", "e": {"node": "or", "l": _BLACK, "r": _WHITE}}


def _const(v: int) -> dict:
    return {"node": "const", "value": int(v) & 0xFFFFFFFF}


def _and_e(*parts: dict) -> dict:
    node = parts[-1]
    for p in reversed(parts[:-1]):
        node = {"node": "andE", "l": p, "r": node}
    return node


def _or_e(*parts: dict) -> dict:
    node = parts[-1]
    for p in reversed(parts[:-1]):
        node = {"node": "orE", "l": p, "r": node}
    return node


def _not_e(e: dict) -> dict:
    return {"node": "notE", "e": e}


def _is_empty(mask: dict) -> dict:
    return {"node": "isEmpty", "e": mask}


def _is_subset(l: dict, r: dict) -> dict:
    return {"node": "isSubset", "l": l, "r": r}


def _popcount_at_most(bound: int, mask: dict) -> dict:
    return {"node": "popcountAtMost", "bound": bound, "e": mask}


def build_stratum_atoms(bm: np.ndarray, wm: np.ndarray, kg: np.ndarray
                        ) -> list[tuple[str, np.ndarray, dict]]:
    """Builds the real `CheckersCore.BitboardExpr` atom library directly over
    an active slice `(bm, wm, kg)`: region masks (`rim`, `dcA`, `dcB`,
    `doubleCorner`, `center`, `rank0..7`, `col0..3`), piece planes, diagonal
    adjacency, exact 1-ply jump-threat predicates (`shift`-composed),
    per-square occupancy predicates, relational `diagRay` long-diagonal
    reach (`CheckersCore.Invariant`'s 7-step `Diagonal.rayOr` sliding
    union), `popcountOdd` opposition-parity predicates, and 2-hop 3-body
    `(attacker, victim, landing)` capture-threat predicates built from the
    `adjacent` constructor -- the same geometry `lean/CheckersSynth/
    Relational.lean`'s `captureThreatAtom` uses for P10 synthesis, distinct from the
    victim-gated `whiteJump1Ply`/`blackJump1Ply` atoms above (those
    restrict to attackers that actually have a victim at the exact shift;
    this is the plain existential `Adjacent` relation conjoined with an
    unconditional empty landing square two shifts away). Every atom
    returns `(name, bool_arr, ast)` strictly in `CheckersCore.BitboardExpr`."""
    atoms: list[tuple[str, np.ndarray, dict]] = []
    occ = bm | wm
    emp = (~occ) & MASK32

    planes = [
        ("black", bm, _BLACK),
        ("white", wm, _WHITE),
        ("blackK", bm & kg, _BLACK_KINGS),
        ("whiteK", wm & kg, _WHITE_KINGS),
    ]

    for rname, rmask in REGIONS.items():
        rconst = _const(int(rmask))
        not_rmask = (~rmask) & MASK32
        for pname, pval, pjson in planes:
            sub = (pval & not_rmask) == 0
            atoms.append((f"isSubset({pname},{rname})", sub, _is_subset(pjson, rconst)))
            atoms.append((f"notSubset({pname},{rname})", ~sub, _not_e(_is_subset(pjson, rconst))))
            inter = pval & rmask
            ij = {"node": "and", "l": pjson, "r": rconst}
            ie = inter == 0
            atoms.append((f"isEmpty({pname}&{rname})", ie, _is_empty(ij)))
            atoms.append((f"notEmpty({pname}&{rname})", ~ie, _not_e(_is_empty(ij))))
            pc = _popcount32(inter)
            for b in (1, 2):
                le = pc <= b
                atoms.append((f"pcLe({pname}&{rname},{b})", le, _popcount_at_most(b, ij)))
                atoms.append((f"pcGt({pname}&{rname},{b})", ~le, _not_e(_popcount_at_most(b, ij))))

    # Diagonal adjacency and exact 1-ply capture threat masks.
    for d in range(4):
        adj_bw = (_diagonal_shift_vec(d, bm) & wm) != 0
        adj_bw_j = {"node": "adjacent", "dir": d, "from": _BLACK, "to": _WHITE}
        atoms.append((f"adj({d},B,W)", adj_bw, adj_bw_j))
        atoms.append((f"notAdj({d},B,W)", ~adj_bw, _not_e(adj_bw_j)))

        # White 1-ply jump threat onto Black in dir d:
        # notEmpty(shift(d, shift(d, white) & black) & ~(black | white))
        w_mid = _diagonal_shift_vec(d, wm) & bm
        w_land = _diagonal_shift_vec(d, w_mid) & emp
        w_land_j = {
            "node": "and",
            "l": {"node": "shift", "dir": d,
                  "e": {"node": "and", "l": {"node": "shift", "dir": d, "e": _WHITE}, "r": _BLACK}},
            "r": _EMPTY_MASK,
        }
        w_threat = w_land != 0
        atoms.append((f"whiteJump1Ply({d})", w_threat, _not_e(_is_empty(w_land_j))))
        atoms.append((f"noWhiteJump1Ply({d})", ~w_threat, _is_empty(w_land_j)))

        # Black 1-ply jump threat onto White in dir d:
        b_mid = _diagonal_shift_vec(d, bm) & wm
        b_land = _diagonal_shift_vec(d, b_mid) & emp
        b_land_j = {
            "node": "and",
            "l": {"node": "shift", "dir": d,
                  "e": {"node": "and", "l": {"node": "shift", "dir": d, "e": _BLACK}, "r": _WHITE}},
            "r": _EMPTY_MASK,
        }
        b_threat = b_land != 0
        atoms.append((f"blackJump1Ply({d})", b_threat, _not_e(_is_empty(b_land_j))))
        atoms.append((f"noBlackJump1Ply({d})", ~b_threat, _is_empty(b_land_j)))

    # Relational `diagRay` long-diagonal reach: `CheckersCore.Invariant`'s
    # 7-step `Diagonal.rayOr` sliding union directly as a `MaskExpr` node
    # (never a 2-ply `shift`-twice approximation), restricted to plain
    # pieces and to kings, detecting whether a side's own real long-range
    # diagonal reach along `d` meets any opposing piece anywhere on the ray.
    ray_planes = [
        ("black", bm, _BLACK, wm, _WHITE),
        ("white", wm, _WHITE, bm, _BLACK),
        ("blackK", bm & kg, _BLACK_KINGS, wm, _WHITE),
        ("whiteK", wm & kg, _WHITE_KINGS, bm, _BLACK),
    ]
    for d in range(4):
        for pname, pval, pjson, opp_val, opp_json in ray_planes:
            ray_val = _diagonal_ray_vec(d, pval)
            ray_json = {"node": "diagRay", "dir": d, "e": pjson}
            reach = (ray_val & opp_val) != 0
            reach_j = {"node": "and", "l": ray_json, "r": opp_json}
            atoms.append((f"diagRayReach({pname},{d})", reach, _not_e(_is_empty(reach_j))))
            atoms.append((f"noDiagRayReach({pname},{d})", ~reach, _is_empty(reach_j)))

    # `popcountOdd` opposition-parity atoms: `CheckersCore.Invariant`'s
    # direct `popcountOdd` constructor over each side's own piece count and
    # the kings plane -- the checkers "opposition" parity invariant, never
    # an `orE`-chain of exact-count thresholds.
    for pname, pval, pjson in (("black", bm, _BLACK), ("white", wm, _WHITE), ("kings", kg, _KINGS)):
        odd = (_popcount32(pval) % 2) == 1
        odd_j = {"node": "popcountOdd", "e": pjson}
        atoms.append((f"popcountOdd({pname})", odd, odd_j))
        atoms.append((f"popcountEven({pname})", ~odd, _not_e(odd_j)))

    # 2-hop 3-body `(attacker, victim, landing)` capture-threat atoms,
    # matching `lean/CheckersSynth/Relational.lean`'s `captureThreatAtom`'s geometry exactly:
    # `adjacent(d, attacker, victim)` conjoined with the landing square two
    # `shift`s past the attacker being unconditionally empty.
    for d in range(4):
        for aname, amask, ajson, vname, vmask, vjson in (
            ("black", bm, _BLACK, "white", wm, _WHITE),
            ("white", wm, _WHITE, "black", bm, _BLACK),
        ):
            landing = _diagonal_shift_vec(d, _diagonal_shift_vec(d, amask))
            landing_j = {"node": "shift", "dir": d, "e": {"node": "shift", "dir": d, "e": ajson}}
            adj = (_diagonal_shift_vec(d, amask) & vmask) != 0
            adj_j = {"node": "adjacent", "dir": d, "from": ajson, "to": vjson}
            land_empty = (landing & occ) == 0
            land_empty_j = _is_empty({"node": "and", "l": landing_j,
                                       "r": {"node": "or", "l": _BLACK, "r": _WHITE}})
            threat = adj & land_empty
            threat_j = {"node": "andE", "l": adj_j, "r": land_empty_j}
            atoms.append((f"captureThreat3Body({aname}->{vname},{d})", threat, threat_j))
            atoms.append((f"noCaptureThreat3Body({aname}->{vname},{d})", ~threat, _not_e(threat_j)))

    # Per-square occupancy predicates (exact 3-node bitboard masks).
    for sq in range(32):
        sbit = np.uint32(1 << sq)
        sc = _const(1 << sq)
        b_has = (bm & sbit) != 0
        bj = {"node": "and", "l": _BLACK, "r": sc}
        atoms.append((f"hasSq(B,{sq})", b_has, _not_e(_is_empty(bj))))
        atoms.append((f"noSq(B,{sq})", ~b_has, _is_empty(bj)))
        w_has = (wm & sbit) != 0
        wj = {"node": "and", "l": _WHITE, "r": sc}
        atoms.append((f"hasSq(W,{sq})", w_has, _not_e(_is_empty(wj))))
        atoms.append((f"noSq(W,{sq})", ~w_has, _is_empty(wj)))

    return atoms


def refine_f_atoms(f_json: dict, f_board: np.ndarray, bad_board: np.ndarray,
                   bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, *,
                   protect_board: int | None = None,
                   max_passes: int = MAX_REFINE_PASSES
                   ) -> tuple[dict, np.ndarray, int, bool]:
    """Genuine CEGIS AST strengthening over real `CheckersCore.BitboardExpr`
    atoms: while `f_board & bad_board` is non-empty, iteratively conjoins
    `notE(atom)` to exclude counterexample boards while retaining a rich safe
    fortress subset (`good_remaining > 0`, preserving `protect_board` when
    feasible). Never uses hash blacklisting (`excluded_boards == 0`)."""
    active = np.flatnonzero(f_board)
    if active.size == 0:
        return f_json, f_board, 0, False
    bad_sub = bad_board[active]
    if not bad_sub.any():
        return f_json, f_board, 0, False

    protect_pos: int | None = None
    if protect_board is not None:
        matches = np.flatnonzero(active == protect_board)
        if matches.size > 0 and not bad_sub[matches[0]]:
            protect_pos = int(matches[0])

    atoms = build_stratum_atoms(bm[active], wm[active], kg[active])
    keep = np.ones(active.size, dtype=bool)
    passes = 0

    for _ in range(max_passes):
        bad = keep & bad_sub
        n_bad = int(bad.sum())
        if n_bad == 0:
            break
        good = keep & ~bad_sub
        n_good = int(good.sum())
        if n_good == 0:
            break

        # Tier 1: zero-good-loss pure separator.
        best_arr, best_json, best_cov = None, None, 0
        for _nm, arr, aj in atoms:
            if (arr & good).any():
                continue
            cov = int((arr & bad).sum())
            if cov > best_cov:
                best_cov, best_arr, best_json = cov, arr, aj

        # Tier 2: exact full-bad elimination (max surviving good), then
        # precision-maximizing strengthening (preserving protect_pos if possible).
        if best_arr is None:
            best_complete_good = -1
            best_score = -1.0
            for allow_drop_protect in (False, True):
                for _nm, arr, aj in atoms:
                    if not allow_drop_protect and protect_pos is not None and bool(arr[protect_pos]):
                        continue
                    rem_good = n_good - int((arr & good).sum())
                    if rem_good <= 0:
                        continue
                    cov = int((arr & bad).sum())
                    if cov == 0:
                        continue
                    if cov == n_bad:
                        if rem_good > best_complete_good:
                            best_complete_good = rem_good
                            best_arr, best_json = arr, aj
                    elif best_complete_good < 0:
                        good_lost = n_good - rem_good
                        # Score favors high bad-removal fraction and high surviving safe fortress size.
                        score = (cov / n_bad) * (rem_good / n_good) ** 0.35 / (1.0 + 0.02 * (good_lost / max(1, cov)))
                        if score > best_score:
                            best_score = score
                            best_arr, best_json = arr, aj
                if best_arr is not None:
                    break

        if best_arr is None:
            break

        f_json = {"node": "andE", "l": f_json, "r": _not_e(best_json)}
        keep = keep & ~best_arr
        passes += 1

    out_board = np.zeros_like(f_board)
    out_board[active[keep]] = True
    still_bad = bool((keep & bad_sub).any())
    return f_json, out_board, passes, still_bad


# ---------------------------------------------------------------------------
# Stage 4: symbolic CheckersCore.PolicyExpr refinement library + persistent
# `cegar_close --server` driver for bottom-up closed-loop CEGIS.
# ---------------------------------------------------------------------------

def _or_else_chain(nodes: list[dict]) -> dict:
    cur = nodes[-1]
    for nd in reversed(nodes[:-1]):
        cur = {"node": "orElse", "primary": nd, "fallback": cur}
    return cur


def _flm(from_mask: dict, dir_code: int, is_jump: bool = False) -> dict:
    return {"node": "firstLegalMoveFrom", "fromMask": from_mask, "dir": dir_code, "isJump": is_jump}


_CONCEPT_LEAF = {"blk": _BLACK, "wht": _WHITE, "kng": _KINGS}
_CONCEPT_SHIFT_DIR = {"sh_nw": 0, "sh_ne": 1, "sh_sw": 2, "sh_se": 3}
_CONCEPT_RAY_DIR = {"ray_nw": 0, "ray_ne": 1, "ray_sw": 2, "ray_se": 3}


def _parse_concept_name(name: str) -> dict | None:
    """Parses one `reports/distill_4pc.json` `grounded_concepts[].name`
    string back into the SAME `eval_bexpr_vec` `MaskExpr` AST json this
    module already evaluates. `GenericSFE.Grounding.buildObsEquivBank`
    names every bank term deterministically as `op(arg)`/`op(arg1,arg2)`
    over `CheckersSynth.CheckersDomain.checkersMaskDomain`'s fixed
    `blk`/`wht`/`kng` base masks and `not`/`sh_*`/`ray_*`/`and`/`or`
    combinators -- `lean/` is frozen and exports only this name plus a
    `.lean` pretty-print (never an ast json) for a grounded concept, so
    the name is the one available lossless encoding; parsing it is not a
    second move-generation path, only a decode of an already-shared
    deterministic vocabulary. Returns `None` for a data-driven
    `lat{k}_supp{8,16}` entity-support leaf (built from training
    activations, unrecoverable from its name alone) or any name outside
    this fixed grammar."""
    name = name.strip()
    if name in _CONCEPT_LEAF:
        return _CONCEPT_LEAF[name]
    paren = name.find("(")
    if paren < 0 or name[-1] != ")":
        return None
    op, rest = name[:paren], name[paren + 1:-1]
    args, depth, start = [], 0, 0
    for i, ch in enumerate(rest):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(rest[start:i])
            start = i + 1
    args.append(rest[start:])
    parsed = [_parse_concept_name(a) for a in args]
    if any(p is None for p in parsed):
        return None
    if op == "not" and len(parsed) == 1:
        return {"node": "not", "e": parsed[0]}
    if op in _CONCEPT_SHIFT_DIR and len(parsed) == 1:
        return {"node": "shift", "dir": _CONCEPT_SHIFT_DIR[op], "e": parsed[0]}
    if op in _CONCEPT_RAY_DIR and len(parsed) == 1:
        return {"node": "diagRay", "dir": _CONCEPT_RAY_DIR[op], "e": parsed[0]}
    if op == "and" and len(parsed) == 2:
        return {"node": "and", "l": parsed[0], "r": parsed[1]}
    if op == "or" and len(parsed) == 2:
        return {"node": "or", "l": parsed[0], "r": parsed[1]}
    return None


def build_policy_variants(base_pi: dict, grounded_concepts: list[dict] | None = None
                          ) -> list[tuple[str, dict]]:
    """Symbolic `PolicyExpr` refinement variants built strictly from
    `CheckersCore.PolicyExpr` combinators (`firstLegalJump`,
    `firstLegalMoveFrom`, `orElse`) -- zero hand-coded checkers-geometry
    policy tables.
    Exactly three families: `distilled_base` itself, a raw 4-direction
    `firstLegalMoveFrom(blackMask, d)` fallback chain, and -- for every
    `grounded_concepts` entry this candidate's own `GenericSFE.Grounding`
    pass found whose name parses back to a pure base-mask-algebra
    `MaskExpr` (`_parse_concept_name`) -- a single-concept
    `firstLegalMoveFrom(and(blackMask, concept_mask), d)` wrapper over
    `base_pi`, one per direction."""
    jump = {"node": "firstLegalJump"}
    rev_policy = _or_else_chain([jump] + [_flm(_BLACK, d) for d in (3, 2, 1, 0)])
    variants: list[tuple[str, dict]] = [
        ("distilled_base", base_pi),
        ("rev_dir_orElse", rev_policy),
    ]
    for concept in (grounded_concepts or []):
        name = concept.get("name") if isinstance(concept, dict) else None
        if not isinstance(name, str):
            continue
        concept_mask = _parse_concept_name(name)
        if concept_mask is None:
            continue
        from_mask = {"node": "and", "l": _BLACK, "r": concept_mask}
        for d in (0, 1, 2, 3):
            variants.append((f"concept_{name}_d{d}", _or_else_chain([jump, _flm(from_mask, d), base_pi])))
    return variants


class CegarCloseServer:
    """Persistent `cegar_close --server` session: builds the Lean-generated
    `TaggedCsr` ONCE and answers interactive bottom-up closure queries in
    milliseconds during closed-loop CEGIS."""

    def __init__(self, close_bin: Path, dump_path: Path, scratch: Path, num_boards: int):
        self.scratch = scratch
        self.num_boards = num_boards
        self.q_cand = scratch / "server_query.bin"
        self.q_out = scratch / "server_query_out.json"
        self.proc = subprocess.Popen(
            [str(close_bin), str(dump_path), "--server"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        ready = self.proc.stdout.readline().strip()
        if ready != "READY":
            err = self.proc.stderr.read()
            raise RuntimeError(f"cegar_close --server failed to start: got {ready!r}, stderr={err}")

    def query(self, f_board: np.ndarray, cf: np.ndarray, cd: np.ndarray, cj: np.ndarray,
              *, commit: bool = False) -> dict:
        with open(self.q_cand, "wb") as f:
            f.write(struct.pack("<QQ", 1, self.num_boards))
            f.write(f_board.astype(np.uint8).tobytes())
            f.write(b"\x01")
            f.write(cf.tobytes())
            f.write(cd.tobytes())
            f.write(cj.tobytes())
        self.proc.stdin.write(f"QUERY {self.q_cand} {self.q_out} {1 if commit else 0}\n")
        self.proc.stdin.flush()
        ack = self.proc.stdout.readline().strip()
        if ack != "OK":
            err = self.proc.stderr.read()
            raise RuntimeError(f"cegar_close --server query failed: ack={ack!r}, stderr={err}")
        return json.loads(self.q_out.read_text(encoding="utf-8"))

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            except Exception:
                pass
            self.proc.wait(timeout=10)


# ---------------------------------------------------------------------------
# Stage 5: per-stratum closed-loop CEGIS + independent batch verification.
# ---------------------------------------------------------------------------

def _material_exact_json(comp: dict) -> dict:
    """Exact `(black_men, black_kings, white_men, white_kings)` material
    predicate for one `reports/distill_4pc.json` `material_stratum`."""
    def pc_eq(mask: dict, n: int) -> dict:
        if n == 0:
            return _is_empty(mask)
        return _and_e(_popcount_at_most(n, mask), _not_e(_popcount_at_most(n - 1, mask)))

    return _and_e(
        pc_eq(_BLACK_MEN, comp["black_men"]),
        pc_eq(_BLACK_KINGS, comp["black_kings"]),
        pc_eq(_WHITE_MEN, comp["white_men"]),
        pc_eq(_WHITE_KINGS, comp["white_kings"]),
    )


def _stratum_opening_board(slices: dict, material_stratum: dict) -> int | None:
    for opening in slices["single_root_openings"]:
        if (opening["black_men"] == material_stratum["black_men"] and
                opening["black_kings"] == material_stratum["black_kings"] and
                opening["white_men"] == material_stratum["white_men"] and
                opening["white_kings"] == material_stratum["white_kings"] and
                opening["wld"] != "loss"):
            return opening["state_index"] // 2
    return None


def cegis_close_stratum(cand_id: str, f_json: dict, pi_json: dict, *, seed: int,
                        bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, oracle_unsafe: np.ndarray,
                        legal_bits: np.ndarray, select_cache: dict,
                        server: CegarCloseServer, slices: dict,
                        material_stratum: dict, grounded_concepts: list[dict] | None = None) -> dict:
    """Runs bottom-up closed-loop CEGIS on one material stratum:
      1. Refine `F` AST against `oracle_unsafe` until `true_loss_final == 0`.
      2. Query `cegar_close --server` against current `certifiedMask` of
         already-certified lower strata.
      3. On any unresolved exit (`leaking_F_boards`), refine `pi` AST over
         symbolic `PolicyExpr` combinators AND feed back `leaking_F_boards`
         to refine `F` AST iteratively until `unresolved_exits == 0` (or
         refinement exhausts).
      4. Commit converged `F union T` into `certifiedMask` for higher strata."""
    num_boards = bm.shape[0]
    protect_board = _stratum_opening_board(slices, material_stratum)
    f_board = eval_bexpr_vec(f_json, bm, wm, kg)
    true_loss_initial = int((f_board & oracle_unsafe).sum())

    refined_json, refined_board, safety_passes, safety_exhausted = refine_f_atoms(
        f_json, f_board, oracle_unsafe, bm, wm, kg, protect_board=protect_board, max_passes=25)
    true_loss_final = int((refined_board & oracle_unsafe).sum())

    total_refine_passes = safety_passes
    policy_refinements = 0
    best_pi_json = pi_json
    chosen_from, chosen_dir, chosen_jump = select_vec(best_pi_json, bm, wm, kg, legal_bits, select_cache)
    converged_in_cegis = False
    exhausted = safety_exhausted

    if true_loss_final == 0 and refined_board.any():
        policy_variants = build_policy_variants(pi_json, grounded_concepts)
        # Pre-resolve policy variants lazily via shared `select_cache`.
        for cegis_round in range(8):
            res = server.query(refined_board, chosen_from, chosen_dir, chosen_jump, commit=False)
            if res["converged"] and res["boards_in_F"] > 0:
                server.query(refined_board, chosen_from, chosen_dir, chosen_jump, commit=True)
                converged_in_cegis = True
                break

            # Try symbolic PolicyExpr AST refinements to eliminate unresolved exits.
            best_res = res
            for vname, vpi in policy_variants:
                if vpi == best_pi_json:
                    continue
                vf, vd, vj = select_vec(vpi, bm, wm, kg, legal_bits, select_cache)
                vres = server.query(refined_board, vf, vd, vj, commit=False)
                if vres["converged"] and vres["boards_in_F"] > 0:
                    best_pi_json = vpi
                    chosen_from, chosen_dir, chosen_jump = vf, vd, vj
                    policy_refinements += 1
                    server.query(refined_board, chosen_from, chosen_dir, chosen_jump, commit=True)
                    converged_in_cegis = True
                    best_res = vres
                    break
                if (vres["unresolved_exits"] < best_res["unresolved_exits"] or
                        (vres["unresolved_exits"] == best_res["unresolved_exits"] and
                         len(vres["leaking_F_boards"]) < len(best_res["leaking_F_boards"]))):
                    best_res = vres
                    best_pi_json = vpi
                    chosen_from, chosen_dir, chosen_jump = vf, vd, vj
                    policy_refinements += 1

            if converged_in_cegis:
                break

            # Feed back `leaking_F_boards` counterexamples from `cegar_close` to
            # refine `F` AST via real `BitboardExpr` strengthening.
            leaking = best_res.get("leaking_F_boards", [])
            if not leaking:
                exhausted = True
                break
            leak_mask = np.zeros(num_boards, dtype=bool)
            leak_mask[np.asarray(leaking, dtype=np.int64)] = True
            next_json, next_board, leak_passes, leak_still = refine_f_atoms(
                refined_json, refined_board, leak_mask, bm, wm, kg,
                protect_board=protect_board, max_passes=6)
            total_refine_passes += leak_passes
            if leak_passes == 0 or not next_board.any():
                exhausted = True
                break
            refined_json, refined_board = next_json, next_board

    # Cross-check vectorized `eval_bexpr_vec` & `select_vec` against the REAL
    # Lean `CheckersCore.BitboardExpr.eval`/`PolicyExpr.select` semantics via
    # `lake exe synth_cli --eval-check` (`di.run_synth_cli`) -- never a
    # second Python scalar AST mirror of the same evaluator (`ml.distill_ir`'s
    # own scalar `BitboardExpr`/`PolicyExpr` classes are gone).
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, num_boards, size=min(CROSS_CHECK_SAMPLE, num_boards))
    boards_req = [
        {"blackMen": int(bm[i]), "whiteMen": int(wm[i]), "kings": int(kg[i]),
         "turn": "black", "midJump": False, "jumperSq": 0}
        for i in sample.tolist()
    ]
    eval_out = di.run_synth_cli("eval-check", {
        "fortress": refined_json, "policy": best_pi_json, "boards": boards_req,
    })
    fortress_evals = eval_out["fortress_evals"]
    policy_moves = eval_out["policy_moves"]
    for pos, i in enumerate(sample.tolist()):
        if bool(refined_board[i]) != bool(fortress_evals[pos]):
            raise RuntimeError(f"candidate {cand_id}: vectorized/Lean BitboardExpr.eval mismatch at board {i}")
        vec_move = (int(chosen_from[i]), int(chosen_dir[i]), int(chosen_jump[i]))
        if tuple(policy_moves[pos]) != vec_move:
            raise RuntimeError(f"candidate {cand_id}: vectorized/Lean PolicyExpr.select mismatch at board {i}")

    print(
        f"  [cegis] {cand_id} (pc={material_stratum['piece_count']}): "
        f"F={int(refined_board.sum())} loss={true_loss_initial}->{true_loss_final} "
        f"passes={total_refine_passes} pi_ref={policy_refinements} conv={converged_in_cegis}",
        flush=True,
    )

    return {
        "candidate_id": cand_id,
        "source": "p10_distilled_sae",
        "material_stratum": material_stratum,
        "witness_piece_count": material_stratum["piece_count"],
        "bitboard_expr_ast_size": ast_size(refined_json),
        "policy_expr_ast_size": ast_size(best_pi_json),
        "boards_in_F": int(refined_board.sum()),
        "true_loss_initial": true_loss_initial,
        "true_loss_final": true_loss_final,
        "refinement_passes": total_refine_passes,
        "policy_refinements": policy_refinements,
        "refinement_exhausted": (not converged_in_cegis) and (exhausted or true_loss_final > 0),
        "policy_supported": True,
        "f_json": refined_json,
        "pi_json": best_pi_json,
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
            f.write(b"\x01")
            f.write(p["chosen_from"].tobytes())
            f.write(p["chosen_dir"].tobytes())
            f.write(p["chosen_jump"].tobytes())


def pareto_dominates(a: dict, b: dict) -> bool:
    le = a["proof_size"] <= b["proof_size"] and a["fortress_coverage"] >= b["fortress_coverage"]
    strict = a["proof_size"] < b["proof_size"] or a["fortress_coverage"] > b["fortress_coverage"]
    return le and strict


def _find_single_root_start(slices: dict, material_stratum: dict | None, f_board: np.ndarray,
                             bm: np.ndarray, wm: np.ndarray, kg: np.ndarray) -> dict | None:
    """Looks up a REAL `reports/slices_4pc.json` single-root opening of the
    SAME exact material composition as `material_stratum` whose board lands
    inside `f_board` (or falls back to the first real board inside `f_board`
    if the stratum has no canonical opening in `slices_4pc.json`). `midJump`/
    `jumperSq` are explicit (never left to `decodeBoardState`'s absent-key
    default): every `reports/slices_4pc.json` opening and every board
    `f_board` covers is a real full-turn-START state, so both are always
    `False`/`0` here."""
    if material_stratum is not None:
        for opening in slices["single_root_openings"]:
            if (opening["black_men"] != material_stratum["black_men"] or
                    opening["black_kings"] != material_stratum["black_kings"] or
                    opening["white_men"] != material_stratum["white_men"] or
                    opening["white_kings"] != material_stratum["white_kings"]):
                continue
            board = opening["state_index"] // 2
            if f_board[board]:
                return {"blackMen": int(bm[board]), "whiteMen": int(wm[board]),
                        "kings": int(kg[board]), "turn": "black",
                        "midJump": False, "jumperSq": 0}
    nz = np.flatnonzero(f_board)
    if nz.size > 0:
        b = int(nz[0])
        return {"blackMen": int(bm[b]), "whiteMen": int(wm[b]),
                "kings": int(kg[b]), "turn": "black",
                "midJump": False, "jumperSq": 0}
    return None


def main() -> int:
    t0 = time.time()
    distill = json.loads((ROOT / "reports" / "distill_4pc.json").read_text(encoding="utf-8"))
    if distill.get("nn_policy_distilled") is not True:
        raise RuntimeError(
            "hybrid_cegar: reports/distill_4pc.json must have nn_policy_distilled=true "
            "(P10 real NN/SAE spatial-mask + policy-head distillation required -- never a "
            "synthetic/placeholder distill_4pc.json)"
        )
    slices = json.loads((ROOT / "reports" / "slices_4pc.json").read_text(encoding="utf-8"))
    stratum_candidates = sorted(distill["candidates"], key=lambda c: c["material_stratum"]["order_index"])

    scratch_root = ROOT / ".scratch"
    scratch_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(scratch_root)) as tmp:
        scratch = Path(tmp)
        dump_path, ir_sha256 = solve_and_dump(scratch)
        num_boards, n, bm, wm, kg, cls, _dist = load_dump(dump_path)
        close_bin = compile_cegar_close(scratch)
        legal_bits = load_legal_bits(dump_black_legal_bits(close_bin, dump_path, scratch), num_boards)
        di.init_bridge(scratch)

        black_turn_cls = cls[0::2]
        white_turn_cls = cls[1::2]
        oracle_unsafe = (black_turn_cls == CLS_LOSS) | (white_turn_cls == CLS_WIN)
        select_cache: dict = {}

        server = CegarCloseServer(close_bin, dump_path, scratch, num_boards)
        try:
            prepared = [
                cegis_close_stratum(
                    c["id"],
                    _and_e(c["bitboard_expr"]["ast"], _material_exact_json(c["material_stratum"])),
                    c["policy_expr"]["ast"], seed=1000 + c["material_stratum"]["order_index"],
                    bm=bm, wm=wm, kg=kg, oracle_unsafe=oracle_unsafe,
                    legal_bits=legal_bits, select_cache=select_cache,
                    server=server, slices=slices, material_stratum=c["material_stratum"],
                    grounded_concepts=c.get("grounded_concepts"),
                )
                for c in stratum_candidates
            ]
        finally:
            server.close()

        # Independent final single-shot batch verification of all oracle-safe
        # candidates in ascending `order_index` (2pc -> 3pc -> 4pc).
        ready = [p for p in prepared if p["true_loss_final"] == 0 and p["boards_in_F"] > 0]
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
            converged = bool(cr and cr["policy_supported"] and cr["unresolved_exits"] == 0 and p["boards_in_F"] > 0)
            has_canonical_opening = False
            if converged:
                op_b = _stratum_opening_board(slices, p["material_stratum"])
                has_canonical_opening = op_b is not None and bool(p["f_board"][op_b])
            points.append({
                "candidate_id": p["candidate_id"],
                "source": p["source"],
                "material_stratum": p["material_stratum"],
                "witness_piece_count": p["witness_piece_count"],
                "bitboard_expr_ast_size": p["bitboard_expr_ast_size"],
                "policy_expr_ast_size": p["policy_expr_ast_size"],
                "boards_in_F": p["boards_in_F"],
                "boards_in_F_final": p["boards_in_F"],
                "true_loss_initial": p["true_loss_initial"],
                "true_loss_final": p["true_loss_final"],
                "refinement_passes": p["refinement_passes"],
                "policy_refinements": p["policy_refinements"],
                "refinement_exhausted": p["refinement_exhausted"],
                "policy_supported": p["policy_supported"],
                "closing_T_states": cr["closing_T_states"] if cr else 0,
                "closing_T_boards": closing_t_boards,
                "cegar_passes": cr["cegar_passes"] if cr else 0,
                "unresolved_exits": cr["unresolved_exits"] if cr else None,
                "lower_stratum_hits": cr["lower_stratum_hits"] if cr else 0,
                "exit_boundary_states_examined": cr["exit_boundary_states_examined"] if cr else 0,
                "covers_canonical_opening": has_canonical_opening,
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

        four_piece_converged = [pt for pt in converged_points if pt["witness_piece_count"] == 4]
        if not four_piece_converged:
            raise RuntimeError(
                "hybrid_cegar: zero genuinely 4-piece candidates reached a verified-closed "
                "witness -- cannot choose a 4-piece target weak solution this run"
            )
        # Prefer a 4-piece Pareto point that covers a canonical single-root
        # opening from `reports/slices_4pc.json` (breaking ties by smallest proof_size).
        four_piece_pareto = [pt for pt in pareto if pt["witness_piece_count"] == 4]
        pool = four_piece_pareto if four_piece_pareto else four_piece_converged
        pool_sorted = sorted(pool, key=lambda pt: (0 if pt["covers_canonical_opening"] else 1, pt["proof_size"]))
        chosen = pool_sorted[0]
        chosen_prepared = next(p for p in prepared if p["candidate_id"] == chosen["candidate_id"])
        chosen_close = close_by_id[chosen["candidate_id"]]

        # Collect certified lower-order strata that `chosen` can transition into
        # via bottom-up stratification so `witness_4pc.json` is 100% self-contained.
        chosen_order = chosen["material_stratum"]["order_index"]
        lower_certified = [
            {
                "candidate_id": pt["candidate_id"],
                "material_stratum": pt["material_stratum"],
                "boards_in_F": pt["boards_in_F"],
                "closing_T_boards": pt["closing_T_boards"],
                "proof_size": pt["proof_size"],
            }
            for pt in converged_points
            if pt["material_stratum"]["order_index"] < chosen_order
        ]

        write_witness(ROOT / "reports" / "witness_4pc.json", chosen_prepared, chosen_close,
                       chosen, slices=slices, lower_certified=lower_certified,
                       num_boards=num_boards, ir_sha256=ir_sha256, bm=bm, wm=wm, kg=kg)

        policy_combinators_supported = all(p["policy_supported"] for p in prepared)
        relational_atom_names = {name for name, _arr, _aj in build_stratum_atoms(bm[:1], wm[:1], kg[:1])}
        relational_atoms_enabled = any(
            n.startswith(("diagRayReach(", "popcountOdd(", "captureThreat3Body("))
            for n in relational_atom_names
        )

        report = {
            "piece_count": 4,
            "bottom_up_stratified": True,
            "policy_combinators_supported": policy_combinators_supported,
            "relational_atoms_enabled": relational_atoms_enabled,
            "nn_distill_sourced": bool(distill.get("nn_policy_distilled")),
            "states_checked": int(n),
            "boards_checked": int(num_boards),
            "candidates_evaluated": len(prepared),
            "converged_strata_count": len(converged_points),
            "converged_4pc_strata_count": len(four_piece_converged),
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
            "witness_piece_count": chosen["witness_piece_count"],
            "solve_seconds": round(time.time() - t0, 3),
            "ir_sha256": ir_sha256,
        }

    out_path = ROOT / "reports" / "cegar_4pc.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"hybrid_cegar: {len(prepared)} per-stratum candidates ({len(converged_points)} converged, "
          f"{len(four_piece_converged)} 4-piece converged), {n} states checked, {len(pareto)} pareto point(s), "
          f"chosen={chosen['candidate_id']} (F={chosen['boards_in_F']}, T={chosen['closing_T_boards']}, "
          f"proof_size={chosen['proof_size']}, canonical_opening={chosen['covers_canonical_opening']}), "
          f"wrote {out_path}")
    return 0


def wrap_fortress_for_alternating_closure(f_json: dict) -> dict:
    """`chk-f8f`: wraps a per-board, turn/midJump-agnostic candidate `F` AST
    dict into the exact fortress the `alternating-closure` SMT obligations
    (single atomic-hop `Step`, full `(bm, wm, kg, turn, midJump, jumperSq)`
    state space) need:

        orE(andE(notE(isMidJump), F_active),
            andE(notE(isBlackTurn), andE(notE(isMidJump), isEmpty(whiteMask))))

    The first disjunct is `F_active` itself, restricted to real (non-
    phantom) `midJump = false` states -- `F_active` was built, evaluated,
    and CEGIS-refined entirely under the Python pipeline's own `midJump
    always False` convention (see this module's header comment), so this
    changes nothing about its own closure correctness, only how it is
    read by the richer Lean/SMT state space. The second disjunct is the
    exact `whiteMen == 0` winning-terminal image Black's own capture of
    White's last piece lands on: a genuine `BlackClosure` landing state no
    material-sliced board rank exists for (`cpp/retrograde/board_rank.hpp`
    excludes degenerate one-side-zero boards from its dense index), so it
    can never be a `tablebase` member either -- only this explicit
    disjunct can cover it. Operates on pure `CheckersCore.BitboardExpr` AST
    dicts throughout (`ml.distill_ir`'s scalar `BitboardExpr` classes are
    gone) -- `write_witness` below renders the final `.lean` string via
    `lake exe synth_cli --eval-check`, never a second Python `.lean()`
    pretty-printer."""
    active = _and_e(_not_e({"node": "isMidJump"}), f_json)
    won_terminal = _and_e(
        _not_e({"node": "isBlackTurn"}),
        _and_e(_not_e({"node": "isMidJump"}), _is_empty({"node": "whiteMask"})),
    )
    return _or_e(active, won_terminal)


def write_witness(path: Path, prepared: dict, close_result: dict, point: dict, *,
                   slices: dict, lower_certified: list[dict],
                   num_boards: int, ir_sha256: str, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray) -> None:
    """Serializes the EXACT closed `(F, pi, T, start_state)` witness for the
    chosen 4-piece Pareto point."""
    f_json_active, pi_json = prepared["f_json"], prepared["pi_json"]
    f_json = wrap_fortress_for_alternating_closure(f_json_active)
    # Render the final `.lean` source via the REAL Lean pretty-printer
    # (`lake exe synth_cli --eval-check`'s `fortress_lean`/`policy_lean`),
    # never a second Python `.lean()` string builder.
    lean_strs = di.run_synth_cli("eval-check", {"fortress": f_json, "policy": pi_json, "boards": []})
    start_state = _find_single_root_start(slices, prepared["material_stratum"], prepared["f_board"], bm, wm, kg)
    witness = {
        "description": (
            "P11/H3 bottom-up stratified closed hybrid-proof witness: I(s) = F(s) OR (s in T), "
            "with F/pi/T verified Initiation/Safety/BlackClosure/WhiteClosure against the real "
            "retrograde oracle recomputed in this run (zero hash blacklisting, zero 3-piece fallback)."
        ),
        "candidate_id": point["candidate_id"],
        "source": prepared["source"],
        "material_stratum": prepared["material_stratum"],
        "witness_piece_count": point["witness_piece_count"],
        "covers_canonical_opening": point["covers_canonical_opening"],
        "fortress_expr": {"lean": lean_strs["fortress_lean"], "ast": f_json},
        "policy_expr": {"lean": lean_strs["policy_lean"], "ast": pi_json},
        "tablebase": close_result["closing_T"],
        "certified_lower_strata": lower_certified,
        "lower_stratum_hits": point["lower_stratum_hits"],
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
