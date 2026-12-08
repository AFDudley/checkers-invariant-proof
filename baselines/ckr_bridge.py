"""ctypes bridge to `cpp/generated/checkers_ir.cuh` (via
`cpp/retrograde/board_rank.hpp`'s material-sliced engine) for Python
baseline consumers.

Compiles `baselines/ckr_bridge.cpp` into a shared library and exposes typed
wrappers for every board operation `baselines/run_baselines.py` and
`ml/distill_ir.py` need: dense ranking/encoding/decoding, legal full-turn
successor generation (mobility), single atomic-move legality, jump
availability (capturable), and the full atomic `(midJump, jumperSq)` query
surface (`move_legal_atomic`/`apply_atomic`/`atomic_successors`) a caller
resuming at a genuine mid-capture-chain state needs. Zero hand-written
move-generation logic lives on the Python side -- every geometry/legality
decision is delegated to the compiled, Lean-generated IR (`docs/process.md`
Stratum 5).
"""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BRIDGE_SRC = ROOT / "baselines" / "ckr_bridge.cpp"


def compile_bridge(build_dir: Path) -> Path:
    """Compiles `ckr_bridge.cpp` to a shared library under `build_dir`."""
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "ckr_bridge.so"
    subprocess.run(
        ["g++", "-O2", "-std=c++17", "-fPIC", "-shared", str(BRIDGE_SRC), "-o", str(so_path)],
        check=True, cwd=ROOT,
    )
    return so_path


class CkrBridge:
    """Typed ctypes wrapper around a compiled `ckr_bridge.so`."""

    def __init__(self, so_path: Path):
        lib = ctypes.CDLL(str(so_path))
        lib.ckr_build_dp.restype = None
        lib.ckr_num_boards.restype = ctypes.c_int64
        lib.ckr_num_states.restype = ctypes.c_int64
        lib.ckr_rank_board.restype = ctypes.c_int64
        lib.ckr_rank_board.argtypes = [ctypes.c_uint32] * 3
        lib.ckr_encode_full.restype = ctypes.c_int64
        lib.ckr_encode_full.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ]
        lib.ckr_valid_state.restype = ctypes.c_int
        lib.ckr_valid_state.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ]
        lib.ckr_has_any_jump_full.restype = ctypes.c_int
        lib.ckr_has_any_jump_full.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ]
        lib.ckr_generate_successors.restype = ctypes.c_int
        lib.ckr_generate_successors.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
        ]
        lib.ckr_enumerate_boards.restype = None
        lib.ckr_enumerate_boards.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.ckr_move_legal.restype = ctypes.c_int
        lib.ckr_move_legal.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.ckr_move_legal_atomic.restype = ctypes.c_int
        lib.ckr_move_legal_atomic.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.ckr_apply.restype = ctypes.c_int
        lib.ckr_apply.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        lib.ckr_atomic_successors.restype = ctypes.c_int
        lib.ckr_atomic_successors.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ]
        self._lib = lib
        self._lib.ckr_build_dp()
        self._succ_buf = (ctypes.c_int64 * 160)()
        self._atomic_from = (ctypes.c_int * 64)()
        self._atomic_dir = (ctypes.c_int * 64)()
        self._atomic_is_jump = (ctypes.c_int * 64)()
        self._boards_by_rank: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    @property
    def num_boards(self) -> int:
        return int(self._lib.ckr_num_boards())

    @property
    def num_states(self) -> int:
        return int(self._lib.ckr_num_states())

    def encode_full(self, bm: int, wm: int, kg: int, white_turn: bool) -> int:
        return int(self._lib.ckr_encode_full(bm, wm, kg, int(white_turn)))

    def mobility(self, bm: int, wm: int, kg: int, white_turn: bool) -> int:
        """Legal full-turn successor count (jump chaining + quiet steps)."""
        return int(self._lib.ckr_generate_successors(bm, wm, kg, int(white_turn), self._succ_buf, 160))

    def has_any_jump(self, bm: int, wm: int, kg: int, white_turn: bool) -> bool:
        return bool(self._lib.ckr_has_any_jump_full(bm, wm, kg, int(white_turn)))

    def move_legal(self, bm: int, wm: int, kg: int, white_turn: bool,
                    from_sq: int, direction: int, is_jump: bool) -> bool:
        """Delegates to the Lean-generated `checkers_is_legal` -- the sole
        atomic `(fromSq, dir, isJump)` legality oracle; callers enumerate
        the finite alphabet, this function makes zero legality decisions."""
        return bool(self._lib.ckr_move_legal(
            bm, wm, kg, int(white_turn), from_sq, direction, int(is_jump),
        ))

    def move_legal_atomic(self, bm: int, wm: int, kg: int, white_turn: bool,
                           mid_jump: bool, jumper_sq: int,
                           from_sq: int, direction: int, is_jump: bool) -> bool:
        """Full atomic `(midJump, jumperSq)`-aware legality query -- unlike
        `move_legal` above, this accepts a genuine mid-jump-chain state (a
        capture already in progress), the state a caller resuming a forced
        continuation (rather than only a start-of-turn board) needs."""
        return bool(self._lib.ckr_move_legal_atomic(
            bm, wm, kg, int(white_turn), int(mid_jump), jumper_sq,
            from_sq, direction, int(is_jump),
        ))

    def apply_atomic(self, bm: int, wm: int, kg: int, white_turn: bool, mid_jump: bool,
                      jumper_sq: int, from_sq: int, direction: int, is_jump: bool
                      ) -> tuple[int, int, int, bool, bool, int] | None:
        """Applies ONE atomic `(fromSq, dir, isJump)` move to a full atomic
        state via the Lean-generated `checkers_apply`, returning the
        resulting `(bm, wm, kg, white_turn, mid_jump, jumper_sq)` atomic
        state (which may itself have `mid_jump=True`, naming the square a
        forced continuation must jump from), or `None` if the move is
        illegal in the given state."""
        out_bm = ctypes.c_uint32()
        out_wm = ctypes.c_uint32()
        out_kg = ctypes.c_uint32()
        out_turn = ctypes.c_int()
        out_mid = ctypes.c_int()
        out_jumper = ctypes.c_int()
        ok = self._lib.ckr_apply(
            bm, wm, kg, int(white_turn), int(mid_jump), jumper_sq,
            from_sq, direction, int(is_jump),
            ctypes.byref(out_bm), ctypes.byref(out_wm), ctypes.byref(out_kg),
            ctypes.byref(out_turn), ctypes.byref(out_mid), ctypes.byref(out_jumper),
        )
        if not ok:
            return None
        return (
            int(out_bm.value), int(out_wm.value), int(out_kg.value),
            bool(out_turn.value), bool(out_mid.value), int(out_jumper.value),
        )

    def atomic_successors(self, bm: int, wm: int, kg: int, white_turn: bool,
                           mid_jump: bool, jumper_sq: int) -> list[tuple[int, int, bool]]:
        """Every legal ATOMIC `(fromSq, dir, isJump)` move from a full
        atomic state -- the single-ply alphabet `checkers_is_legal` judges,
        NOT the chained full-turn successor set `successor_indices` already
        exposes. When `mid_jump` is set only `jumper_sq` may move
        (mandatory continuation)."""
        n = self._lib.ckr_atomic_successors(
            bm, wm, kg, int(white_turn), int(mid_jump), jumper_sq,
            self._atomic_from, self._atomic_dir, self._atomic_is_jump, 64,
        )
        return [
            (int(self._atomic_from[i]), int(self._atomic_dir[i]), bool(self._atomic_is_jump[i]))
            for i in range(min(n, 64))
        ]

    def successor_indices(self, bm: int, wm: int, kg: int, white_turn: bool) -> list[int]:
        """Raw encoded full-turn successor state indices
        (`encodeFull`'s material-sliced `rankSlice + sliceOffset, *2+turn`),
        chained strictly through `board_rank.hpp`'s own
        `generateFullTurnSuccessors` (mandatory-capture-aware). Decode an
        entry to a board via `enumerate_boards()[*][index // 2]`."""
        n = self._lib.ckr_generate_successors(bm, wm, kg, int(white_turn), self._succ_buf, 160)
        return [int(self._succ_buf[i]) for i in range(min(n, 160))]

    def enumerate_boards(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every valid `<=CKR_MAX_PIECES`-piece board once, in ranked order
        (memoized after the first call): `(bm_by_rank, wm_by_rank,
        kg_by_rank)`, each of length `num_boards`."""
        if self._boards_by_rank is None:
            n = self.num_boards
            bm_arr = (ctypes.c_uint32 * n)()
            wm_arr = (ctypes.c_uint32 * n)()
            kg_arr = (ctypes.c_uint32 * n)()
            self._lib.ckr_enumerate_boards(bm_arr, wm_arr, kg_arr)
            self._boards_by_rank = (
                np.ctypeslib.as_array(bm_arr).copy(),
                np.ctypeslib.as_array(wm_arr).copy(),
                np.ctypeslib.as_array(kg_arr).copy(),
            )
        return self._boards_by_rank
