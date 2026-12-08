"""ctypes bridge to `cpp/generated/checkers_ir.cuh` (via
`cpp/retrograde/board_rank.hpp`) for Python baseline consumers.

Compiles `baselines/ckr_bridge.cpp` into a shared library and exposes typed
wrappers for every board operation `baselines/run_baselines.py` and
`ml/distill_ir.py` need: dense ranking/encoding/decoding, legal full-turn
successor generation (mobility), single atomic-move legality, and jump
availability (capturable). Zero hand-written move-generation logic lives
on the Python side -- every geometry/legality decision is delegated to
the compiled, Lean-generated IR (`docs/process.md` Stratum 5).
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
        self._lib = lib
        self._lib.ckr_build_dp()
        self._succ_buf = (ctypes.c_int64 * 160)()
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

    def successor_indices(self, bm: int, wm: int, kg: int, white_turn: bool) -> list[int]:
        """Raw encoded full-turn successor state indices
        (`rankBoard*2+turn`), chained strictly through `board_rank.hpp`'s
        own `generateFullTurnSuccessors` (mandatory-capture-aware). Decode
        an entry to a board via `enumerate_boards()[*][index // 2]`."""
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
