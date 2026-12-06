"""Explicit/zstd baseline: exact state enumeration + compressed encoding.

Real `zstd` is not on `PATH` and there is no network egress to install it in
this sandbox (checked 2026-12-06: `which zstd` -> not found, `pip` itself is
absent). `lzma` (stdlib, always present) substitutes as the entropy coder so
`compressed_bytes` is a real measured number from a real compressor run on a
real serialized board, not a recorded zstd figure this environment cannot
produce; `compressor` names which one actually ran.

`state_count` is the exact multinomial count of ways to place a material
slice's pieces on `BOARD_SQUARES` squares -- combinatorics, independently
checkable against `math.comb`, not a simulation result.
"""

from __future__ import annotations

import dataclasses
import lzma
import math

from baselines.slices import BOARD_SQUARES, MaterialSlice

EMPTY, WHITE_MAN, WHITE_KING, BLACK_MAN, BLACK_KING = range(5)


def state_count(slice_: MaterialSlice, board_squares: int = BOARD_SQUARES) -> int:
    """Multinomial count: ways to assign 4 piece kinds + empty to the board."""
    remaining = board_squares
    total = 1
    for kind_count in (
        slice_.white_men,
        slice_.white_kings,
        slice_.black_men,
        slice_.black_kings,
    ):
        total *= math.comb(remaining, kind_count)
        remaining -= kind_count
    return total


def representative_board(
    slice_: MaterialSlice, board_squares: int = BOARD_SQUARES
) -> bytes:
    """One canonical board for `slice_`: pieces packed into the first squares,
    in white-men/white-kings/black-men/black-kings order, rest empty.
    """
    cells = (
        [WHITE_MAN] * slice_.white_men
        + [WHITE_KING] * slice_.white_kings
        + [BLACK_MAN] * slice_.black_men
        + [BLACK_KING] * slice_.black_kings
    )
    cells += [EMPTY] * (board_squares - len(cells))
    return bytes(cells)


@dataclasses.dataclass(frozen=True)
class ExplicitResult:
    slice_label: str
    state_count: int
    representative_bytes: int
    compressed_bytes: int
    compressor: str

    def to_json_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


def run_explicit(slice_: MaterialSlice) -> ExplicitResult:
    board = representative_board(slice_)
    compressed = lzma.compress(board, preset=6)
    return ExplicitResult(
        slice_label=slice_.label(),
        state_count=state_count(slice_),
        representative_bytes=len(board),
        compressed_bytes=len(compressed),
        compressor="lzma (zstd unavailable in this sandbox; see module docstring)",
    )
