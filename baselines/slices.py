"""Canonical 8-piece material-slice manifest (functional core).

A *material slice* classifies a board position by piece count alone: how
many white/black men and kings are on the board, independent of which 32
squares they occupy. `canonical_8pc_slices` enumerates every slice with
exactly 8 total pieces and at least one piece per side (a side with zero
pieces has already lost per `lean/CheckersCore/State.lean`'s `isLoss`, so it
is not a live 8-piece position). `MaterialSlice.__post_init__` refuses
construction for any other shape -- parse, don't validate.

P17 (chk-437, `reports/slices_8pc.json`) owns the authoritative retrograde-
derived slice manifest (keys `piece_count`, `material_slices`,
`ir_sha256`); `load_manifest` reads that file when present. P19a does not
depend on P17 having run -- `canonical_8pc_slices` is the closed-form
fallback so the baseline suite (g0: evaluates a slice-manifest, reports a
benchmark-report) is runnable standalone.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

PIECE_COUNT = 8
BOARD_SQUARES = 32


@dataclasses.dataclass(frozen=True)
class MaterialSlice:
    """One (white_men, white_kings, black_men, black_kings) material class.

    Invariant: all four counts are non-negative, both sides' totals are
    non-negative, both sides have at least one piece, and the four counts
    sum to exactly `PIECE_COUNT`. Illegal shapes (a negative count, an empty
    side, a total other than 8) are refused at construction, never checked
    downstream by every baseline that consumes a `MaterialSlice`.
    """

    white_men: int
    white_kings: int
    black_men: int
    black_kings: int

    def __post_init__(self) -> None:
        counts = (self.white_men, self.white_kings, self.black_men, self.black_kings)
        if any(c < 0 for c in counts):
            raise ValueError(f"negative piece count in {self!r}")
        if self.white_total == 0 or self.black_total == 0:
            raise ValueError(f"a side with zero pieces is already lost: {self!r}")
        if sum(counts) != PIECE_COUNT:
            raise ValueError(f"counts do not sum to {PIECE_COUNT}: {self!r}")

    @property
    def white_total(self) -> int:
        return self.white_men + self.white_kings

    @property
    def black_total(self) -> int:
        return self.black_men + self.black_kings

    def label(self) -> str:
        return (
            f"w{self.white_men}m{self.white_kings}k_"
            f"b{self.black_men}m{self.black_kings}k"
        )


@dataclasses.dataclass(frozen=True)
class SliceManifest:
    """A named, ordered set of material slices for one piece count."""

    piece_count: int
    slices: tuple[MaterialSlice, ...]
    source: str

    def __post_init__(self) -> None:
        if self.piece_count != PIECE_COUNT:
            raise ValueError(f"unsupported piece_count: {self.piece_count}")
        if not self.slices:
            raise ValueError("a slice-manifest must name at least one slice")
        for s in self.slices:
            if s.white_total + s.black_total != self.piece_count:
                raise ValueError(f"{s!r} does not belong to an 8-piece manifest")


def canonical_8pc_slices() -> SliceManifest:
    """Build the closed-form 8-piece manifest: every live material split.

    For each white total `w` in 1..7 (black gets `8 - w`), every men/king
    split of `w` on the white side and `8 - w` on the black side is one
    slice -- pure arithmetic, no I/O, deterministic across runs.
    """
    out: list[MaterialSlice] = []
    for white_total in range(1, PIECE_COUNT):
        black_total = PIECE_COUNT - white_total
        for white_kings in range(white_total + 1):
            white_men = white_total - white_kings
            for black_kings in range(black_total + 1):
                black_men = black_total - black_kings
                out.append(
                    MaterialSlice(
                        white_men=white_men,
                        white_kings=white_kings,
                        black_men=black_men,
                        black_kings=black_kings,
                    )
                )
    return SliceManifest(
        piece_count=PIECE_COUNT, slices=tuple(out), source="canonical_8pc_slices"
    )


def load_manifest(slices_report_path: pathlib.Path) -> SliceManifest:
    """Load P17's `reports/slices_8pc.json` as a `SliceManifest`.

    P17's `material_slices` entries are objects with `white_men`,
    `white_kings`, `black_men`, `black_kings` keys; any other shape is a
    contract break between P17 and P19a and is refused here, not coerced.
    """
    data = json.loads(slices_report_path.read_text(encoding="utf-8"))
    raw_slices = data["material_slices"]
    slices = tuple(
        MaterialSlice(
            white_men=raw["white_men"],
            white_kings=raw["white_kings"],
            black_men=raw["black_men"],
            black_kings=raw["black_kings"],
        )
        for raw in raw_slices
    )
    return SliceManifest(
        piece_count=data["piece_count"],
        slices=slices,
        source=str(slices_report_path),
    )
