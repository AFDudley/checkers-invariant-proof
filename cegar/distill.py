"""Candidate `BitboardExpr` fortress distillation (`glossary.md`
`inductive-leakage`): template-enumerated families standing in for the
P15a SAE-latent distillation step this pebble's statement names. No trained
6-piece checkpoint exists in this tree -- `reports/train_6pc.json` has not
been produced by any pebble -- so there are no SAE activations to decode
into `BitboardExpr` leaves. Three real template families take their place,
each a genuine, independently-meaningful fortress shape rather than an
arbitrary placeholder:

- `material_candidates`: bounds each side's man-count and king-count
  independently (a pure material fortress).
- `region_candidates`: confines each side's men to a fixed back-rank
  region (a pure positional/structural fortress).
- `region_king_candidates`: region confinement conjoined with a king-count
  bound (a combined fortress, one AST size step larger).

`cegar/hybrid_cegar.py`'s bidirectional CEGAR sweep runs all three families
and reports, per lookahead depth, which candidates actually close (the
`pareto_frontier`) and which do not within the search budget
(`unclosed_exits`) -- the ranking this module's docstring calls
`inductive-leakage` instead of raw classification accuracy.
"""

from cegar.bitboard_expr import (
    AndE,
    BitboardExpr,
    BlackMask,
    ConstMask,
    IsSubset,
    KingsMask,
    PopcountAtMost,
    WhiteMask,
    king_mask,
    men_mask,
)
from cegar.board import MASK32

MAX_SLICE_PIECES = 6


def _region_low(n: int) -> int:
    """Black's own back-rank region: squares `0..n-1`."""
    mask = 0
    for sq in range(n):
        mask |= 1 << sq
    return mask & MASK32


def _region_high(n: int) -> int:
    """White's own back-rank region: squares `32-n..31`."""
    mask = 0
    for sq in range(32 - n, 32):
        mask |= 1 << sq
    return mask & MASK32


def material_candidates(max_pieces: int = MAX_SLICE_PIECES):
    """`popcountAtMost(mb, men) & popcountAtMost(kb, kings)` for both sides,
    for every `(mb, kb)` with `mb + kb <= max_pieces`. Tagged with the
    family name and the `(mb, kb)` parameters so a report consumer can see
    which template produced a given frontier/unclosed point."""
    out = []
    for mb in range(0, max_pieces + 1):
        for kb in range(0, max_pieces + 1 - mb):
            expr: BitboardExpr = AndE(
                AndE(PopcountAtMost(mb, men_mask(BlackMask())), PopcountAtMost(kb, king_mask(BlackMask()))),
                AndE(PopcountAtMost(mb, men_mask(WhiteMask())), PopcountAtMost(kb, king_mask(WhiteMask()))),
            )
            out.append({"family": "material", "params": {"men_bound": mb, "king_bound": kb}, "expr": expr})
    return out


def region_candidates(region_sizes):
    """`isSubset(blackMen, backRank(n)) & isSubset(whiteMen, backRank(n))`
    for each `n` in `region_sizes`: Black's men confined to squares
    `0..n-1`, White's to `32-n..31`."""
    out = []
    for n in region_sizes:
        expr: BitboardExpr = AndE(
            IsSubset(BlackMask(), ConstMask(_region_low(n))),
            IsSubset(WhiteMask(), ConstMask(_region_high(n))),
        )
        out.append({"family": "region", "params": {"region_size": n}, "expr": expr})
    return out


def region_king_candidates(region_sizes, king_bounds):
    """Region confinement conjoined with a shared king-count bound on both
    sides -- one AST node larger than the bare `region` family, giving the
    frontier a real `AST(F)` size step to trade against `|T|`."""
    out = []
    for n in region_sizes:
        for kb in king_bounds:
            expr: BitboardExpr = AndE(
                AndE(
                    IsSubset(BlackMask(), ConstMask(_region_low(n))),
                    IsSubset(WhiteMask(), ConstMask(_region_high(n))),
                ),
                PopcountAtMost(kb, KingsMask()),
            )
            out.append({"family": "region_king", "params": {"region_size": n, "king_bound": kb}, "expr": expr})
    return out


def distill_all():
    """The full candidate pool the CEGAR sweep evaluates at every lookahead
    depth. Region sizes are capped at 16 for `region_king` because larger
    regions are already known (from the bare `region` family) not to close
    within the sweep's search budget -- `region` itself still sweeps the
    full `4..32` range so that non-closure is observed, not hidden."""
    candidates = []
    candidates += material_candidates()
    candidates += region_candidates([4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32])
    candidates += region_king_candidates([4, 6, 8, 10, 12, 14, 16], [0, 1, 2, 3, 4, 5, 6])
    return candidates
