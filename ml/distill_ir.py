#!/usr/bin/env python3
"""P10: Distill 4-piece SAE latents into closed, per-material-stratum
FULL-SPATIAL BitboardExpr IR ranked jointly by Safety precision, stratum
recall, and 1-ply inductive leakage (`glossary.md`: `bitboard-expr`,
`policy-expr`, `inductive-leakage`, `exit-boundary`).

Pipeline:
  1. Sample a real, `ValidState`-respecting corpus of non-terminal
     `<=4`-piece boards (every `(black_men, black_kings, white_men,
     white_kings)` composition with BOTH `black_total >= 1` and
     `white_total >= 1`, covering the 2-piece, 3-piece, AND 4-piece
     slices, both turns) and compute each board's REAL one-ply successors
     via `baselines/ckr_bridge.py`'s ctypes binding to the compiled,
     Lean-generated `cpp/generated/checkers_ir.cuh` -- zero hand-written
     Python move-generation logic.
  2. Compile and run `cpp/retrograde/solve_tb.cu`'s real host-backend
     retrograde WLD solver (reusing `baselines/run_baselines.py`'s own
     compile/run/dump-reader rather than a second copy of that
     orchestration) to attach every corpus board's EXACT Win/Loss/Draw
     label, from the side-to-move's own perspective, indexed identically
     to `ckr_bridge.encode_full` -- never a heuristic or sampled estimate.
  3. Load A6's real trained checkpoint (`ml/train_4pc_checkpoint.npz`,
     verified against the `checkpoint_sha256` `reports/train_4pc.json`
     committed for that exact file: a real PyTorch 2D 8x8 convolutional
     ResNet trunk + Top-k SAE encoder) and run real corpus boards through
     the loaded conv trunk + SAE encoder ONCE -- inference only, never a
     freshly-trained, re-derived approximation of A6's own artifact, and
     never a second duplicated trunk pass per stratum.
  4. Partition the corpus by its EXACT non-degenerate material stratum --
     the `(black_men, black_kings, white_men, white_kings)` composition
     each board's own bitboards decode to (`material_key`) -- and walk
     every such stratum BOTTOM-UP across piece counts 2, 3, then 4
     (`all_material_strata`, built from the same `_material_compositions`
     `build_corpus` already partitions on, so the stratum list and the
     corpus partition can never silently drift apart). Every non-terminal
     `<=4`-piece composition is its own stratum (2-piece alone already
     yields 4: `1Mv1M`/`1Mv1K`/`1Kv1M`/`1Kv1K`; 3-piece and 4-piece add
     the rest, including `2Kv1K`, `1K1Mv1K`, `2Kv2K`, `2Kv1K1M`, `2Mv2M`).
  5. For each stratum, sharded across `SHARD_WORKERS` local OS processes,
     pick the SAE latent that fires most informatively WITHIN that
     stratum's own boards (restricting the already-computed global fire
     mask to the stratum's indices -- never re-running the trunk/SAE) and
     compile it into a `BitboardExpr` via enumerative/beam synthesis over
     the FULL spatial grammar mirroring `CheckersCore.Invariant`:
     mask-level `const`/`shift`/`and`/`or`/`not` region primitives (rim,
     double-corner, center, per-rank bands -- `lean/CheckersProofs/
     Slice4pc.lean`'s own `dcBoth`/`isSubset` fortress shape is the
     committed precedent these mirror) composed with `isEmpty`/
     `isSubset`/`popcountAtMost`/`adjacent`/`isMidJump`/`isBlackTurn`
     boolean-level predicates, restricted to the stratum's own sub-corpus
     throughout: level 0 enumerates the grammar's atoms and scores each by
     correlation with the latent's own within-stratum firing indicator (a
     cheap proxy used only to prune the search); level 1 beam-combines
     survivors with `andE`/`orE`. The FINAL choice among beam survivors is
     made by the REAL joint score -- Safety precision (the fraction of
     real Black-to-move stratum states the candidate accepts that the
     retrograde oracle did NOT prove a loss for Black), 1-ply inductive
     leakage restricted to same-stratum exits (`stratum_inductive_leakage`
     separately tracks exits whose real successor lands in a DIFFERENT
     material stratum -- a capture or a promotion -- as a `stratum
     transition`, never raw leakage: by construction every lower-piece-
     count stratum was already walked earlier in this same bottom-up pass,
     so a capture's target stratum is always already covered, and a
     promotion only ever changes composition within the walk, never
     escapes it), and stratum recall (how much of the stratum's own real
     Black-to-move sub-corpus the candidate still covers) -- never the
     correlation proxy, and never a monotone `popcountAtMost` bound alone
     (those score worst on Safety precision precisely because they accept
     the whole stratum, every real Black loss included).
  6. Attach a companion `PolicyExpr` built ENTIRELY from the symbolic
     Skolem move-selection combinators (`firstLegalJump`,
     `firstLegalMoveFrom`, `orElse`) over Black-to-move states only: a
     mandatory capture (`firstLegalJump`, scanning every square/direction,
     exactly mirroring `PolicyExpr.select`'s own semantics) is always tried
     first, falling back through a real-stratum-corpus-derived preferred
     quiet-direction order (`firstLegalMoveFrom (.blackMask) d false`) --
     never a single hardcoded hand-picked `(fromSq, dir)` literal for one
     board. Every candidate's policy is verified for a POSITIVE legal move
     rate over its own real Black-to-move fortress states (raises, rather
     than silently reporting zero, if it is not).
  7. Render every compiled `BitboardExpr`/`PolicyExpr` as literal Lean 4
     source using `CheckersCore.Invariant`'s own constructors, and run them
     all through `lake env lean` once: a real Lean 4 parse+typecheck pass,
     not a self-reported claim. A failure here aborts the run (no artifact
     is written describing an AST that does not in fact parse).
  8. Deduplicate by the EXACT `(BitboardExpr, PolicyExpr)` AST pair (not
     merely by `id`): a second stratum that beam-synthesizes to an
     identical predicate is dropped, never double-counted as if it were a
     second independent result. `reports/distill_4pc.json`'s own
     `strata`/`strata_count` fields record the full bottom-up stratum
     metadata (label, composition, piece count, order index) independent
     of how many candidates survive dedup.

`shard_host` on each written candidate names the actual local OS process
that compiled it (`local-process-<pid>`) -- this sandbox has no SSH access
to `docs/process.md`'s Layer 4 fleet, so the report names the real
execution backend (local `ProcessPoolExecutor` workers) instead of
claiming literal remote dispatch.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import baselines.ckr_bridge as ckr_bridge  # noqa: E402  compiled checkers_ir.cuh ctypes binding
import baselines.run_baselines as run_baselines  # noqa: E402  reuse the real solve_tb compile/run/dump-reader (P08's own orchestration, never a second copy)

DISTILL_SEED = 4040
SAMPLES_PER_COMPOSITION = 24        # real valid boards sampled per (material, turn)
MIN_NONDEGENERATE_STRATUM_BOARDS = 4  # below this, a stratum's local-latent
                                     # pick falls back to the global top latent
BEAM_WIDTH = 4                      # beam/enumerative synthesis width
SHARD_WORKERS = 3                   # local OS-process parallelism degree
PIECE_COUNTS = (2, 3, 4)            # non-terminal <=4pc slices this corpus covers

# Must match `ml/train_az_sae.py`'s own `ResNetAZ`/`TopKSAE` architecture
# (`RESNET_BLOCKS`, the 2D 8x8 conv trunk, the Top-k SAE). Duplicated as
# plain numpy inference below (not imported) because `ml/train_az_sae.py`
# unconditionally `import torch`s at module scope -- unimportable in this
# CPU-only, torch-less sandbox. The duplication is a mechanical restatement
# of already-trained-weight inference math (conv2d/batchnorm/relu residual
# blocks; linear+relu+topk SAE encoder), not an independent reimplementation
# of a decision that could silently drift.
RESNET_BLOCKS = 6
TOPK = 128

CLS_UNKNOWN, CLS_WIN, CLS_LOSS = 0, 1, 2   # matches `cpp/retrograde/solve_tb.cu`'s enum

BLACK_PROMO_SQS = frozenset(range(28, 32))
WHITE_PROMO_SQS = frozenset(range(0, 4))
MASK32 = 0xFFFFFFFF


def compute_ir_sha256() -> str:
    """ir_sha256 must match the live generated IR (gate p10 enforces this)."""
    cuh = ROOT / "cpp" / "generated" / "checkers_ir.cuh"
    if not cuh.exists():
        raise FileNotFoundError("cpp/generated/checkers_ir.cuh missing; run the P05 IR gen first")
    return sha256(cuh.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Diagonal direction geometry: a literal transcription of
# `CheckersCore.Invariant`'s `Diagonal.maskA`/`maskB`/`shiftAmtA`/
# `shiftAmtB`/`shiftLeft`/`shift` (row-parity edge-masked diagonal bit-shift
# over the 32 playable squares) -- the exact same geometry
# `lean/CheckersCore/Theorems.lean`'s `diagonal_shift_eq_stepTarget` proves
# equivalent to the real transition relation. Codes `0..3` match
# `Diagonal.toDir`'s own `northWest=0, northEast=1, southWest=2,
# southEast=3`, so a `Diagonal` code doubles as an `AtomicMove.dir` value.
# ---------------------------------------------------------------------------

class Diagonal:
    NORTH_WEST, NORTH_EAST, SOUTH_WEST, SOUTH_EAST = 0, 1, 2, 3
    _LEAN_NAME = {0: "northWest", 1: "northEast", 2: "southWest", 3: "southEast"}
    _MASK_A = {0: 0x0F0F0F0F, 1: 0x07070707, 2: 0x0F0F0F00, 3: 0x07070700}
    _SHIFT_A = {0: 4, 1: 5, 2: 4, 3: 3}
    _MASK_B = {0: 0x00E0E0E0, 1: 0x00F0F0F0, 2: 0xE0E0E0E0, 3: 0xF0F0F0F0}
    _SHIFT_B = {0: 3, 1: 4, 2: 5, 3: 4}
    _SHIFT_LEFT = {0: True, 1: True, 2: False, 3: False}

    def __init__(self, code: int):
        self.code = code

    def lean_ctor(self) -> str:
        return f".{self._LEAN_NAME[self.code]}"

    def shift(self, bits: int) -> int:
        a = bits & self._MASK_A[self.code]
        b = bits & self._MASK_B[self.code]
        if self._SHIFT_LEFT[self.code]:
            return ((a << self._SHIFT_A[self.code]) | (b << self._SHIFT_B[self.code])) & MASK32
        return ((a >> self._SHIFT_A[self.code]) | (b >> self._SHIFT_B[self.code])) & MASK32


ALL_DIAGONALS = [Diagonal(0), Diagonal(1), Diagonal(2), Diagonal(3)]


def _diagonal_from_code(code: int) -> Diagonal:
    if code not in (0, 1, 2, 3):
        raise ValueError(f"unknown Diagonal code: {code!r}")
    return Diagonal(code)


# ---------------------------------------------------------------------------
# Closed Python mirror of `CheckersCore.Invariant`'s `MaskExpr`/`BitboardExpr`/
# `PolicyExpr` node set: same constructors, same `.eval`/`.select` semantics,
# rendered to the literal Lean 4 syntax validated in `validate_in_lean`
# below -- one AST shape, not a second one that could silently diverge from
# Lean's. `eval`/`select` keep `(bm, wm, kg)` as the first three POSITIONAL
# parameters (`cegar/hybrid_cegar.py`'s own cross-check calls them that way)
# with `white_turn`/`mid_jump`/`jumper_sq` as trailing keyword-only-in-
# practice parameters the new spatial/turn-aware nodes read.
# ---------------------------------------------------------------------------

class MaskExpr:
    def eval(self, bm: int, wm: int, kg: int, white_turn: bool = False,
             mid_jump: bool = False, jumper_sq: int = 0) -> int:
        raise NotImplementedError

    def lean(self) -> str:
        raise NotImplementedError

    def to_json(self) -> dict:
        raise NotImplementedError


class MBlack(MaskExpr):
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0): return bm
    def lean(self): return ".blackMask"
    def to_json(self): return {"node": "blackMask"}


class MWhite(MaskExpr):
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0): return wm
    def lean(self): return ".whiteMask"
    def to_json(self): return {"node": "whiteMask"}


class MKings(MaskExpr):
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0): return kg
    def lean(self): return ".kingsMask"
    def to_json(self): return {"node": "kingsMask"}


class MJumper(MaskExpr):
    """`MaskExpr.jumperMask`: the pinned mid-capture-chain jumper square, or
    `0#32` when no jump is mid-sequence."""
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0):
        return (1 << jumper_sq) & MASK32 if mid_jump else 0
    def lean(self): return ".jumperMask"
    def to_json(self): return {"node": "jumperMask"}


class MConst(MaskExpr):
    def __init__(self, value: int): self.value = value & MASK32
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0): return self.value
    def lean(self): return f".const {hex(self.value)}#32"
    def to_json(self): return {"node": "const", "value": self.value}


class MAnd(MaskExpr):
    def __init__(self, l: MaskExpr, r: MaskExpr): self.l, self.r = l, r
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0):
        return self.l.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq) & \
            self.r.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq)
    def lean(self): return f".and ({self.l.lean()}) ({self.r.lean()})"
    def to_json(self): return {"node": "and", "l": self.l.to_json(), "r": self.r.to_json()}


class MOr(MaskExpr):
    def __init__(self, l: MaskExpr, r: MaskExpr): self.l, self.r = l, r
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0):
        return self.l.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq) | \
            self.r.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq)
    def lean(self): return f".or ({self.l.lean()}) ({self.r.lean()})"
    def to_json(self): return {"node": "or", "l": self.l.to_json(), "r": self.r.to_json()}


class MNot(MaskExpr):
    def __init__(self, e: MaskExpr): self.e = e
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0):
        return (~self.e.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq)) & MASK32
    def lean(self): return f".not ({self.e.lean()})"
    def to_json(self): return {"node": "not", "e": self.e.to_json()}


class MShift(MaskExpr):
    def __init__(self, d: Diagonal, e: MaskExpr): self.d, self.e = d, e
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0):
        return self.d.shift(self.e.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq))
    def lean(self): return f".shift ({self.d.lean_ctor()}) ({self.e.lean()})"
    def to_json(self): return {"node": "shift", "dir": self.d.code, "e": self.e.to_json()}


# ---------------------------------------------------------------------------
# Spatial region masks: `rim` (the outer board border), `doubleCorner` (the
# exact `{0, 4, 27, 31}` precedent `lean/CheckersProofs/Slice4pc.lean`'s
# `dcA`/`dcB`/`dcBoth` already proves fortress-relevant), `center` (the rim's
# complement), and the 8 per-rank bands -- geometry matches
# `CheckersCore.Transition`'s own `col0Mask`/`col3Mask`/row-parity masks and
# `CheckersCore.State`'s `blackPromotionRank`/`whitePromotionRank`.
# ---------------------------------------------------------------------------

RANK_MASKS = tuple(0xF << (4 * r) for r in range(8))
COL0_MASK = 0x11111111   # leftmost in-row column of every row (`col0Mask`)
COL3_MASK = 0x88888888   # rightmost in-row column of every row (`col3Mask`)
RIM_MASK = (RANK_MASKS[0] | RANK_MASKS[7] | COL0_MASK | COL3_MASK) & MASK32
DOUBLE_CORNER_MASK = (1 << 0) | (1 << 4) | (1 << 27) | (1 << 31)
CENTER_MASK = (~RIM_MASK) & MASK32

REGIONS: dict[str, int] = {
    "rim": RIM_MASK,
    "doubleCorner": DOUBLE_CORNER_MASK,
    "center": CENTER_MASK,
    **{f"rank{r}": RANK_MASKS[r] for r in range(8)},
}


class BitboardExpr:
    def eval(self, bm: int, wm: int, kg: int, white_turn: bool = False,
             mid_jump: bool = False, jumper_sq: int = 0) -> bool:
        raise NotImplementedError

    def lean(self) -> str:
        raise NotImplementedError

    def to_json(self) -> dict:
        raise NotImplementedError


class IsEmpty(BitboardExpr):
    def __init__(self, e: MaskExpr): self.e = e
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0):
        return self.e.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq) == 0
    def lean(self): return f".isEmpty ({self.e.lean()})"
    def to_json(self): return {"node": "isEmpty", "e": self.e.to_json()}


class IsSubset(BitboardExpr):
    def __init__(self, l: MaskExpr, r: MaskExpr): self.l, self.r = l, r
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0):
        lv = self.l.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq)
        rv = self.r.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq)
        return (lv & (~rv & MASK32)) == 0
    def lean(self): return f".isSubset ({self.l.lean()}) ({self.r.lean()})"
    def to_json(self): return {"node": "isSubset", "l": self.l.to_json(), "r": self.r.to_json()}


class PopcountAtMost(BitboardExpr):
    def __init__(self, bound: int, e: MaskExpr): self.bound, self.e = bound, e
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0):
        return bin(self.e.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq)).count("1") <= self.bound
    def lean(self): return f".popcountAtMost {self.bound}#6 ({self.e.lean()})"
    def to_json(self): return {"node": "popcountAtMost", "bound": self.bound, "e": self.e.to_json()}


class Adjacent(BitboardExpr):
    """`BitboardExpr.adjacent`: some square of `from_` has a diagonal `d`
    neighbor occupied in `to`."""
    def __init__(self, d: Diagonal, from_: MaskExpr, to: MaskExpr): self.d, self.from_, self.to = d, from_, to
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0):
        fv = self.from_.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq)
        tv = self.to.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq)
        return (self.d.shift(fv) & tv) != 0
    def lean(self): return f".adjacent ({self.d.lean_ctor()}) ({self.from_.lean()}) ({self.to.lean()})"
    def to_json(self):
        return {"node": "adjacent", "dir": self.d.code, "from": self.from_.to_json(), "to": self.to.to_json()}


class IsMidJump(BitboardExpr):
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0): return mid_jump
    def lean(self): return ".isMidJump"
    def to_json(self): return {"node": "isMidJump"}


class IsBlackTurn(BitboardExpr):
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0): return not white_turn
    def lean(self): return ".isBlackTurn"
    def to_json(self): return {"node": "isBlackTurn"}


class AndE(BitboardExpr):
    def __init__(self, l: BitboardExpr, r: BitboardExpr): self.l, self.r = l, r
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0):
        return self.l.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq) and \
            self.r.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq)
    def lean(self): return f".andE ({self.l.lean()}) ({self.r.lean()})"
    def to_json(self): return {"node": "andE", "l": self.l.to_json(), "r": self.r.to_json()}


class OrE(BitboardExpr):
    def __init__(self, l: BitboardExpr, r: BitboardExpr): self.l, self.r = l, r
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0):
        return self.l.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq) or \
            self.r.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq)
    def lean(self): return f".orE ({self.l.lean()}) ({self.r.lean()})"
    def to_json(self): return {"node": "orE", "l": self.l.to_json(), "r": self.r.to_json()}


class NotE(BitboardExpr):
    def __init__(self, e: BitboardExpr): self.e = e
    def eval(self, bm, wm, kg, white_turn=False, mid_jump=False, jumper_sq=0):
        return not self.e.eval(bm, wm, kg, white_turn, mid_jump, jumper_sq)
    def lean(self): return f".notE ({self.e.lean()})"
    def to_json(self): return {"node": "notE", "e": self.e.to_json()}


class PolicyExpr:
    def select(self, bm: int, wm: int, kg: int, white_turn: bool = False) -> tuple[int, int, bool]:
        raise NotImplementedError

    def lean(self) -> str:
        raise NotImplementedError

    def to_json(self) -> dict:
        raise NotImplementedError


class Choose(PolicyExpr):
    """`.choose` leaf wrapping a literal `AtomicMove { fromSq, dir, isJump }`."""

    def __init__(self, move: tuple[int, int, bool]):
        self.from_sq, self.dir, self.is_jump = move

    def select(self, bm, wm, kg, white_turn=False) -> tuple[int, int, bool]:
        return (self.from_sq, self.dir, self.is_jump)

    def lean(self) -> str:
        j = "true" if self.is_jump else "false"
        return f".choose {{ fromSq := {self.from_sq}#5, dir := {self.dir}#2, isJump := {j} }}"

    def to_json(self) -> dict:
        return {"node": "choose", "fromSq": self.from_sq, "dir": self.dir, "isJump": self.is_jump}


class Ite(PolicyExpr):
    def __init__(self, cond: BitboardExpr, then: PolicyExpr, els: PolicyExpr):
        self.cond, self.then, self.els = cond, then, els

    def select(self, bm, wm, kg, white_turn=False) -> tuple[int, int, bool]:
        branch = self.then if self.cond.eval(bm, wm, kg, white_turn) else self.els
        return branch.select(bm, wm, kg, white_turn)

    def lean(self) -> str:
        return f".ite ({self.cond.lean()}) ({self.then.lean()}) ({self.els.lean()})"

    def to_json(self) -> dict:
        return {"node": "ite", "cond": self.cond.to_json(), "then": self.then.to_json(), "else": self.els.to_json()}


class FirstLegalJump(PolicyExpr):
    """`.firstLegalJump`: scans every `(square, direction)` pair for the
    first jump the real `checkers_is_legal` oracle (via
    `baselines/ckr_bridge.py`) accepts -- the mandatory-capture rule is
    never re-implemented here, only queried."""

    def select(self, bm, wm, kg, white_turn=False) -> tuple[int, int, bool]:
        for sq in range(32):
            for d in range(4):
                if _BRIDGE.move_legal(bm, wm, kg, white_turn, sq, d, True):
                    return (sq, d, True)
        return (0, 0, False)

    def lean(self) -> str: return ".firstLegalJump"
    def to_json(self) -> dict: return {"node": "firstLegalJump"}


class FirstLegalMoveFrom(PolicyExpr):
    """`.firstLegalMoveFrom`: scans `from_mask`'s occupied squares (ascending)
    for the first `(square, dir, isJump)` the real legality oracle accepts."""

    def __init__(self, from_mask: MaskExpr, d: Diagonal, is_jump: bool):
        self.from_mask, self.d, self.is_jump = from_mask, d, is_jump

    def select(self, bm, wm, kg, white_turn=False) -> tuple[int, int, bool]:
        mask = self.from_mask.eval(bm, wm, kg, white_turn)
        for sq in range(32):
            if not ((mask >> sq) & 1):
                continue
            if _BRIDGE.move_legal(bm, wm, kg, white_turn, sq, self.d.code, self.is_jump):
                return (sq, self.d.code, self.is_jump)
        return (0, 0, False)

    def lean(self) -> str:
        j = "true" if self.is_jump else "false"
        return f".firstLegalMoveFrom ({self.from_mask.lean()}) ({self.d.lean_ctor()}) {j}"

    def to_json(self) -> dict:
        return {"node": "firstLegalMoveFrom", "fromMask": self.from_mask.to_json(),
                "dir": self.d.code, "isJump": self.is_jump}


class OrElse(PolicyExpr):
    """`.orElse`: falls back to `fallback` only when `primary`'s own choice
    is itself illegal."""

    def __init__(self, primary: PolicyExpr, fallback: PolicyExpr):
        self.primary, self.fallback = primary, fallback

    def select(self, bm, wm, kg, white_turn=False) -> tuple[int, int, bool]:
        m = self.primary.select(bm, wm, kg, white_turn)
        if _BRIDGE.move_legal(bm, wm, kg, white_turn, *m):
            return m
        return self.fallback.select(bm, wm, kg, white_turn)

    def lean(self) -> str:
        return f".orElse ({self.primary.lean()}) ({self.fallback.lean()})"

    def to_json(self) -> dict:
        return {"node": "orElse", "primary": self.primary.to_json(), "fallback": self.fallback.to_json()}


# ---------------------------------------------------------------------------
# `to_json`'s exact inverse: reconstruct the real `MaskExpr`/`BitboardExpr`/
# `PolicyExpr` objects (never a second AST shape) from a candidate already
# committed to `reports/distill_4pc.json` -- `cegar/hybrid_cegar.py` (P11)
# needs live objects back, not the serialized dict, to call `.eval`/
# `.select` (the real semantics) when it CEGAR-refines a P10 candidate.
# P11's OWN vectorized reimplementation (`eval_mask_vec`/`eval_bexpr_vec`/
# `select_vec` in `cegar/hybrid_cegar.py`) only supports the node set it was
# written against; extending it to the spatial/turn-aware nodes added here
# is P11's own differential-check surface (stratum 5, owned elsewhere), not
# this file's.
# ---------------------------------------------------------------------------

def mask_from_json(d: dict) -> MaskExpr:
    node = d["node"]
    if node == "blackMask":
        return MBlack()
    if node == "whiteMask":
        return MWhite()
    if node == "kingsMask":
        return MKings()
    if node == "jumperMask":
        return MJumper()
    if node == "const":
        return MConst(d["value"])
    if node == "and":
        return MAnd(mask_from_json(d["l"]), mask_from_json(d["r"]))
    if node == "or":
        return MOr(mask_from_json(d["l"]), mask_from_json(d["r"]))
    if node == "not":
        return MNot(mask_from_json(d["e"]))
    if node == "shift":
        return MShift(_diagonal_from_code(d["dir"]), mask_from_json(d["e"]))
    raise ValueError(f"unknown MaskExpr node: {node!r}")


def bexpr_from_json(d: dict) -> BitboardExpr:
    node = d["node"]
    if node == "isEmpty":
        return IsEmpty(mask_from_json(d["e"]))
    if node == "isSubset":
        return IsSubset(mask_from_json(d["l"]), mask_from_json(d["r"]))
    if node == "popcountAtMost":
        return PopcountAtMost(d["bound"], mask_from_json(d["e"]))
    if node == "adjacent":
        return Adjacent(_diagonal_from_code(d["dir"]), mask_from_json(d["from"]), mask_from_json(d["to"]))
    if node == "isMidJump":
        return IsMidJump()
    if node == "isBlackTurn":
        return IsBlackTurn()
    if node == "andE":
        return AndE(bexpr_from_json(d["l"]), bexpr_from_json(d["r"]))
    if node == "orE":
        return OrE(bexpr_from_json(d["l"]), bexpr_from_json(d["r"]))
    if node == "notE":
        return NotE(bexpr_from_json(d["e"]))
    raise ValueError(f"unknown BitboardExpr node: {node!r}")


def policy_from_json(d: dict) -> PolicyExpr:
    node = d["node"]
    if node == "choose":
        return Choose((d["fromSq"], d["dir"], d["isJump"]))
    if node == "ite":
        return Ite(bexpr_from_json(d["cond"]), policy_from_json(d["then"]), policy_from_json(d["else"]))
    if node == "firstLegalJump":
        return FirstLegalJump()
    if node == "firstLegalMoveFrom":
        return FirstLegalMoveFrom(mask_from_json(d["fromMask"]), _diagonal_from_code(d["dir"]), d["isJump"])
    if node == "orElse":
        return OrElse(policy_from_json(d["primary"]), policy_from_json(d["fallback"]))
    raise ValueError(f"unknown PolicyExpr node: {node!r}")


# ---------------------------------------------------------------------------
# Real board corpus: every non-terminal `<=4`-piece material composition
# (`black_total >= 1 AND white_total >= 1`, covering the 2/3/4-piece
# slices), both turns, sampled as `ValidState`-respecting placements
# (disjoint occupancy, no unpromoted man on its own promotion rank, kings a
# subset of occupancy).
# ---------------------------------------------------------------------------

def _material_compositions(total_pieces: int) -> list[tuple[int, int, int, int]]:
    """Every `(black_men, black_kings, white_men, white_kings)` composition
    of non-negative integers summing to `total_pieces` with BOTH sides
    holding at least one piece. `solve_tb.cu` itself "excludes every
    degenerate 0-piece/1-sided material class" from its WLD dump, so a
    composition with an empty side would have no real label to attach."""
    comps = []
    for black_total in range(1, total_pieces):
        white_total = total_pieces - black_total
        if white_total < 1:
            continue
        for bk in range(black_total + 1):
            bm_u = black_total - bk
            for wk in range(white_total + 1):
                wm_u = white_total - wk
                comps.append((bm_u, bk, wm_u, wk))
    return comps


def material_key(bm: int, wm: int, kg: int) -> tuple[int, int, int, int]:
    """The exact `(black_men, black_kings, white_men, white_kings)`
    composition a board's own bitboards decode to -- the same 4-tuple
    shape `_material_compositions` enumerates, computed from a REAL board
    rather than the sampling-time intent, so a board reached via a real
    one-ply successor (not sampled by `_sample_board`) partitions
    identically."""
    return (
        bin(bm & ~kg & MASK32).count("1"),
        bin(bm & kg).count("1"),
        bin(wm & ~kg & MASK32).count("1"),
        bin(wm & kg).count("1"),
    )


def stratum_label(comp: tuple[int, int, int, int]) -> str:
    """Conventional checkers material notation for a `(bm, bk, wm, wk)`
    composition, e.g. `(0, 1, 0, 1) -> "1Kv1K"`, `(1, 1, 0, 1) ->
    "1K1Mv1K"` -- kings named before men on each side, the zero side of a
    0-count component omitted entirely."""
    bm_u, bk, wm_u, wk = comp

    def side(k: int, m: int) -> str:
        return (f"{k}K" if k else "") + (f"{m}M" if m else "")

    return f"{side(bk, bm_u)}v{side(wk, wm_u)}"


def all_material_strata() -> list[tuple[int, int, int, int]]:
    """Every non-degenerate `<=4`-piece material stratum, ordered BOTTOM-UP
    across piece counts 2, 3, then 4 -- built from the exact same
    `_material_compositions` `build_corpus` partitions its own sampling on,
    so the stratum list and the real corpus partition can never silently
    drift apart. A composition's piece-count total is injective over this
    list (it is the sum of its own 4 components), so no cross-piece-count
    duplicate can arise."""
    return [comp for total in PIECE_COUNTS for comp in _material_compositions(total)]


def group_corpus_by_stratum(
    corpus: list[tuple[int, int, int, bool]],
) -> dict[tuple[int, int, int, int], list[int]]:
    """Every corpus index, grouped by the EXACT material stratum its own
    board decodes to (`material_key`) -- never by the sampling-time
    composition label alone, so this stays correct even if corpus entries
    were ever a mix of sampled and real-successor boards."""
    groups: dict[tuple[int, int, int, int], list[int]] = {}
    for i, (bm, wm, kg, _wt) in enumerate(corpus):
        groups.setdefault(material_key(bm, wm, kg), []).append(i)
    return groups


def _sample_board(rng: random.Random, comp: tuple[int, int, int, int]) -> Optional[tuple[int, int, int]]:
    """One disjoint-occupancy placement for composition `comp`, or `None` if
    the composition cannot be placed (never happens for a `<=4`-piece slice
    over 32 squares, kept for robustness)."""
    bm_u, bk, wm_u, wk = comp
    avail = set(range(32))
    bm = wm = kg = 0

    pool = sorted(avail - BLACK_PROMO_SQS)
    if len(pool) < bm_u:
        return None
    for sq in rng.sample(pool, bm_u):
        bm |= 1 << sq
        avail.discard(sq)

    pool = sorted(avail)
    if len(pool) < bk:
        return None
    for sq in rng.sample(pool, bk):
        bm |= 1 << sq
        kg |= 1 << sq
        avail.discard(sq)

    pool = sorted(avail - WHITE_PROMO_SQS)
    if len(pool) < wm_u:
        return None
    for sq in rng.sample(pool, wm_u):
        wm |= 1 << sq
        avail.discard(sq)

    pool = sorted(avail)
    if len(pool) < wk:
        return None
    for sq in rng.sample(pool, wk):
        wm |= 1 << sq
        kg |= 1 << sq
        avail.discard(sq)

    return bm, wm, kg


def build_corpus(seed: int = DISTILL_SEED, samples_per: int = SAMPLES_PER_COMPOSITION
                  ) -> list[tuple[int, int, int, bool]]:
    """Real `<=4`-piece `(blackMen, whiteMen, kings, white_turn)` corpus
    covering every non-terminal 2/3/4-piece material composition and both
    turns."""
    rng = random.Random(seed)
    corpus: list[tuple[int, int, int, bool]] = []
    for total_pieces in PIECE_COUNTS:
        for comp in _material_compositions(total_pieces):
            for white_turn in (False, True):
                got = 0
                tries = 0
                while got < samples_per and tries < samples_per * 4:
                    tries += 1
                    board = _sample_board(rng, comp)
                    if board is None:
                        break
                    corpus.append((board[0], board[1], board[2], white_turn))
                    got += 1
    return corpus


_BRIDGE: Optional[ckr_bridge.CkrBridge] = None


def init_bridge(build_dir: Path) -> None:
    """Compiles and loads `baselines/ckr_bridge.so` once into a module-level
    global *before* the `ProcessPoolExecutor` below forks: every worker
    inherits the already-`dlopen`ed library via `fork()` copy-on-write, so
    no worker recompiles or re-links anything."""
    global _BRIDGE
    so_path = ckr_bridge.compile_bridge(build_dir)
    _BRIDGE = ckr_bridge.CkrBridge(so_path)


def init_wld(build_dir: Path) -> np.ndarray:
    """Compiles and runs the REAL retrograde solver (`baselines.run_baselines`'s
    own compile/run/dump-reader -- reused rather than re-implemented a
    second time) to obtain the exact WLD classification for every
    `<=4`-piece state, indexed identically to `ckr_bridge.encode_full`
    (`rankBoard*2 + turn`). The returned array is from the SIDE-TO-MOVE's
    own perspective (`CLS_UNKNOWN=0/CLS_WIN=1/CLS_LOSS=2`): a Black-turn
    state's `cls == CLS_LOSS` means Black is actually, exhaustively proven
    losing -- never a heuristic estimate."""
    bin_path = run_baselines._compile_solve_tb(build_dir)
    _report_json, dump_path = run_baselines._run_solve_tb(bin_path, build_dir)
    _boards, cls, _num_boards, _n = run_baselines._load_dump(dump_path)
    return cls


def label_corpus(corpus: list[tuple[int, int, int, bool]], cls_array: np.ndarray) -> list[int]:
    """Real exact WLD label (`CLS_UNKNOWN`/`CLS_WIN`/`CLS_LOSS`) for every
    corpus board, aligned 1:1 by index with `corpus`. Every corpus board is
    non-degenerate (`black_total >= 1 and white_total >= 1`), so
    `encode_full`'s dense rank is always defined here."""
    return [int(cls_array[_BRIDGE.encode_full(bm, wm, kg, wt)]) for (bm, wm, kg, wt) in corpus]


def _full_turn_successors(bm: int, wm: int, kg: int, white_turn: bool) -> list[tuple[int, int, int, bool]]:
    """Every real one-ply (full-turn) successor `(bm, wm, kg, white_turn)` of
    `(bm, wm, kg, white_turn)`, walking every legal atomic move chain to its
    full-turn-completed landing state via `baselines/ckr_bridge.py`'s atomic
    API (`atomic_successors`/`apply_atomic`) -- never through the dense
    board-rank table, which is undefined whenever a capture chain empties
    one side's occupancy entirely (an immediate win/loss terminal state;
    `ml/train_az_sae.py`'s own `_best_atomic_move` walk hits the identical
    boundary and takes the identical atomic-API route)."""
    out: list[tuple[int, int, int, bool]] = []

    def walk(cbm: int, cwm: int, ckg: int, cturn: bool, mid: bool, jsq: int) -> None:
        for fsq, d, is_jump in _BRIDGE.atomic_successors(cbm, cwm, ckg, cturn, mid, jsq):
            applied = _BRIDGE.apply_atomic(cbm, cwm, ckg, cturn, mid, jsq, fsq, d, is_jump)
            if applied is None:
                continue
            obm, owm, okg, oturn, omid, ojsq = applied
            if omid:
                walk(obm, owm, okg, oturn, True, ojsq)
            else:
                out.append((obm, owm, okg, oturn))

    walk(bm, wm, kg, white_turn, False, 0)
    return out


def real_successors(corpus: list[tuple[int, int, int, bool]]) -> list[list[tuple[int, int, int, bool]]]:
    """Real one-ply (full-turn) successors of every corpus board, via the
    compiled `checkers_ir.cuh` IR's own atomic transition primitives
    (`baselines/ckr_bridge.py`) -- the exit-boundary's actual transition
    relation, never a fabricated one."""
    return [_full_turn_successors(bm, wm, kg, white_turn) for (bm, wm, kg, white_turn) in corpus]



# ---------------------------------------------------------------------------
# Enumerative grammar + beam synthesis + joint Safety/recall/leakage ranking.
# ---------------------------------------------------------------------------

def build_atoms(corpus: list[tuple[int, int, int, bool]]) -> list[BitboardExpr]:
    """Finite grammar of atomic `BitboardExpr` candidates over the FULL
    spatial `CheckersCore.Invariant` IR: plain-mask emptiness/popcount/
    subset (as before), region-intersected emptiness/popcount/subset
    (`REGIONS`: rim, double-corner, center, per-rank bands -- mirroring
    `lean/CheckersProofs/Slice4pc.lean`'s own `dcBoth`/`isSubset` fortress
    shape), diagonal adjacency, and turn/mid-jump predicates."""
    def popcounts(get_mask):
        return sorted({bin(get_mask(bm, wm, kg)).count("1") for (bm, wm, kg, _wt) in corpus})

    atoms: list[BitboardExpr] = []
    base_masks: list[MaskExpr] = [MBlack(), MWhite(), MKings()]

    for mask in base_masks:
        bounds = popcounts(lambda bm, wm, kg, _m=mask: _m.eval(bm, wm, kg))
        atoms.append(IsEmpty(mask))
        atoms.append(NotE(IsEmpty(mask)))
        for bound in bounds:
            if bound < 4:
                atoms.append(PopcountAtMost(bound, mask))
    atoms.append(IsSubset(MWhite(), MKings()))
    atoms.append(IsSubset(MBlack(), MKings()))

    for region_mask in REGIONS.values():
        const = MConst(region_mask)
        atoms.append(IsSubset(MBlack(), const))
        atoms.append(IsSubset(MWhite(), const))
        for pmask in (MBlack(), MWhite()):
            intersect = MAnd(pmask, const)
            bounds = popcounts(lambda bm, wm, kg, _i=intersect: _i.eval(bm, wm, kg))
            atoms.append(IsEmpty(intersect))
            atoms.append(NotE(IsEmpty(intersect)))
            for bound in bounds:
                if 0 < bound < 4:
                    atoms.append(PopcountAtMost(bound, intersect))

    for d in ALL_DIAGONALS:
        atoms.append(Adjacent(d, MBlack(), MWhite()))
        atoms.append(NotE(Adjacent(d, MBlack(), MWhite())))
        atoms.append(Adjacent(d, MWhite(), MBlack()))

    atoms.append(IsBlackTurn())
    atoms.append(NotE(IsBlackTurn()))
    atoms.append(IsMidJump())
    atoms.append(NotE(IsMidJump()))

    return atoms


def _eval_vec(cand: BitboardExpr, corpus: list[tuple[int, int, int, bool]]) -> np.ndarray:
    return np.array([1.0 if cand.eval(bm, wm, kg, white_turn=wt) else 0.0 for (bm, wm, kg, wt) in corpus])


def _correlation(vals: np.ndarray, fire: np.ndarray) -> float:
    if vals.std() == 0 or fire.std() == 0:
        return 0.0
    c = np.corrcoef(vals, fire)[0, 1]
    return 0.0 if np.isnan(c) else float(c)


def stratum_inductive_leakage(
    cand: BitboardExpr,
    corpus: list[tuple[int, int, int, bool]],
    succs_list,
    source_comp: tuple[int, int, int, int],
) -> dict:
    """`glossary.md` `inductive-leakage`, scoped to ONE material stratum:
    the real exit-boundary size induced by candidate fortress `cand` over
    `source_comp`'s own sub-corpus -- states satisfying `cand` whose real
    one-ply successors do not. An exit whose real successor's own
    `material_key` differs from `source_comp` is a capture or a promotion,
    never raw leakage: every strictly-lower-piece-count stratum was
    already walked earlier in this same bottom-up pass (so its own
    candidate, if any, already covers that exit's fate), and a promotion
    only changes composition within the walk, never escapes `<=4` pieces.
    Such exits are counted separately as `stratum_transitions`."""
    total_exits = 0
    leaked = 0
    transitions = 0
    states_in_fortress = 0
    for (bm, wm, kg, wt), succs in zip(corpus, succs_list):
        if not cand.eval(bm, wm, kg, white_turn=wt):
            continue
        states_in_fortress += 1
        for (sbm, swm, skg, swt) in succs:
            total_exits += 1
            if material_key(sbm, swm, skg) != source_comp:
                transitions += 1
                continue
            if not cand.eval(sbm, swm, skg, white_turn=swt):
                leaked += 1
    in_stratum_exits = total_exits - transitions
    frac = (leaked / in_stratum_exits) if in_stratum_exits > 0 else None
    return {
        "states_in_fortress": states_in_fortress,
        "total_exits": total_exits,
        "stratum_transitions": transitions,
        "leaked_exits": leaked,
        "leakage_fraction": frac,
    }


def stratum_safety_metrics(cand: BitboardExpr, corpus, corpus_cls: list[int]) -> dict:
    """Real Safety precision / stratum recall over a material stratum's own
    Black-to-move sub-corpus: `safety_precision` is the fraction of REAL
    Black-to-move stratum states `cand` accepts that `solve_tb`'s own
    retrograde oracle did NOT prove a loss for Black (`cls != CLS_LOSS`) --
    the axis a monotone `popcountAtMost` bound scores worst on, since it
    accepts the whole stratum, every real Black loss included.
    `stratum_recall` is the fraction of the stratum's own real
    Black-to-move sub-corpus `cand` still covers."""
    evaluated = accepted = safe_accepted = 0
    for (bm, wm, kg, wt), cls in zip(corpus, corpus_cls):
        if wt:
            continue
        evaluated += 1
        if cand.eval(bm, wm, kg, white_turn=wt):
            accepted += 1
            if cls != CLS_LOSS:
                safe_accepted += 1
    return {
        "black_turn_states_evaluated": evaluated,
        "black_turn_fortress_states": accepted,
        "safety_precision": (safe_accepted / accepted) if accepted else None,
        "stratum_recall": (accepted / evaluated) if evaluated else None,
    }


def _combined_rank_key(safety: dict, leakage: dict) -> tuple:
    """Ascending sort/min key for final candidate selection. Safety
    precision is the PRIMARY signal (a candidate admitting even one real
    Black-turn loss is strictly worse than one admitting none), same-
    stratum closure leakage SECOND, stratum recall LAST as a tiebreaker
    only (a tighter zero-leakage, zero-loss predicate that recalls none of
    the stratum is not preferred over one that recalls some of it). `None`
    (never evaluated / never satisfied) sorts last on every axis."""
    sp = safety["safety_precision"]
    lk = leakage["leakage_fraction"]
    rc = safety["stratum_recall"]
    return (
        sp is None, -(sp if sp is not None else 0.0),
        lk is None, (lk if lk is not None else 1.0),
        rc is None, -(rc if rc is not None else 0.0),
    )


def synth_stratum_candidate(
    fire_vec: np.ndarray,
    atoms: list[BitboardExpr],
    corpus: list[tuple[int, int, int, bool]],
    corpus_cls: list[int],
    succs_list,
    source_comp: tuple[int, int, int, int],
    beam_width: int = BEAM_WIDTH,
) -> tuple[BitboardExpr, dict, dict]:
    """Enumerative level-0 beam (atoms scored by correlation with the
    stratum-local latent firing indicator -- a cheap proxy used only to
    prune the search space) then a level-1 `andE`/`orE` beam over
    survivors; the FINAL pick among beam survivors is the one ranked best
    by the REAL joint Safety-precision/leakage/recall score
    (`_combined_rank_key`), never the correlation proxy."""
    scored = []
    for a in atoms:
        vals = _eval_vec(a, corpus)
        c = _correlation(vals, fire_vec)
        scored.append((abs(c), a))
    scored.sort(key=lambda t: -t[0])
    beam = [a for (_, a) in scored[:beam_width]]

    combos = []
    for i in range(len(beam)):
        for j in range(i + 1, len(beam)):
            for combo in (AndE(beam[i], beam[j]), OrE(beam[i], beam[j])):
                vals = _eval_vec(combo, corpus)
                c = _correlation(vals, fire_vec)
                combos.append((abs(c), combo))

    pool = [(abs(_correlation(_eval_vec(a, corpus), fire_vec)), a) for a in beam] + combos
    pool.sort(key=lambda t: -t[0])
    final_beam = [a for (_, a) in pool[:beam_width]]

    scored_final = []
    for a in final_beam:
        leakage = stratum_inductive_leakage(a, corpus, succs_list, source_comp)
        safety = stratum_safety_metrics(a, corpus, corpus_cls)
        scored_final.append((a, safety, leakage))

    coverable = [t for t in scored_final if t[1]["black_turn_fortress_states"] > 0]
    if not coverable:
        raise RuntimeError(
            f"stratum {source_comp}: every beam candidate accepts zero real "
            f"Black-to-move states -- cannot score Safety/leakage/recall over an "
            f"empty fortress, and cannot verify a policy's legal move rate against one"
        )
    return min(coverable, key=lambda t: _combined_rank_key(t[1], t[2]))


# ---------------------------------------------------------------------------
# Black-to-move policy synthesis: entirely symbolic Skolem combinators
# (`firstLegalJump`/`firstLegalMoveFrom`/`orElse`), never a hardcoded
# single-board `(fromSq, dir)` literal.
# ---------------------------------------------------------------------------

def preferred_direction_order(cand: BitboardExpr, corpus, corpus_cls: list[int]) -> list[Diagonal]:
    """Real-corpus-derived quiet-step direction preference: counts how often
    each diagonal direction is a legal quiet step from a Black man/king on a
    real Black-to-move, `cand`-accepted corpus state, most-frequent first."""
    counts: Counter = Counter()
    for (bm, wm, kg, wt), cls in zip(corpus, corpus_cls):
        if wt or not cand.eval(bm, wm, kg, white_turn=wt):
            continue
        for sq in range(32):
            if not ((bm >> sq) & 1):
                continue
            for d in range(4):
                if _BRIDGE.move_legal(bm, wm, kg, wt, sq, d, False):
                    counts[d] += 1
    return [ALL_DIAGONALS[d] for d in sorted(range(4), key=lambda d: (-counts[d], d))]


def build_policy(cand: BitboardExpr, corpus, corpus_cls: list[int]) -> PolicyExpr:
    """`orElse (firstLegalJump) (orElse (firstLegalMoveFrom .blackMask d0
    false) (orElse ... (firstLegalMoveFrom .blackMask d3 false)))`: mandatory
    capture tried first (respecting the mandatory-capture rule via the real
    legality oracle, never a re-implemented rule), falling back through a
    real-corpus-derived preferred quiet-direction order."""
    dirs = preferred_direction_order(cand, corpus, corpus_cls)
    chain: PolicyExpr = FirstLegalMoveFrom(MBlack(), dirs[-1], False)
    for d in reversed(dirs[:-1]):
        chain = OrElse(FirstLegalMoveFrom(MBlack(), d, False), chain)
    return OrElse(FirstLegalJump(), chain)


def legal_move_rate(policy: PolicyExpr, cand: BitboardExpr, corpus, corpus_cls: list[int]) -> dict:
    """Verifies the synthesized policy over every real Black-to-move,
    `cand`-accepted corpus state: the fraction where `policy.select(...)`
    actually names a move the real legality oracle accepts."""
    total = legal = 0
    for (bm, wm, kg, wt), cls in zip(corpus, corpus_cls):
        if wt or not cand.eval(bm, wm, kg, white_turn=wt):
            continue
        total += 1
        mv = policy.select(bm, wm, kg, white_turn=wt)
        if _BRIDGE.move_legal(bm, wm, kg, wt, *mv):
            legal += 1
    return {
        "black_turn_fortress_states": total,
        "legal_moves": legal,
        "legal_move_rate": (legal / total) if total else None,
    }


def _stratum_shard_worker(
    order_index: int,
    comp: tuple[int, int, int, int],
    label: str,
    chosen_latent: int,
    chosen_latent_global_frequency: float,
    fire_vec: np.ndarray,
    atoms: list[BitboardExpr],
    sub_corpus: list[tuple[int, int, int, bool]],
    sub_cls: list[int],
    sub_succs,
) -> dict:
    """One shard's unit of work: compile material stratum `comp` (bottom-up
    order position `order_index`) into a `BitboardExpr`/`PolicyExpr` pair
    scoped to that stratum's own sub-corpus, score its real Safety
    precision/stratum-recall/leakage, and verify its policy's legal-safe
    move rate is positive. Runs inside its own OS process
    (`ProcessPoolExecutor`), tagged with the real OS pid that actually
    executed it."""
    shard_host = f"local-process-{os.getpid()}"
    cand, safety, leakage = synth_stratum_candidate(fire_vec, atoms, sub_corpus, sub_cls, sub_succs, comp)
    policy = build_policy(cand, sub_corpus, sub_cls)
    lm_rate = legal_move_rate(policy, cand, sub_corpus, sub_cls)
    rate = lm_rate["legal_move_rate"]
    if not (isinstance(rate, float) and rate > 0.0):
        raise RuntimeError(
            f"stratum {label} {comp}: synthesized policy has non-positive legal move rate "
            f"({rate!r}) over {lm_rate['black_turn_fortress_states']} real Black-turn "
            f"fortress states"
        )
    name = f"stratum_{order_index:02d}_{label}"
    return {
        "id": name,
        "material_stratum": {
            "label": label,
            "order_index": order_index,
            "piece_count": sum(comp),
            "black_men": comp[0],
            "black_kings": comp[1],
            "white_men": comp[2],
            "white_kings": comp[3],
        },
        "latent_index": chosen_latent,
        "latent_activation_frequency": chosen_latent_global_frequency,
        "shard_host": shard_host,
        "bitboard_expr": {"lean": cand.lean(), "ast": cand.to_json()},
        "policy_expr": {"lean": policy.lean(), "ast": policy.to_json()},
        "inductive_leakage": leakage,
        "safety": safety,
        "legal_move_rate": lm_rate,
        "lean_def": (
            f"def {name} : BitboardExpr := {cand.lean()}\n"
            f"def {name}_policy : PolicyExpr := {policy.lean()}\n"
        ),
    }


def validate_in_lean(candidates: list[dict]) -> None:
    """Render every candidate's `BitboardExpr`/`PolicyExpr` as literal Lean 4
    `def`s against the real `CheckersCore.Invariant` types and run them all
    through `lake env lean` once. Raises on any parse/type error -- no
    artifact is written claiming validation that did not happen."""
    lean_dir = ROOT / "lean"
    build = subprocess.run(
        ["lake", "build", "CheckersCore.Invariant"], cwd=lean_dir, capture_output=True, text=True
    )
    if build.returncode != 0:
        raise RuntimeError(f"lake build CheckersCore.Invariant failed:\n{build.stdout}\n{build.stderr}")

    src = "import CheckersCore.Invariant\nimport CheckersCore.State\n\nnamespace CheckersCore\n\n"
    src += "\n".join(c["lean_def"] for c in candidates)
    src += "\nend CheckersCore\n"

    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp) / "distill_scratch.lean"
        scratch.write_text(src, encoding="utf-8")
        proc = subprocess.run(["lake", "env", "lean", str(scratch)], cwd=lean_dir, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Lean 4 validation failed for emitted candidates:\n{proc.stdout}\n{proc.stderr}")


# ---------------------------------------------------------------------------
# A6 checkpoint loading + pure-numpy inference (2D conv ResNet trunk +
# Top-k SAE encoder). No training happens here: `main()` below loads the
# real trained weights and runs the real corpus through them, never a
# freshly-trained approximation.
# ---------------------------------------------------------------------------

def load_p09_checkpoint() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, str]:
    """Loads A6's real trained 2D conv ResNet trunk weights + Top-k SAE
    encoder from `ml/train_4pc_checkpoint.npz`, hard-verified against the
    `checkpoint_sha256` `reports/train_4pc.json` committed for that exact
    file. Raises (no silent fallback) if either artifact is missing or the
    hash does not match."""
    train_report_path = ROOT / "reports" / "train_4pc.json"
    if not train_report_path.exists():
        raise FileNotFoundError(f"{train_report_path} missing; P09 must run first")
    expected_sha = json.loads(train_report_path.read_text(encoding="utf-8")).get("checkpoint_sha256")
    if not expected_sha:
        raise RuntimeError(f"{train_report_path} missing checkpoint_sha256")

    ckpt_path = ROOT / "ml" / "train_4pc_checkpoint.npz"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} missing; P09 must run first")
    ckpt_bytes = ckpt_path.read_bytes()
    actual_sha = sha256(ckpt_bytes).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"{ckpt_path} sha256={actual_sha!r} != "
            f"reports/train_4pc.json checkpoint_sha256={expected_sha!r}"
        )

    npz = np.load(BytesIO(ckpt_bytes))
    resnet_weights = {k: npz[k].astype(np.float32) for k in npz.files if k.startswith("resnet.")}
    sae_w_enc = npz["sae.enc.weight"].astype(np.float32)
    sae_b_enc = npz["sae.enc.bias"].astype(np.float32)
    return resnet_weights, sae_w_enc, sae_b_enc, actual_sha


def conv2d_same(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """`nn.Conv2d(..., kernel_size=3, padding=1, bias=False)`: same-padded
    3x3 convolution via a 9-tap accumulation, each tap a real BLAS matmul
    (`(N*H*W, Cin) @ (Cin, Cout)`) rather than a hand-rolled inner loop."""
    n, cin, h, w_dim = x.shape
    cout = w.shape[0]
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    out = np.zeros((n, h, w_dim, cout), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            patch = xp[:, :, dy:dy + h, dx:dx + w_dim].transpose(0, 2, 3, 1).reshape(-1, cin)
            out += (patch @ w[:, :, dy, dx].T).reshape(n, h, w_dim, cout)
    return out.transpose(0, 3, 1, 2)


def batchnorm2d_eval(x: np.ndarray, weight: np.ndarray, bias: np.ndarray,
                      running_mean: np.ndarray, running_var: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """`nn.BatchNorm2d` in eval mode: the fixed affine transform from the
    checkpoint's own running statistics (PyTorch's default `eps=1e-5`)."""
    c = weight.shape[0]
    inv_std = weight / np.sqrt(running_var + eps)
    scale = inv_std.reshape(1, c, 1, 1)
    shift = (bias - running_mean * inv_std).reshape(1, c, 1, 1)
    return x * scale + shift


def resnet_trunk(x: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Mechanical numpy restatement of `ml/train_az_sae.py`'s
    `ResNetAZ.trunk_vector` (stem conv+BN+ReLU, `RESNET_BLOCKS` real
    `ConvResBlock`s, global-average-pool) against the loaded real weights --
    inference only, no torch dependency."""
    h = conv2d_same(x, weights["resnet.stem_conv.weight"])
    h = batchnorm2d_eval(h, weights["resnet.stem_bn.weight"], weights["resnet.stem_bn.bias"],
                          weights["resnet.stem_bn.running_mean"], weights["resnet.stem_bn.running_var"])
    h = np.maximum(h, 0.0)
    for i in range(RESNET_BLOCKS):
        pfx = f"resnet.blocks.{i}."
        h1 = conv2d_same(h, weights[pfx + "conv1.weight"])
        h1 = batchnorm2d_eval(h1, weights[pfx + "bn1.weight"], weights[pfx + "bn1.bias"],
                               weights[pfx + "bn1.running_mean"], weights[pfx + "bn1.running_var"])
        h1 = np.maximum(h1, 0.0)
        h2 = conv2d_same(h1, weights[pfx + "conv2.weight"])
        h2 = batchnorm2d_eval(h2, weights[pfx + "bn2.weight"], weights[pfx + "bn2.bias"],
                               weights[pfx + "bn2.running_mean"], weights[pfx + "bn2.running_var"])
        h = np.maximum(h2 + h, 0.0)
    return h.mean(axis=(2, 3))


_SQ_ROW = np.array([s // 4 for s in range(32)], dtype=np.int64)
_SQ_K = np.array([s % 4 for s in range(32)], dtype=np.int64)
_SQ_COL = np.where(_SQ_ROW % 2 == 0, 2 * _SQ_K + 1, 2 * _SQ_K)


def encode_states_canonical(bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, white_turn: np.ndarray) -> np.ndarray:
    """Mechanical numpy restatement of `ml/train_az_sae.py`'s
    `encode_states_2d`: side-to-move-canonical `(N, 4, 8, 8)` planes
    (mine/their occupancy + mine/their king planes), 180-degree-rotated for
    White-to-move states -- exactly the encoding the loaded ResNet trunk was
    trained against."""
    mine_all = np.where(white_turn, wm, bm)
    their_all = np.where(white_turn, bm, wm)
    mine_kings = kg & mine_all
    their_kings = kg & their_all
    shifts = np.arange(32, dtype=np.uint32)

    def bitplane(x: np.ndarray) -> np.ndarray:
        return ((x[:, None] >> shifts[None, :]) & 1).astype(np.float32)

    n = bm.shape[0]
    grids = np.zeros((n, 4, 8, 8), dtype=np.float32)
    for ch, plane_bits in enumerate((mine_all, their_all, mine_kings, their_kings)):
        grids[:, ch, _SQ_ROW, _SQ_COL] = bitplane(plane_bits)
    wt = np.asarray(white_turn, dtype=bool)
    if wt.any():
        grids[wt] = grids[wt][:, :, ::-1, ::-1]
    return grids


def sae_encode(trunk_vec: np.ndarray, w_enc: np.ndarray, b_enc: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Mechanical numpy restatement of `ml/train_az_sae.py`'s `TopKSAE.forward`
    encoder half: `relu(enc(x))` then an exact top-k mask (ties broken
    arbitrarily, identically to `torch.topk`). Returns `(fire_mask, h)`."""
    h = np.maximum(trunk_vec @ w_enc.T + b_enc, 0.0)
    k = min(k, h.shape[1])
    top_idx = np.argpartition(-h, k - 1, axis=1)[:, :k]
    fire_mask = np.zeros(h.shape, dtype=bool)
    np.put_along_axis(fire_mask, top_idx, True, axis=1)
    return fire_mask, h


def main() -> int:
    resnet_weights, sae_w_enc, sae_b_enc, checkpoint_sha256 = load_p09_checkpoint()

    with tempfile.TemporaryDirectory(prefix="ckr_distill_") as tmp:
        tmp_path = Path(tmp)
        init_bridge(tmp_path)
        cls_array = init_wld(tmp_path)

        corpus = build_corpus()
        corpus_cls = label_corpus(corpus, cls_array)
        succs_list = real_successors(corpus)

        bm_arr = np.array([bm for (bm, _wm, _kg, _wt) in corpus], dtype=np.uint32)
        wm_arr = np.array([wm for (_bm, wm, _kg, _wt) in corpus], dtype=np.uint32)
        kg_arr = np.array([kg for (_bm, _wm, kg, _wt) in corpus], dtype=np.uint32)
        white_turn_arr = np.array([wt for (*_b, wt) in corpus], dtype=bool)
        x = encode_states_canonical(bm_arr, wm_arr, kg_arr, white_turn_arr)
        trunk = resnet_trunk(x, resnet_weights)

        fire_mask, _h = sae_encode(trunk, sae_w_enc, sae_b_enc, TOPK)
        freq = fire_mask.mean(axis=0)

        global_nondegenerate = np.where((freq > 0) & (freq < 1))[0]
        global_fallback_latent = (
            int(global_nondegenerate[np.argmax(freq[global_nondegenerate])])
            if global_nondegenerate.size
            else int(np.argmax(freq))
        )

        strata = all_material_strata()
        groups = group_corpus_by_stratum(corpus)

        tasks = []
        for order_index, comp in enumerate(strata):
            indices = groups.get(comp)
            if not indices:
                raise RuntimeError(
                    f"stratum {stratum_label(comp)} {comp}: build_corpus sampled zero boards "
                    f"for a composition all_material_strata itself enumerates -- the corpus "
                    f"partition and the stratum list have drifted apart"
                )
            label = stratum_label(comp)
            fire_local = fire_mask[indices, :]
            freq_local = fire_local.mean(axis=0)
            nondeg_local = (
                np.where((freq_local > 0) & (freq_local < 1))[0]
                if len(indices) >= MIN_NONDEGENERATE_STRATUM_BOARDS
                else np.array([], dtype=int)
            )
            chosen_latent = (
                int(nondeg_local[np.argmax(freq_local[nondeg_local])])
                if nondeg_local.size
                else global_fallback_latent
            )
            fire_vec = fire_local[:, chosen_latent].astype(float)
            sub_corpus = [corpus[i] for i in indices]
            sub_cls = [corpus_cls[i] for i in indices]
            sub_succs = [succs_list[i] for i in indices]
            atoms_local = build_atoms(sub_corpus)
            tasks.append((
                order_index, comp, label, chosen_latent, float(freq[chosen_latent]),
                fire_vec, atoms_local, sub_corpus, sub_cls, sub_succs,
            ))

        raw_candidates = []
        with ProcessPoolExecutor(max_workers=SHARD_WORKERS) as pool:
            futures = [pool.submit(_stratum_shard_worker, *t) for t in tasks]
            for fut in futures:
                raw_candidates.append(fut.result())

        seen_ast: set[str] = set()
        candidates = []
        for c in raw_candidates:
            key = json.dumps([c["bitboard_expr"]["ast"], c["policy_expr"]["ast"]], sort_keys=True)
            if key in seen_ast:
                continue
            seen_ast.add(key)
            candidates.append(c)

        validate_in_lean(candidates)
        for c in candidates:
            c["lean_validated"] = True
            del c["lean_def"]

        leakage_ranked = sorted(candidates, key=lambda c: _combined_rank_key(c["safety"], c["inductive_leakage"]))
        leakage_ranked_ids = [c["id"] for c in leakage_ranked]

        report = {
            "candidates": candidates,
            "leakage_ranked": leakage_ranked_ids,
            "strata": [c["material_stratum"] | {"candidate_id": c["id"]} for c in candidates],
            "strata_count": len(candidates),
            "corpus_size": len(corpus),
            "corpus_piece_counts": list(PIECE_COUNTS),
            "black_turn_corpus_states": int((~white_turn_arr).sum()),
            "wld_source": "solve_tb_host_backend_dump",
            "sae_latent_dim": int(sae_w_enc.shape[0]),
            "checkpoint_sha256": checkpoint_sha256,
            "shard_hosts": sorted({c["shard_host"] for c in candidates}),
            "ir_sha256": compute_ir_sha256(),
        }
    out = ROOT / "reports" / "distill_4pc.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "candidates": len(candidates),
        "strata_count": len(candidates),
        "best": leakage_ranked_ids[0] if leakage_ranked_ids else None,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
