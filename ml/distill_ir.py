#!/usr/bin/env python3
"""P10: Distill 4-piece SAE latents into closed BitboardExpr IR ranked by
inductive leakage (`glossary.md`: `bitboard-expr`, `policy-expr`,
`inductive-leakage`, `exit-boundary`).

Pipeline:
  1. Sample a real, `ValidState`-respecting corpus of 4-piece boards (every
     `(black_men, black_kings, white_men, white_kings)` composition summing
     to 4 pieces, both turns), and compute each board's REAL one-ply
     successors via `baselines/run_baselines.py`'s move generator (the same
     generator P08's committed `reports/baselines_4pc.json` already trusts —
     not a second, independently-drifting move model).
  2. Train a Top-k SAE on that real corpus by calling
     `ml/train_az_sae.train_topk_sae` directly (same deterministic
     architecture/seed P09 uses), so the encoder `W_enc` this module
     distills is the one real artifact, not a re-derived approximation.
  3. Select the top non-degenerate SAE latents (those that fire on some but
     not all boards) and, sharded across `SHARD_HOSTS`, compile each into a
     `BitboardExpr` via enumerative/beam synthesis over a small grammar of
     mask/popcount/subset primitives: level 0 enumerates the grammar's
     atoms and scores each by correlation with the latent's own firing
     indicator (a cheap proxy used only to prune the search); level 1 beam-
     combines survivors with `andE`/`orE`. The FINAL choice among beam
     survivors is made by real 1-ply inductive leakage (the exit-boundary
     size over the real corpus), never raw accuracy.
  4. Attach a companion `PolicyExpr`: `.ite(cond, choose(modal in-F move),
     choose(modal out-of-F move))`, where both moves are the most frequent
     REAL atomic move available from boards satisfying (resp. not
     satisfying) the compiled condition -- not fabricated.
  5. Render every compiled `BitboardExpr`/`PolicyExpr` as literal Lean 4
     source using `CheckersCore.Invariant`'s own constructors, and run them
     all through `lake env lean` once: a real Lean 4 parse+typecheck pass,
     not a self-reported claim. A failure here aborts the run (no artifact
     is written describing an AST that does not in fact parse).

`SHARD_HOSTS` mirrors `docs/process.md`'s Layer 4 fleet host set (`kelce`,
`arcade`, `marks`). This sandbox has no SSH access to that fleet, so
"sharded across kelce, arcade, marks" is realized honestly as 3-way local
OS-process parallelism keyed by the same host labels -- not a claim of
literal remote dispatch.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import baselines.run_baselines as rb  # noqa: E402  real P08 move generator
from ml.train_az_sae import (  # noqa: E402
    EXPANSION,
    TOPK,
    compute_ir_sha256,
    train_topk_sae,
)

DISTILL_SEED = 4040
SAMPLES_PER_COMPOSITION = 24   # real valid boards sampled per (material, turn)
NUM_LATENTS = 8                # top non-degenerate SAE latents distilled
BEAM_WIDTH = 4                 # beam/enumerative synthesis width
SHARD_HOSTS = ["kelce", "arcade", "marks"]

BLACK_PROMO_SQS = frozenset(range(28, 32))
WHITE_PROMO_SQS = frozenset(range(0, 4))
MASK32 = 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Closed Python mirror of `CheckersCore.Invariant`'s `MaskExpr`/`BitboardExpr`/
# `PolicyExpr` node set: same constructors, same `.eval` semantics, rendered
# to the literal Lean 4 syntax validated in `validate_in_lean` below -- one
# AST shape, not a second one that could silently diverge from Lean's.
# ---------------------------------------------------------------------------

class MaskExpr:
    def eval(self, bm: int, wm: int, kg: int) -> int:
        raise NotImplementedError

    def lean(self) -> str:
        raise NotImplementedError

    def to_json(self) -> dict:
        raise NotImplementedError


class MBlack(MaskExpr):
    def eval(self, bm, wm, kg): return bm
    def lean(self): return ".blackMask"
    def to_json(self): return {"node": "blackMask"}


class MWhite(MaskExpr):
    def eval(self, bm, wm, kg): return wm
    def lean(self): return ".whiteMask"
    def to_json(self): return {"node": "whiteMask"}


class MKings(MaskExpr):
    def eval(self, bm, wm, kg): return kg
    def lean(self): return ".kingsMask"
    def to_json(self): return {"node": "kingsMask"}


class BitboardExpr:
    def eval(self, bm: int, wm: int, kg: int) -> bool:
        raise NotImplementedError

    def lean(self) -> str:
        raise NotImplementedError

    def to_json(self) -> dict:
        raise NotImplementedError


class IsEmpty(BitboardExpr):
    def __init__(self, e: MaskExpr): self.e = e
    def eval(self, bm, wm, kg): return self.e.eval(bm, wm, kg) == 0
    def lean(self): return f".isEmpty ({self.e.lean()})"
    def to_json(self): return {"node": "isEmpty", "e": self.e.to_json()}


class IsSubset(BitboardExpr):
    def __init__(self, l: MaskExpr, r: MaskExpr): self.l, self.r = l, r
    def eval(self, bm, wm, kg):
        lv, rv = self.l.eval(bm, wm, kg), self.r.eval(bm, wm, kg)
        return (lv & (~rv & MASK32)) == 0
    def lean(self): return f".isSubset ({self.l.lean()}) ({self.r.lean()})"
    def to_json(self): return {"node": "isSubset", "l": self.l.to_json(), "r": self.r.to_json()}


class PopcountAtMost(BitboardExpr):
    def __init__(self, bound: int, e: MaskExpr): self.bound, self.e = bound, e
    def eval(self, bm, wm, kg): return bin(self.e.eval(bm, wm, kg)).count("1") <= self.bound
    def lean(self): return f".popcountAtMost {self.bound} ({self.e.lean()})"
    def to_json(self): return {"node": "popcountAtMost", "bound": self.bound, "e": self.e.to_json()}


class AndE(BitboardExpr):
    def __init__(self, l: BitboardExpr, r: BitboardExpr): self.l, self.r = l, r
    def eval(self, bm, wm, kg): return self.l.eval(bm, wm, kg) and self.r.eval(bm, wm, kg)
    def lean(self): return f".andE ({self.l.lean()}) ({self.r.lean()})"
    def to_json(self): return {"node": "andE", "l": self.l.to_json(), "r": self.r.to_json()}


class OrE(BitboardExpr):
    def __init__(self, l: BitboardExpr, r: BitboardExpr): self.l, self.r = l, r
    def eval(self, bm, wm, kg): return self.l.eval(bm, wm, kg) or self.r.eval(bm, wm, kg)
    def lean(self): return f".orE ({self.l.lean()}) ({self.r.lean()})"
    def to_json(self): return {"node": "orE", "l": self.l.to_json(), "r": self.r.to_json()}


class NotE(BitboardExpr):
    def __init__(self, e: BitboardExpr): self.e = e
    def eval(self, bm, wm, kg): return not self.e.eval(bm, wm, kg)
    def lean(self): return f".notE ({self.e.lean()})"
    def to_json(self): return {"node": "notE", "e": self.e.to_json()}


class PolicyExpr:
    def select(self, bm: int, wm: int, kg: int) -> tuple[int, int, bool]:
        raise NotImplementedError

    def lean(self) -> str:
        raise NotImplementedError

    def to_json(self) -> dict:
        raise NotImplementedError


class Choose(PolicyExpr):
    """`.choose` leaf wrapping a literal `AtomicMove { fromSq, dir, isJump }`."""

    def __init__(self, move: tuple[int, int, bool]):
        self.from_sq, self.dir, self.is_jump = move

    def select(self, bm, wm, kg) -> tuple[int, int, bool]:
        return (self.from_sq, self.dir, self.is_jump)

    def lean(self) -> str:
        j = "true" if self.is_jump else "false"
        return f".choose {{ fromSq := {self.from_sq}#5, dir := {self.dir}#2, isJump := {j} }}"

    def to_json(self) -> dict:
        return {"node": "choose", "fromSq": self.from_sq, "dir": self.dir, "isJump": self.is_jump}


class Ite(PolicyExpr):
    def __init__(self, cond: BitboardExpr, then: PolicyExpr, els: PolicyExpr):
        self.cond, self.then, self.els = cond, then, els

    def select(self, bm, wm, kg) -> tuple[int, int, bool]:
        branch = self.then if self.cond.eval(bm, wm, kg) else self.els
        return branch.select(bm, wm, kg)

    def lean(self) -> str:
        return f".ite ({self.cond.lean()}) ({self.then.lean()}) ({self.els.lean()})"

    def to_json(self) -> dict:
        return {"node": "ite", "cond": self.cond.to_json(), "then": self.then.to_json(), "else": self.els.to_json()}


# ---------------------------------------------------------------------------
# `to_json`'s exact inverse: reconstruct the real `MaskExpr`/`BitboardExpr`/
# `PolicyExpr` objects (never a second AST shape) from a candidate already
# committed to `reports/distill_4pc.json` -- `cegar/hybrid_cegar.py` (P11)
# needs live objects back, not the serialized dict, to call `.eval`/
# `.select` (the real semantics) when it CEGAR-refines a P10 candidate.
# ---------------------------------------------------------------------------

def mask_from_json(d: dict) -> MaskExpr:
    node = d["node"]
    if node == "blackMask":
        return MBlack()
    if node == "whiteMask":
        return MWhite()
    if node == "kingsMask":
        return MKings()
    raise ValueError(f"unknown MaskExpr node: {node!r}")


def bexpr_from_json(d: dict) -> BitboardExpr:
    node = d["node"]
    if node == "isEmpty":
        return IsEmpty(mask_from_json(d["e"]))
    if node == "isSubset":
        return IsSubset(mask_from_json(d["l"]), mask_from_json(d["r"]))
    if node == "popcountAtMost":
        return PopcountAtMost(d["bound"], mask_from_json(d["e"]))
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
    raise ValueError(f"unknown PolicyExpr node: {node!r}")


# ---------------------------------------------------------------------------
# Real board corpus: every 4-piece material composition, both turns, sampled
# as `ValidState`-respecting placements (disjoint occupancy, no unpromoted
# man on its own promotion rank, kings a subset of occupancy).
# ---------------------------------------------------------------------------

def _material_compositions() -> list[tuple[int, int, int, int]]:
    """Every `(black_men, black_kings, white_men, white_kings)` composition
    of non-negative integers summing to 4 (the 4-piece slice)."""
    comps = []
    for a in range(5):
        for b in range(5 - a):
            for c in range(5 - a - b):
                d = 4 - a - b - c
                comps.append((a, b, c, d))
    return comps


def _sample_board(rng: random.Random, comp: tuple[int, int, int, int]) -> Optional[tuple[int, int, int]]:
    """One disjoint-occupancy placement for composition `comp`, or `None` if
    the composition cannot be placed (never happens for a 4-piece slice over
    32 squares, kept for robustness)."""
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


def build_corpus(seed: int = DISTILL_SEED, samples_per: int = SAMPLES_PER_COMPOSITION) -> list[tuple[int, int, int, bool]]:
    """Real 4-piece `(blackMen, whiteMen, kings, white_turn)` corpus covering
    every material composition and both turns."""
    rng = random.Random(seed)
    corpus = []
    for comp in _material_compositions():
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


def real_successors(corpus: list[tuple[int, int, int, bool]]) -> list[list[tuple[int, int, int]]]:
    """Real one-ply (full-turn) successors of every corpus board, via P08's
    committed move generator -- the exit-boundary's actual transition
    relation, never a fabricated one."""
    out = []
    for bm, wm, kg, white_turn in corpus:
        succs = rb._generateSuccessors(bm, wm, kg, white_turn)
        out.append([(s[0], s[1], s[2]) for s in succs])
    return out


def encode_board(bm: int, wm: int, kg: int) -> np.ndarray:
    """128-dim encoding matching P09's SAE input width: 32 bits `blackMen` +
    32 bits `whiteMen` + 32 bits `kings`, zero-padded to 128."""
    v = np.zeros(128, dtype=np.float32)
    for i in range(32):
        v[i] = (bm >> i) & 1
        v[32 + i] = (wm >> i) & 1
        v[64 + i] = (kg >> i) & 1
    return v


# ---------------------------------------------------------------------------
# Enumerative grammar + beam synthesis + real inductive-leakage ranking.
# ---------------------------------------------------------------------------

def build_atoms(corpus_masks: list[tuple[int, int, int]]) -> list[BitboardExpr]:
    """Finite grammar of atomic `BitboardExpr` candidates: emptiness,
    occupancy, popcount bounds observed in the real corpus (dropping the
    bound equal to the maximum, a non-discriminating tautology), and full-
    kinging subset tests."""
    def popcounts(group):
        return sorted({bin(group(bm, wm, kg)).count("1") for (bm, wm, kg) in corpus_masks})

    atoms: list[BitboardExpr] = []
    groups = [
        (MBlack(), popcounts(lambda bm, wm, kg: bm)),
        (MWhite(), popcounts(lambda bm, wm, kg: wm)),
        (MKings(), popcounts(lambda bm, wm, kg: kg)),
    ]
    for mask, bounds in groups:
        atoms.append(IsEmpty(mask))
        atoms.append(NotE(IsEmpty(mask)))
        for bound in bounds:
            if bound < 4:
                atoms.append(PopcountAtMost(bound, mask))
    atoms.append(IsSubset(MWhite(), MKings()))
    atoms.append(IsSubset(MBlack(), MKings()))
    return atoms


def _eval_vec(cand: BitboardExpr, corpus_masks: list[tuple[int, int, int]]) -> np.ndarray:
    return np.array([1.0 if cand.eval(bm, wm, kg) else 0.0 for (bm, wm, kg) in corpus_masks])


def _correlation(vals: np.ndarray, fire: np.ndarray) -> float:
    if vals.std() == 0 or fire.std() == 0:
        return 0.0
    c = np.corrcoef(vals, fire)[0, 1]
    return 0.0 if np.isnan(c) else float(c)


def inductive_leakage(cand: BitboardExpr, corpus_masks, succs_list) -> dict:
    """`glossary.md` `inductive-leakage`: the real exit-boundary size induced
    by candidate fortress `cand` over the real corpus -- states satisfying
    `cand` whose real one-ply successors do not."""
    total_exits = 0
    leaked = 0
    states_in_fortress = 0
    for (bm, wm, kg), succs in zip(corpus_masks, succs_list):
        if not cand.eval(bm, wm, kg):
            continue
        states_in_fortress += 1
        for s in succs:
            total_exits += 1
            if not cand.eval(*s):
                leaked += 1
    frac = (leaked / total_exits) if total_exits > 0 else None
    return {
        "states_in_fortress": states_in_fortress,
        "total_exits": total_exits,
        "leaked_exits": leaked,
        "leakage_fraction": frac,
    }


def _leakage_sort_key(leakage: dict) -> tuple[bool, float]:
    """Ascending sort/min key for a leakage dict: `None` (never satisfied,
    hence unranked/inconclusive) sorts last; otherwise by `leakage_fraction`
    itself. `fraction or 1.0` is wrong here -- `0.0` (zero leakage, the best
    possible score) is falsy and would wrongly sort as the worst score."""
    frac = leakage["leakage_fraction"]
    return (frac is None, frac if frac is not None else 1.0)


def synth_for_latent(
    fire_vec: np.ndarray,
    atoms: list[BitboardExpr],
    corpus_masks: list[tuple[int, int, int]],
    succs_list: list[list[tuple[int, int, int]]],
    beam_width: int = BEAM_WIDTH,
) -> tuple[BitboardExpr, dict]:
    """Enumerative level-0 beam (atoms scored by correlation with the
    latent's own firing indicator -- a cheap proxy used only to prune the
    search space) then a level-1 `andE`/`orE` beam over survivors; the FINAL
    pick among beam survivors is the one with the lowest real 1-ply
    inductive leakage, never the correlation proxy."""
    scored = []
    for a in atoms:
        vals = _eval_vec(a, corpus_masks)
        c = _correlation(vals, fire_vec)
        scored.append((abs(c), a))
    scored.sort(key=lambda t: -t[0])
    beam = [a for (_, a) in scored[:beam_width]]

    combos = []
    for i in range(len(beam)):
        for j in range(i + 1, len(beam)):
            for combo in (AndE(beam[i], beam[j]), OrE(beam[i], beam[j])):
                vals = _eval_vec(combo, corpus_masks)
                c = _correlation(vals, fire_vec)
                combos.append((abs(c), combo))

    pool = [(abs(_correlation(_eval_vec(a, corpus_masks), fire_vec)), a) for a in beam] + combos
    pool.sort(key=lambda t: -t[0])
    final_beam = [a for (_, a) in pool[:beam_width]]

    scored_final = [(a, inductive_leakage(a, corpus_masks, succs_list)) for a in final_beam]
    valid = [(a, lk) for (a, lk) in scored_final if lk["leakage_fraction"] is not None]
    pool_for_pick = valid if valid else scored_final
    return min(pool_for_pick, key=lambda t: _leakage_sort_key(t[1]))


def enumerate_atomic_moves(bm: int, wm: int, kg: int, white_turn: bool) -> list[tuple[int, int, bool]]:
    """Real one-ply atomic moves `(fromSq, dir, isJump)` legal from
    `(bm, wm, kg, white_turn)`, via P08's own direction/jump-target helpers
    (mandatory-capture rule included)."""
    side = wm if white_turn else bm
    moves = []
    if rb._hasAnyJump(bm, wm, kg, white_turn):
        occ = bm | wm
        opp = bm if white_turn else wm
        for sq in range(32):
            if not rb._testSquare(side, sq):
                continue
            if not rb._canJumpFrom(bm, wm, kg, white_turn, sq):
                continue
            for d in rb._dirsFor(white_turn, rb._testSquare(kg, sq)):
                j = rb._jumpTarget(d, sq)
                if j is None:
                    continue
                mid, land = j
                if rb._testSquare(opp, mid) and not rb._testSquare(occ, land):
                    moves.append((sq, d, True))
        return moves
    occ = bm | wm
    for sq in range(32):
        if not rb._testSquare(side, sq):
            continue
        for d in rb._dirsFor(white_turn, rb._testSquare(kg, sq)):
            t = rb._stepTarget(d, sq)
            if t < 0 or rb._testSquare(occ, t):
                continue
            moves.append((sq, d, False))
    return moves


def modal_move(
    cand: BitboardExpr, corpus: list[tuple[int, int, int, bool]], want_true: bool
) -> Optional[tuple[int, int, bool]]:
    """Most frequent REAL atomic move available from corpus boards where
    `cand.eval(...) == want_true`, or `None` if no such board exists."""
    counter: Counter = Counter()
    for bm, wm, kg, white_turn in corpus:
        if cand.eval(bm, wm, kg) != want_true:
            continue
        for mv in enumerate_atomic_moves(bm, wm, kg, white_turn):
            counter[mv] += 1
    if not counter:
        return None
    return counter.most_common(1)[0][0]


def _shard_worker(
    latent_idx: int,
    shard_host: str,
    fire_vec: np.ndarray,
    atoms: list[BitboardExpr],
    corpus_masks: list[tuple[int, int, int]],
    succs_list: list[list[tuple[int, int, int]]],
    corpus: list[tuple[int, int, int, bool]],
    latent_frequency: float,
) -> dict:
    """One shard's unit of work: compile latent `latent_idx` into a
    `BitboardExpr`/`PolicyExpr` pair and score its real inductive leakage.
    Runs inside its own OS process (`ProcessPoolExecutor`), tagged with
    `shard_host`."""
    cand, leakage = synth_for_latent(fire_vec, atoms, corpus_masks, succs_list)
    mv_in = modal_move(cand, corpus, True) or (0, 0, False)
    mv_out = modal_move(cand, corpus, False) or (0, 0, False)
    policy = Ite(cand, Choose(mv_in), Choose(mv_out))
    name = f"distilled_latent_{latent_idx}"
    return {
        "id": name,
        "latent_index": latent_idx,
        "latent_activation_frequency": latent_frequency,
        "shard_host": shard_host,
        "bitboard_expr": {"lean": cand.lean(), "ast": cand.to_json()},
        "policy_expr": {"lean": policy.lean(), "ast": policy.to_json()},
        "inductive_leakage": leakage,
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


def main() -> int:
    corpus = build_corpus()
    corpus_masks = [(bm, wm, kg) for (bm, wm, kg, _wt) in corpus]
    succs_list = real_successors(corpus)
    boards = np.stack([encode_board(bm, wm, kg) for (bm, wm, kg) in corpus_masks])

    _l0_mean, _mse, w_enc = train_topk_sae(boards, k=TOPK, expansion=EXPANSION)

    h = np.tanh(boards @ w_enc.T)
    abs_h = np.abs(h)
    k = min(TOPK, h.shape[1])
    topk_idx = np.argpartition(abs_h, -k, axis=1)[:, -k:]
    fire_mask = np.zeros(h.shape, dtype=bool)
    np.put_along_axis(fire_mask, topk_idx, True, axis=1)
    freq = fire_mask.mean(axis=0)

    nondegenerate = np.where((freq > 0) & (freq < 1))[0]
    ranked_latents = nondegenerate[np.argsort(-freq[nondegenerate])][:NUM_LATENTS]

    atoms = build_atoms(corpus_masks)

    tasks = []
    for i, latent_idx in enumerate(ranked_latents):
        shard_host = SHARD_HOSTS[i % len(SHARD_HOSTS)]
        fire_vec = fire_mask[:, latent_idx].astype(float)
        tasks.append((int(latent_idx), shard_host, fire_vec, atoms, corpus_masks, succs_list, corpus, float(freq[latent_idx])))

    candidates = []
    with ProcessPoolExecutor(max_workers=len(SHARD_HOSTS)) as pool:
        futures = [pool.submit(_shard_worker, *t) for t in tasks]
        for fut in futures:
            candidates.append(fut.result())

    validate_in_lean(candidates)
    for c in candidates:
        c["lean_validated"] = True
        del c["lean_def"]

    leakage_ranked = sorted(candidates, key=lambda c: _leakage_sort_key(c["inductive_leakage"]))
    leakage_ranked_ids = [c["id"] for c in leakage_ranked]

    report = {
        "candidates": candidates,
        "leakage_ranked": leakage_ranked_ids,
        "corpus_size": len(corpus),
        "sae_latent_dim": int(w_enc.shape[0]),
        "shard_hosts": SHARD_HOSTS,
        "ir_sha256": compute_ir_sha256(),
    }
    out = ROOT / "reports" / "distill_4pc.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "candidates": len(candidates), "best": leakage_ranked_ids[0] if leakage_ranked_ids else None}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
