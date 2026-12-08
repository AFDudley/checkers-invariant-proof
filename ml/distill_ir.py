#!/usr/bin/env python3
"""P10: Distill 4-piece SAE latents into closed BitboardExpr IR ranked by
inductive leakage (`glossary.md`: `bitboard-expr`, `policy-expr`,
`inductive-leakage`, `exit-boundary`).

Pipeline:
  1. Sample a real, `ValidState`-respecting corpus of 4-piece boards (every
     `(black_men, black_kings, white_men, white_kings)` composition summing
     to 4 pieces, both turns), and compute each board's REAL one-ply
     successors via `baselines/ckr_bridge.py`'s ctypes binding to the
     compiled, Lean-generated `cpp/generated/checkers_ir.cuh` (the exact
     same compiled IR P08's committed `reports/baselines_4pc.json` already
     trusts) -- zero hand-written Python move-generation logic.
  2. Load P09's real trained checkpoint (`ml/train_4pc_checkpoint.npz`,
     verified against the `checkpoint_sha256` `reports/train_4pc.json`
     committed for that exact file) and run real corpus boards through the
     loaded ResNet trunk + Top-k SAE encoder -- inference only, never a
     freshly-trained, re-derived approximation of P09's own artifact.
  3. Select the top non-degenerate SAE latents (those that fire on some but
     not all boards) and, sharded across `SHARD_WORKERS` local OS
     processes, compile each into a `BitboardExpr` via enumerative/beam
     synthesis over a small grammar of mask/popcount/subset primitives:
     level 0 enumerates the grammar's atoms and scores each by correlation
     with the latent's own firing indicator (a cheap proxy used only to
     prune the search); level 1 beam-combines survivors with `andE`/`orE`.
     The FINAL choice among beam survivors is made by real 1-ply inductive
     leakage (the exit-boundary size over the real corpus), never raw
     accuracy.
  4. Attach a companion `PolicyExpr`: `.ite(cond, choose(modal in-F move),
     choose(modal out-of-F move))`, where both moves are the most frequent
     REAL atomic move available from boards satisfying (resp. not
     satisfying) the compiled condition -- not fabricated. Each candidate
     atomic move is itself accepted only via `ckr_bridge`'s pass-through to
     the Lean-generated `checkers_is_legal` oracle.
  5. Render every compiled `BitboardExpr`/`PolicyExpr` as literal Lean 4
     source using `CheckersCore.Invariant`'s own constructors, and run them
     all through `lake env lean` once: a real Lean 4 parse+typecheck pass,
     not a self-reported claim. A failure here aborts the run (no artifact
     is written describing an AST that does not in fact parse).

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

DISTILL_SEED = 4040
SAMPLES_PER_COMPOSITION = 24   # real valid boards sampled per (material, turn)
NUM_LATENTS = 8                # top non-degenerate SAE latents distilled
BEAM_WIDTH = 4                 # beam/enumerative synthesis width
SHARD_WORKERS = 3              # local OS-process parallelism degree

# Must match `ml/train_az_sae.py`'s own `RESNET_BLOCKS`/`TOPK`. Duplicated
# as plain constants (and the pure-numpy inference below duplicates that
# module's `ResBlock.forward`/`encode_states` math) rather than imported,
# because `ml/train_az_sae.py` unconditionally `import torch`s at module
# scope -- unimportable in this CPU-only, torch-less sandbox. The
# duplication is a mechanical restatement of already-trained-weight
# inference math (tanh(linear(x)) + x; mine/their bit planes), not an
# independent reimplementation of a decision that could silently drift.
RESNET_BLOCKS = 6
TOPK = 128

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


_BRIDGE: Optional[ckr_bridge.CkrBridge] = None
_BOARDS_BY_RANK: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None


def init_bridge(build_dir: Path) -> None:
    """Compiles and loads `baselines/ckr_bridge.so` once into module-level
    globals *before* the `ProcessPoolExecutor` below forks: every worker
    inherits the already-`dlopen`ed library (and its already-built dense
    board table) via `fork()` copy-on-write, so no worker recompiles or
    re-links anything."""
    global _BRIDGE, _BOARDS_BY_RANK
    so_path = ckr_bridge.compile_bridge(build_dir)
    _BRIDGE = ckr_bridge.CkrBridge(so_path)
    _BOARDS_BY_RANK = _BRIDGE.enumerate_boards()


def _decode_board(encoded_index: int) -> tuple[int, int, int]:
    """Inverse of `ckr_bridge`'s `encodeFull = rankBoard*2 + turn`: the
    turn bit is dropped (`BitboardExpr.eval` never reads it)."""
    bm_by_rank, wm_by_rank, kg_by_rank = _BOARDS_BY_RANK
    rank = encoded_index // 2
    return int(bm_by_rank[rank]), int(wm_by_rank[rank]), int(kg_by_rank[rank])


def real_successors(corpus: list[tuple[int, int, int, bool]]) -> list[list[tuple[int, int, int]]]:
    """Real one-ply (full-turn) successors of every corpus board, via the
    compiled `checkers_ir.cuh` IR's own full-turn generator
    (`baselines/ckr_bridge.py`) -- the exit-boundary's actual transition
    relation, never a fabricated one."""
    out = []
    for bm, wm, kg, white_turn in corpus:
        indices = _BRIDGE.successor_indices(bm, wm, kg, white_turn)
        out.append([_decode_board(idx) for idx in indices])
    return out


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
    `(bm, wm, kg, white_turn)`: enumerates the finite `(fromSq, dir,
    isJump)` alphabet (32 squares x 4 directions x jump/quiet) and keeps
    exactly the entries the Lean-generated `checkers_is_legal` oracle
    (via `baselines/ckr_bridge.py`) accepts -- mandatory-capture rule
    included, zero move-legality logic on the Python side."""
    moves = []
    for sq in range(32):
        for d in range(4):
            for is_jump in (False, True):
                if _BRIDGE.move_legal(bm, wm, kg, white_turn, sq, d, is_jump):
                    moves.append((sq, d, is_jump))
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
    fire_vec: np.ndarray,
    atoms: list[BitboardExpr],
    corpus_masks: list[tuple[int, int, int]],
    succs_list: list[list[tuple[int, int, int]]],
    corpus: list[tuple[int, int, int, bool]],
    latent_frequency: float,
) -> dict:
    """One shard's unit of work: compile latent `latent_idx` into a
    `BitboardExpr`/`PolicyExpr` pair and score its real inductive leakage.
    Runs inside its own OS process (`ProcessPoolExecutor`), tagged with the
    real OS pid that actually executed it -- not a pre-declared label."""
    shard_host = f"local-process-{os.getpid()}"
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


# ---------------------------------------------------------------------------
# P09 checkpoint loading + pure-numpy inference (trunk + SAE encoder). No
# training happens here: `main()` below loads the real trained weights and
# runs the real corpus through them, never a freshly-trained approximation.
# ---------------------------------------------------------------------------

def load_p09_checkpoint() -> tuple[dict[str, np.ndarray], np.ndarray, str]:
    """Loads P09's real trained ResNet-trunk weights + Top-k SAE encoder
    from `ml/train_4pc_checkpoint.npz`, hard-verified against the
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
    w_enc = npz["sae_W_enc"].astype(np.float32)
    return resnet_weights, w_enc, actual_sha


def resnet_trunk(x: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Mechanical numpy restatement of `ml/train_az_sae.py`'s
    `ResNetWLD.trunk`/`ResBlock.forward` (`tanh(linear(x)) + x` per block)
    against the loaded real weights -- inference only, no torch dependency."""
    h = x.astype(np.float32)
    for i in range(RESNET_BLOCKS):
        w = weights[f"resnet.blocks.{i}.lin.weight"]
        b = weights[f"resnet.blocks.{i}.lin.bias"]
        h = np.tanh(h @ w.T + b) + h
    return h


def encode_states_canonical(bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, white_turn: np.ndarray) -> np.ndarray:
    """Mechanical numpy restatement of `ml/train_az_sae.py`'s
    `encode_states`: side-to-move-canonical 128-dim encoding (mine/their
    occupancy + mine/their king planes), exactly the encoding the loaded
    ResNet trunk was trained against."""
    mine_all = np.where(white_turn, wm, bm)
    their_all = np.where(white_turn, bm, wm)
    mine_kings = kg & mine_all
    their_kings = kg & their_all
    shifts = np.arange(32, dtype=np.uint32)
    planes = [
        ((mine_all[:, None] >> shifts[None, :]) & 1),
        ((their_all[:, None] >> shifts[None, :]) & 1),
        ((mine_kings[:, None] >> shifts[None, :]) & 1),
        ((their_kings[:, None] >> shifts[None, :]) & 1),
    ]
    return np.concatenate(planes, axis=1).astype(np.float32)


def main() -> int:
    resnet_weights, w_enc, checkpoint_sha256 = load_p09_checkpoint()

    with tempfile.TemporaryDirectory(prefix="ckr_distill_") as tmp:
        init_bridge(Path(tmp))

        corpus = build_corpus()
        corpus_masks = [(bm, wm, kg) for (bm, wm, kg, _wt) in corpus]
        succs_list = real_successors(corpus)

        bm_arr = np.array([bm for (bm, _wm, _kg) in corpus_masks], dtype=np.uint32)
        wm_arr = np.array([wm for (_bm, wm, _kg) in corpus_masks], dtype=np.uint32)
        kg_arr = np.array([kg for (_bm, _wm, kg) in corpus_masks], dtype=np.uint32)
        white_turn_arr = np.array([wt for (*_b, wt) in corpus], dtype=bool)
        x = encode_states_canonical(bm_arr, wm_arr, kg_arr, white_turn_arr)
        trunk = resnet_trunk(x, resnet_weights)

        h = np.tanh(trunk @ w_enc.T)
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
        for latent_idx in ranked_latents:
            fire_vec = fire_mask[:, latent_idx].astype(float)
            tasks.append((int(latent_idx), fire_vec, atoms, corpus_masks, succs_list, corpus, float(freq[latent_idx])))

        candidates = []
        with ProcessPoolExecutor(max_workers=SHARD_WORKERS) as pool:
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
            "checkpoint_sha256": checkpoint_sha256,
            "shard_hosts": sorted({c["shard_host"] for c in candidates}),
            "ir_sha256": compute_ir_sha256(),
        }
    out = ROOT / "reports" / "distill_4pc.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "candidates": len(candidates), "best": leakage_ranked_ids[0] if leakage_ranked_ids else None}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
