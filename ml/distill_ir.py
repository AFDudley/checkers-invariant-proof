#!/usr/bin/env python3
"""Stratum 3 (`chk-7d3`): thin GPU export + 3-round VIPER DAgger driver for
P10's 4-piece distillation, wired to `lean/CheckersSynth` (`lake exe
synth_cli`) for ALL symbolic AST construction, relational scoring, VIPER
policy synthesis, and DAgger rollouts.

`CheckersSynth` (`lean/CheckersSynth/{Types,Strata,Relational,Viper,Emit,
Main}.lean`) already implements the closed `MaskExpr`/`BitboardExpr`/
`PolicyExpr` grammar, the 41-stratum bottom-up walk, relational/attention-
edge atom scoring, VIPER advantage-weighted policy synthesis, and DAgger
rollouts -- directly over `CheckersCore`'s real transition relation, never
a second Python mirror of any of it. This module's ONLY job is the
GPU-to-Lean boundary:
  1. Sample a real, exact-oracle UNIFORM corpus of non-terminal
     `<=4`-piece boards (every `(black_men, black_kings, white_men,
     white_kings)` composition with BOTH sides holding a piece, all 41
     2/3/4-piece material strata, both turns) directly from
     `ckr_bridge.enumerate_boards()`'s real enumeration -- >=160
     Black-to-move boards per composition, drawn by deterministic
     evenly-spaced stride sampling over the WHOLE composition's board
     list (never stratified by the retrograde oracle's own WLD verdict,
     so the corpus mix is whatever the real enumeration's natural
     safe/losing ratio is, not an oracle-imposed 50/50), plus >=40
     White-to-move boards per composition -- labeling every board's EXACT
     Win/Loss/Draw class via `cpp/retrograde/
     solve_tb.cu`'s real host-backend retrograde solve (`init_wld`) --
     never a heuristic -- and tagging every board with a deterministic
     70/30 `isHeldOut` split (`build_corpus`).
  2. Load H1's real trained Sparse Piece-Hypergraph trunk + full Top-k SAE
     (`ml/train_4pc_checkpoint.npz`, hard-verified against
     `reports/train_4pc.json`'s own `checkpoint_sha256`) and run every
     corpus board through `ml.train_az_sae.batched_export_distill` --
     value/policy heads, per-layer attention-edge gates/message norms,
     sparse SAE top-k activations, this SAME in-layer transcoder's own
     per-piece FINAL-step positive activations re-exposed as
     `entityLatents` (`GenericSFE.Grounding`'s own per-latent concept-
     grounding input), and forward-only per-node SAE-decoder alignment, all from
     itself -- for a Black-to-move board, `nnSafe` is "the mover (Black)
     is not lost": `argmax(value_probs) != loss`; for a White-to-move
     board, the SAME side-to-move-perspective `value_probs` instead must
     be read as "Black stays safe", i.e. White (the mover) is not WINNING:
     `argmax(value_probs) != win`. Both branches are therefore the same
     consistent Safe_Black perspective, never `solve_tb`'s exact
     retrograde oracle, which stays confined to the corpus `wld`
     ground-truth label and `ActionQ.isSafe` (both passed through
     strictly for `CheckersSynth.Relational
     .BoardSample.toEvalTruth`'s post-hoc evaluation, never to
     `toGenericSample`).
  3. For every Black-to-move board, compute the exact 1-ply value-head
     lookahead `Q(s, a) = -V(s')` for every legal top-level atomic move
     `a` (`Q = +1.0` when the resulting full-turn-settled state leaves
     White with zero pieces -- an immediate win no value head has to
     score), maximizing over branches when a mandatory multi-jump
     continuation itself has more than one legal completion (the mover
     keeps choosing through their own capture chain). Every action also
     carries the EXACT retrograde-oracle `isSafe` verdict (safe iff at
     least one full-turn continuation leaves White with zero pieces or
     is not an exhaustively proven White win), never the NN value head's
     own heuristic. The true VIPER `advantageWeight = max_a Q - min_a Q`
     and the model's own top-1 LEGAL move (`nnTopLegalMove`, from the
     policy head) are attached to every Black-to-move `BoardSample`.
  4. Assemble every board into a `CheckersSynth.Types.BoardSample` JSON
     object and invoke `lake exe synth_cli --distill` (`run_synth_cli`),
     which writes `reports/distill_4pc.json` directly -- 41-stratum
     candidate synthesis, relational/attention-edge/NN-spatial-mask atom
     scoring, VIPER policy synthesis, and Lean-AST-round-trip validation
     all execute in Lean, never re-derived in Python.
  5. Round-trip 3x: after each `--distill`, roll out each candidate's own
     synthesized `PolicyExpr` from the 10 canonical Single-Root openings
     (`reports/slices_4pc.json`) via `lake exe synth_cli --dagger-rollout`
     (genuine DAgger: the student policy's own reachable states, not the
     i.i.d. sampled corpus), GPU-export every newly visited board, merge
     into `samples`, and re-run `--distill`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import baselines.ckr_bridge as ckr_bridge  # noqa: E402  compiled checkers_ir.cuh ctypes binding
import baselines.run_baselines as run_baselines  # noqa: E402  reuse the real solve_tb compile/run/dump-reader (P08's own orchestration, never a second copy)

LEAN_DIR = ROOT / "lean"

BLACK_TARGET_PER_COMPOSITION = 160  # >=160 Black-turn boards per composition, balanced safe/losing WLD classes
WHITE_TARGET_PER_COMPOSITION = 40   # >=40 White-turn boards per composition
PIECE_COUNTS = (2, 3, 4)            # non-terminal <=4pc slices this corpus covers
DAGGER_ROUNDS = 3                   # total --distill invocations (1 base + 2 DAgger re-runs)
DAGGER_MAX_PLIES = 24               # synth_cli --dagger-rollout's own rollout depth bound

CLS_UNKNOWN, CLS_WIN, CLS_LOSS = 0, 1, 2   # matches `cpp/retrograde/solve_tb.cu`'s enum
# `CheckersSynth.Types.WldClass.fromNat` uses the SAME 0=draw/1=win/2=loss
# encoding, so a corpus label needs zero translation when exported.

MASK32 = 0xFFFFFFFF
TOP_ENTITY_LATENTS_PER_PIECE = 8    # top-8 positive final-step transcoder latents per active piece slot


def compute_ir_sha256() -> str:
    """ir_sha256 must match the live generated IR (gate p10 enforces this)."""
    cuh = ROOT / "cpp" / "generated" / "checkers_ir.cuh"
    if not cuh.exists():
        raise FileNotFoundError("cpp/generated/checkers_ir.cuh missing; run the P05 IR gen first")
    return sha256(cuh.read_bytes()).hexdigest()


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum()


def run_synth_cli(mode: str, request: dict, *, out_path: Optional[Path] = None) -> dict:
    """Writes `request` to a scratch JSON file, invokes
    `lake exe synth_cli --<mode> <in> <out>` (`lean/CheckersSynth/Main.lean`),
    and returns the parsed output JSON -- the single subprocess plumbing
    every `synth_cli` caller shares (this module's `--distill`/
    `--dagger-rollout` driver below, `cegar/hybrid_cegar.py`'s
    `--eval-check` cross-check), never a second copy. `out_path` names a
    durable destination (`reports/distill_4pc.json`) when given; otherwise
    a scratch file is used and removed before returning."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fin:
        json.dump(request, fin)
        in_path = Path(fin.name)
    scratch_out = out_path is None
    dest = out_path if out_path is not None else Path(tempfile.mktemp(suffix=".json"))
    try:
        proc = subprocess.run(
            ["lake", "exe", "synth_cli", f"--{mode}", str(in_path), str(dest)],
            cwd=LEAN_DIR, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"synth_cli --{mode} failed:\n{proc.stdout}\n{proc.stderr}")
        return json.loads(dest.read_text(encoding="utf-8"))
    finally:
        in_path.unlink(missing_ok=True)
        if scratch_out:
            dest.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Real board corpus: exact-oracle balanced sample over every non-terminal
# `<=4`-piece material composition (`black_total >= 1 AND white_total >= 1`),
# both turns, drawn directly from `ckr_bridge.enumerate_boards()`'s REAL
# enumeration of every valid board (never a synthetic/rejection-sampled
# placement) -- `CKR_MAX_PIECES=4` already bounds it to exactly the 2/3/4-
# piece slices this corpus covers, so grouping by `material_key` alone
# recovers all 41 compositions with zero separate enumeration logic.
# ---------------------------------------------------------------------------

def material_key(bm: int, wm: int, kg: int) -> tuple[int, int, int, int]:
    """The exact `(black_men, black_kings, white_men, white_kings)`
    composition a board's own bitboards decode to."""
    return (
        bin(bm & ~kg & MASK32).count("1"),
        bin(bm & kg).count("1"),
        bin(wm & ~kg & MASK32).count("1"),
        bin(wm & kg).count("1"),
    )


def _stride_pick(items: list[int], n: int) -> list[int]:
    """Deterministic, evenly-spaced selection of up to `n` elements from
    `items` (never randomized, so re-running the pipeline is exactly
    reproducible) -- identity when `items` already fits within `n`."""
    if len(items) <= n or n <= 0:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def build_corpus(
    bridge: "ckr_bridge.CkrBridge", cls_array: np.ndarray, *,
    black_target: int = BLACK_TARGET_PER_COMPOSITION, white_target: int = WHITE_TARGET_PER_COMPOSITION,
) -> tuple[list[tuple[int, int, int, bool]], list[int], list[bool]]:
    """Exact-oracle UNIFORM `<=4`-piece corpus: groups every real board
    `bridge.enumerate_boards()` returns by its exact material composition,
    then per composition selects up to `black_target` Black-turn boards by
    deterministic, evenly-spaced stride sampling over the WHOLE
    composition (`_stride_pick`) -- never stratified by the retrograde
    oracle's own WLD verdict, so the chosen boards' safe/losing mix is
    whatever the real enumeration naturally contains, not an
    oracle-imposed 50/50 -- plus up to `white_target` White-turn boards,
    sampled the same uniform way. Every board gets a deterministic 70/30
    `isHeldOut` tag by stride position within its own selected bucket (the
    SAME boundary `CheckersSynth.Emit.splitTrainHeldOut`'s own index-based
    fallback uses, made explicit here instead of relying on its silent
    default). Returns `(boards, wld_labels, is_held_out)` aligned 1:1 by
    index."""
    bm_all, wm_all, kg_all = bridge.enumerate_boards()
    by_comp: dict[tuple[int, int, int, int], list[int]] = {}
    for rank in range(bm_all.shape[0]):
        bm, wm, kg = int(bm_all[rank]), int(wm_all[rank]), int(kg_all[rank])
        key = material_key(bm, wm, kg)
        if sum(key) not in PIECE_COUNTS:
            continue
        by_comp.setdefault(key, []).append(rank)

    boards: list[tuple[int, int, int, bool]] = []
    labels: list[int] = []
    is_held_out: list[bool] = []

    def add_bucket(idxs: list[int], bm_c: list[int], wm_c: list[int], kg_c: list[int],
                    cls_c: list[int], white_turn: bool) -> None:
        for pos, i in enumerate(idxs):
            boards.append((bm_c[i], wm_c[i], kg_c[i], white_turn))
            labels.append(cls_c[i])
            is_held_out.append((pos % 10) >= 7)

    for comp in sorted(by_comp.keys()):
        ranks = by_comp[comp]
        bm_c = [int(bm_all[r]) for r in ranks]
        wm_c = [int(wm_all[r]) for r in ranks]
        kg_c = [int(kg_all[r]) for r in ranks]

        black_chosen = _stride_pick(list(range(len(ranks))), black_target)
        black_cls = [int(cls_array[bridge.encode_full(bm_c[i], wm_c[i], kg_c[i], False)]) for i in range(len(ranks))]
        add_bucket(black_chosen, bm_c, wm_c, kg_c, black_cls, False)

        white_cls = [int(cls_array[bridge.encode_full(bm_c[i], wm_c[i], kg_c[i], True)]) for i in range(len(ranks))]
        white_chosen = _stride_pick(list(range(len(ranks))), white_target)
        add_bucket(white_chosen, bm_c, wm_c, kg_c, white_cls, True)

    return boards, labels, is_held_out


_BRIDGE: Optional[ckr_bridge.CkrBridge] = None


def init_bridge(build_dir: Path) -> Path:
    """Compiles and loads `baselines/ckr_bridge.so` once into a module-level
    global."""
    global _BRIDGE
    so_path = ckr_bridge.compile_bridge(build_dir)
    _BRIDGE = ckr_bridge.CkrBridge(so_path)
    return so_path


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


# ---------------------------------------------------------------------------
# H1 Sparse Piece-Hypergraph checkpoint loading (delegated directly to
# `ml/train_az_sae.py` -- single authoritative trunk, zero duplicated
# inference code).
# ---------------------------------------------------------------------------

def load_p09_checkpoint():
    """Loads H1's real trained weight-tied recurrent Sparse Piece-Hypergraph
    trunk (its in-layer Top-k sparse transcoder included, as part of the
    SAME shared layer's state dict) from `ml/train_4pc_checkpoint.npz` via
    `ml.train_az_sae`'s single authoritative loader, hard-verified against
    `reports/train_4pc.json`'s `checkpoint_sha256`."""
    import ml.train_az_sae as train_az_sae

    train_report_path = ROOT / "reports" / "train_4pc.json"
    if not train_report_path.exists():
        raise FileNotFoundError(f"{train_report_path} missing; H1/P09 must run first")
    expected_sha = json.loads(train_report_path.read_text(encoding="utf-8")).get("checkpoint_sha256")
    if not expected_sha:
        raise RuntimeError(f"{train_report_path} missing checkpoint_sha256")

    ckpt_path = ROOT / "ml" / "train_4pc_checkpoint.npz"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} missing; H1/P09 must run first")
    actual_sha = sha256(ckpt_path.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"{ckpt_path} sha256={actual_sha!r} != "
            f"reports/train_4pc.json checkpoint_sha256={expected_sha!r}"
        )

    model = train_az_sae.load_piece_hypergraph_checkpoint(ckpt_path)
    return model, actual_sha


# ---------------------------------------------------------------------------
# Exact 1-ply VIPER value-head lookahead: `Q(s, a) = -V(s')` for every legal
# top-level atomic move `a` from a Black-to-move board `s`, maximizing over
# branches when a mandatory multi-jump continuation has more than one legal
# completion (the mover keeps choosing through their own capture chain).
# ---------------------------------------------------------------------------

def _first_move_groups(
    bridge: "ckr_bridge.CkrBridge", bm: int, wm: int, kg: int, white_turn: bool,
) -> dict[tuple[int, int, int], list[tuple[int, int, int, bool]]]:
    """Every full-turn-settled successor of `(bm, wm, kg, white_turn)`,
    grouped by the FIRST top-level atomic move taken -- walking every legal
    atomic move chain to its full-turn-completed landing state via
    `baselines/ckr_bridge.py`'s atomic API (`atomic_successors`/
    `apply_atomic`), mirroring `ml.train_az_sae._extract_chunk`'s own
    training-label `walk` exactly, generalized to keep every top-level
    move's own leaf set instead of picking a single best one inline."""
    groups: dict[tuple[int, int, int], list[tuple[int, int, int, bool]]] = {}

    def walk(cbm: int, cwm: int, ckg: int, cturn: bool, mid: bool, jsq: int,
              first: Optional[tuple[int, int, int]]) -> None:
        for fsq, d, is_jump in bridge.atomic_successors(cbm, cwm, ckg, cturn, mid, jsq):
            applied = bridge.apply_atomic(cbm, cwm, ckg, cturn, mid, jsq, fsq, d, is_jump)
            if applied is None:
                continue
            obm, owm, okg, oturn, omid, ojsq = applied
            key = first if first is not None else (fsq, d, int(is_jump))
            if omid:
                walk(obm, owm, okg, oturn, True, ojsq, key)
            else:
                groups.setdefault(key, []).append((obm, owm, okg, oturn))

    walk(bm, wm, kg, white_turn, False, 0, None)
    return groups


def _compute_black_turn_q(
    model, so_path: Path, bridge: "ckr_bridge.CkrBridge", train_az_sae,
    black_boards: list[tuple[int, int, int]], device, cls_array: np.ndarray,
) -> list[list[tuple[int, int, int, float, bool]]]:
    """For every Black-to-move `(bm, wm, kg)` in `black_boards`, returns the
    list of `(fromSq, dir, isJump, q, isSafe)` for every legal top-level
    atomic move. `q = max` over that move's own reachable full-turn-settled
    leaves of (`+1.0` if White is left with zero pieces, else
    `-V(leaf)`), `V` the trained value head's own `P(win) - P(loss)` scalar
    at the leaf (always from White's perspective: a full turn always
    passes the turn, so every leaf here has `oturn = True`). `isSafe` is
    the EXACT retrograde-oracle verdict (never the NN value head): a move
    is safe iff at least one of its own full-turn-settled leaves leaves
    White with zero pieces, or `cls_array` at that leaf (from White's own
    side-to-move perspective) is `!= CLS_WIN` -- i.e. not an exhaustively
    proven win for White."""
    groups_per_board = [_first_move_groups(bridge, bm, wm, kg, False) for (bm, wm, kg) in black_boards]

    leaf_boards: list[tuple[int, int, int, bool]] = []
    for groups in groups_per_board:
        for leaves in groups.values():
            for leaf in leaves:
                obm, owm, okg, oturn = leaf
                if owm != 0:
                    leaf_boards.append((obm, owm, okg, oturn))

    leaf_values: list[float] = []
    leaf_cls: list[int] = []
    if leaf_boards:
        lb_bm = np.array([b[0] for b in leaf_boards], dtype=np.uint32)
        lb_wm = np.array([b[1] for b in leaf_boards], dtype=np.uint32)
        lb_kg = np.array([b[2] for b in leaf_boards], dtype=np.uint32)
        lb_wt = np.array([b[3] for b in leaf_boards], dtype=bool)
        probs = train_az_sae.batched_value_probs(model, so_path, lb_bm, lb_wm, lb_kg, lb_wt, device)
        leaf_values = (probs[:, CLS_WIN] - probs[:, CLS_LOSS]).astype(np.float64).tolist()
        leaf_cls = [int(cls_array[bridge.encode_full(b[0], b[1], b[2], b[3])]) for b in leaf_boards]

    cursor = 0
    out: list[list[tuple[int, int, int, float, bool]]] = []
    for groups in groups_per_board:
        actions: list[tuple[int, int, int, float, bool]] = []
        for (fsq, d, is_jump), leaves in groups.items():
            branch_qs = []
            branch_safe = []
            for (obm, owm, okg, oturn) in leaves:
                if owm == 0:
                    branch_qs.append(1.0)
                    branch_safe.append(True)
                else:
                    branch_qs.append(-leaf_values[cursor])
                    branch_safe.append(leaf_cls[cursor] != CLS_WIN)
                    cursor += 1
            actions.append((fsq, d, is_jump, max(branch_qs) if branch_qs else -1.0,
                             any(branch_safe) if branch_safe else False))
        out.append(actions)
    return out


def _nn_top_legal_move(train_az_sae, policy_row: np.ndarray,
                       legal_moves: list[tuple[int, int, int]], white_turn: bool,
                       ) -> Optional[tuple[int, int, bool]]:
    """The model policy head's own top-1 LEGAL move: scores every physical
    `(fromSq, dir, isJump)` in `legal_moves` by its canonical
    `fromSq*4+dir` policy-head logit (`ml.train_az_sae.canon_sq`/
    `canon_dir` -- the SAME rotation tables feature extraction used, never
    a second copy), and returns the physical move with the highest logit."""
    if not legal_moves:
        return None
    scored = [
        (
            float(policy_row[train_az_sae.canon_sq(fsq, white_turn) * 4 + train_az_sae.canon_dir(d, white_turn)]),
            (fsq, d, bool(is_jump)),
        )
        for (fsq, d, is_jump) in legal_moves
    ]
    return max(scored, key=lambda t: t[0])[1]


# ---------------------------------------------------------------------------
# GPU export -> `CheckersSynth.Types.BoardSample` JSON assembly.
# ---------------------------------------------------------------------------

def _export_samples(
    model, so_path: Path, bridge: "ckr_bridge.CkrBridge", train_az_sae,
    boards: list[tuple[int, int, int, bool]], labels: list[int], device, cls_array: np.ndarray,
    is_held_out: Optional[list[bool]] = None,
) -> list[dict]:
    """GPU-exports `boards` (`ml.train_az_sae.batched_export_distill`) and
    assembles each into a `CheckersSynth.Types.BoardSample` JSON dict:
    ground-truth `wld` (`labels`), every active piece's physical square/
    color/king flag/forward-only in-layer-transcoder-decoder-alignment,
    every ordered occupied-piece-pair attention edge (step-mean/last-step
    gate, mean message norm), sparse in-layer transcoder top-k
    activations, this SAME transcoder's own per-piece FINAL-reasoning-step
    top-`TOP_ENTITY_LATENTS_PER_PIECE` positive activations as
    `entityLatents` (`entityIdx = physSq`, straight from
    `sae_top_idx[:, -1]`/`sae_top_val[:, -1]` -- `GenericSFE.Grounding`'s
    own per-latent concept-grounding input, never a second encoder pass),
    the explicit `isHeldOut` tag (`is_held_out`, defaulting to `False` for
    every board when omitted -- the DAgger re-export call below always
    passes explicit all-`False` tags so rollout boards never leak into the
    held-out split), and -- for Black-to-move boards only -- the exact
    1-ply VIPER `actionsQ` (oracle `isSafe` included, post-hoc-evaluation-
    only)/`advantageWeight`/`nnTopLegalMove` (`_compute_black_turn_q`/
    `_nn_top_legal_move`), and every board's own NN-only `nnSafe` flag
    (`argmax(exp["value_probs"]) != loss` on a Black-to-move board, the
    mover-is-not-lost reading; `argmax(exp["value_probs"]) != win` on a
    White-to-move board, the mover-is-not-winning reading that keeps
    `nnSafe` a consistent Safe_Black perspective across both turns --
    never `solve_tb`/`cls_array`)."""
    n = len(boards)
    bm_arr = np.array([b[0] for b in boards], dtype=np.uint32)
    wm_arr = np.array([b[1] for b in boards], dtype=np.uint32)
    kg_arr = np.array([b[2] for b in boards], dtype=np.uint32)
    wt_arr = np.array([b[3] for b in boards], dtype=bool)

    exp = train_az_sae.batched_export_distill(model, so_path, bm_arr, wm_arr, kg_arr, wt_arr, device)
    policy_logits = exp["policy_logits"]
    edge_gates = exp["edge_gates"]
    edge_msg_norms = exp["edge_msg_norms"]
    sae_top_idx = exp["sae_top_idx"]
    sae_top_val = exp["sae_top_val"]
    node_sae_align = exp["node_sae_align"]
    node_mask = exp["node_mask"]
    phys_sq = exp["phys_sq"]
    value_probs = exp["value_probs"]
    value_argmax = np.argmax(value_probs, axis=1)
    nn_safe_arr = np.where(wt_arr, value_argmax != CLS_WIN, value_argmax != CLS_LOSS)

    black_idx = [i for i in range(n) if not wt_arr[i]]
    black_q: dict[int, list[tuple[int, int, int, float, bool]]] = {}
    if black_idx:
        black_boards = [(int(bm_arr[i]), int(wm_arr[i]), int(kg_arr[i])) for i in black_idx]
        q_lists = _compute_black_turn_q(model, so_path, bridge, train_az_sae, black_boards, device, cls_array)
        for pos, i in enumerate(black_idx):
            black_q[i] = q_lists[pos]

    samples = []
    for i in range(n):
        bm_i, wm_i, kg_i, wt_i = int(bm_arr[i]), int(wm_arr[i]), int(kg_arr[i]), bool(wt_arr[i])

        valid_slots = [s for s in range(phys_sq.shape[1]) if node_mask[i, s]]
        pieces = []
        for s in valid_slots:
            psq = int(phys_sq[i, s])
            bit = 1 << psq
            pieces.append({
                "physSq": psq,
                "isBlack": bool(bit & bm_i),
                "isKing": bool(bit & kg_i),
                "nodeAttr": float(node_sae_align[i, s]),
            })

        edges = []
        for a in valid_slots:
            for b in valid_slots:
                if a == b:
                    continue
                src = int(phys_sq[i, a])
                dst = int(phys_sq[i, b])
                gate_layers = edge_gates[i, :, a, b]
                msg_layers = edge_msg_norms[i, :, a, b]
                edges.append({
                    "srcSq": src, "dstSq": dst,
                    "srcIsBlack": bool((1 << src) & bm_i),
                    "dstIsBlack": bool((1 << dst) & bm_i),
                    "gateMean": float(gate_layers.mean()),
                    "gateLast": float(gate_layers[-1]),
                    "msgNorm": float(msg_layers.mean()),
                })

        flat_idx = sae_top_idx[i].reshape(-1)
        flat_val = sae_top_val[i].reshape(-1)
        keep = flat_val > 1e-12
        sae_idx_out = flat_idx[keep].astype(int).tolist()
        sae_val_out = flat_val[keep].astype(float).tolist()

        entity_latents = []
        for s in valid_slots:
            psq = int(phys_sq[i, s])
            final_vals = sae_top_val[i, -1, s]
            final_idxs = sae_top_idx[i, -1, s]
            picked = 0
            for j in range(final_vals.shape[0]):
                v = float(final_vals[j])
                if v <= 0.0:
                    continue
                entity_latents.append({
                    "entityIdx": psq, "latentIdx": int(final_idxs[j]), "activation": v,
                })
                picked += 1
                if picked >= TOP_ENTITY_LATENTS_PER_PIECE:
                    break

        actions_q = []
        nn_top_move = None
        advantage_weight = 0.0
        if i in black_q:
            actions = black_q[i]
            legal_moves = [(fsq, d, is_jump) for (fsq, d, is_jump, _q, _safe) in actions]
            canon_classes = [
                train_az_sae.canon_sq(fsq, False) * 4 + train_az_sae.canon_dir(d, False)
                for (fsq, d, _j) in legal_moves
            ]
            probs = _softmax(policy_logits[i][canon_classes]) if canon_classes else np.array([])
            for (fsq, d, is_jump, q, is_safe), prob in zip(actions, probs):
                actions_q.append({
                    "fromSq": fsq, "dir": d, "isJump": bool(is_jump),
                    "q": float(q), "policyProb": float(prob), "isSafe": bool(is_safe),
                })
            if actions_q:
                qs = [a["q"] for a in actions_q]
                advantage_weight = float(max(qs) - min(qs))
            nn_top = _nn_top_legal_move(train_az_sae, policy_logits[i], legal_moves, False)
            if nn_top is not None:
                nn_top_move = {"fromSq": nn_top[0], "dir": nn_top[1], "isJump": nn_top[2]}

        samples.append({
            "blackMen": bm_i, "whiteMen": wm_i, "kings": kg_i, "whiteTurn": wt_i,
            "wld": int(labels[i]),
            "nnSafe": bool(nn_safe_arr[i]),
            "advantageWeight": advantage_weight,
            "actionsQ": actions_q,
            "nnTopLegalMove": nn_top_move,
            "pieces": pieces,
            "attentionEdges": edges,
            "saeTopIdx": sae_idx_out,
            "saeTopVal": sae_val_out,
            "entityLatents": entity_latents,
            "isHeldOut": bool(is_held_out[i]) if is_held_out is not None else False,
        })
    return samples


# ---------------------------------------------------------------------------
# DAgger rollout seeding from `reports/slices_4pc.json`'s 10 canonical
# Single-Root openings.
# ---------------------------------------------------------------------------

def _canonical_root_boards(slices: dict, bridge: "ckr_bridge.CkrBridge") -> list[dict]:
    bm_all, wm_all, kg_all = bridge.enumerate_boards()
    boards = []
    for opening in slices["single_root_openings"]:
        idx = int(opening["state_index"])
        board_idx = idx // 2
        white_turn = bool(idx & 1)
        boards.append({
            "blackMen": int(bm_all[board_idx]),
            "whiteMen": int(wm_all[board_idx]),
            "kings": int(kg_all[board_idx]),
            "turn": "white" if white_turn else "black",
            "midJump": False,
            "jumperSq": 0,
        })
    return boards


def _board_key(b: dict) -> tuple[int, int, int, bool]:
    return (int(b["blackMen"]), int(b["whiteMen"]), int(b["kings"]), b["turn"] == "white")


def main() -> int:
    import torch
    import ml.train_az_sae as train_az_sae

    model, checkpoint_sha256 = load_p09_checkpoint()
    device = torch.device("cpu")

    with tempfile.TemporaryDirectory(prefix="ckr_distill_") as tmp:
        tmp_path = Path(tmp)
        so_path = init_bridge(tmp_path)
        cls_array = init_wld(tmp_path)
        bridge = _BRIDGE

        corpus, corpus_cls, corpus_held_out = build_corpus(bridge, cls_array)
        samples = _export_samples(model, so_path, bridge, train_az_sae, corpus, corpus_cls, device, cls_array,
                                  is_held_out=corpus_held_out)
        seen_boards = {(b[0], b[1], b[2], b[3]) for b in corpus}
        rollout_boards_merged = 0

        slices = json.loads((ROOT / "reports" / "slices_4pc.json").read_text(encoding="utf-8"))
        root_boards = _canonical_root_boards(slices, bridge)

        out_path = ROOT / "reports" / "distill_4pc.json"
        report: dict = {}
        for round_idx in range(DAGGER_ROUNDS):
            req = {
                "checkpoint_sha256": checkpoint_sha256,
                "ir_sha256": compute_ir_sha256(),
                "sae_latent_dim": int(train_az_sae.D_SPARSE),
                "wld_source": "solve_tb_host_backend_dump",
                "rollout_boards_merged": rollout_boards_merged,
                "samples": samples,
            }
            report = run_synth_cli("distill", req, out_path=out_path)

            if round_idx == DAGGER_ROUNDS - 1:
                break

            policies = [
                {"label": c["material_stratum"]["label"], "policy": c["policy_expr"]["ast"]}
                for c in report["candidates"]
            ]
            dagger_req = {"roots": root_boards, "policies": policies, "maxPlies": DAGGER_MAX_PLIES}
            new_boards = run_synth_cli("dagger-rollout", dagger_req)["boards"]

            # `solve_tb`'s WLD dump (and therefore `encode_full`'s dense
            # rank) EXCLUDES terminal one-side-empty boards (`chk-7d3`'s
            # own `_first_move_groups` takes the identical "opponent
            # pieces empty" boundary as a `Q = +1.0` override rather than
            # a value-head lookup) -- a DAgger rollout CAN reach one as a
            # won-game leaf, so it is dropped from the re-exported corpus
            # here rather than crashing `label_corpus`'s dense-rank lookup.
            fresh = [
                b for b in new_boards
                if _board_key(b) not in seen_boards and b["blackMen"] != 0 and b["whiteMen"] != 0
            ]
            if not fresh:
                continue
            fresh_tuples = [_board_key(b) for b in fresh]
            for t in fresh_tuples:
                seen_boards.add(t)
            fresh_cls = label_corpus(fresh_tuples, cls_array)
            fresh_held_out = [False] * len(fresh_tuples)
            fresh_samples = _export_samples(model, so_path, bridge, train_az_sae, fresh_tuples, fresh_cls, device,
                                            cls_array, is_held_out=fresh_held_out)
            samples.extend(fresh_samples)
            rollout_boards_merged += len(fresh_tuples)

        print(json.dumps({
            "ok": True,
            "synth_cli_ok": True,
            "strata_count": report.get("strata_count"),
            "corpus_size": len(samples),
            "rollout_boards_merged": rollout_boards_merged,
            "viper_weighted": report.get("viper_weighted"),
            "attention_edges_used": report.get("attention_edges_used"),
            "nn_policy_distilled": report.get("nn_policy_distilled"),
            "nn_policy_agreement": report.get("nn_policy_agreement"),
            "lean_validated": report.get("lean_validated"),
            "best": (report.get("leakage_ranked") or [None])[0],
        }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
