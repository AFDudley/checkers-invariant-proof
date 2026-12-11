"""`--check cheese-distill-clean` acceptance oracle (chk-0c1).

Dynamically dispatched by `scripts/gate.sh` (it is not a built-in target):
proves `ml/distill_ir.py` no longer stratifies `build_corpus`'s Black-turn
corpus selection by the retrograde oracle's own WLD verdict, that its
`nnSafe` derivation is the argmax-based, turn-consistent Safe_Black
perspective, and that `reports/distill_4pc.json` /
`reports/sfe_expressivity_4pc.json` carry the real Wave-0 regenerated
fields -- never a second, self-grading mirror of `ml/distill_ir.py`'s own
logic. Surfaces `uniform_corpus_sampling`/`wave0_distill_regenerated`.

Two properties:

1. `uniform_corpus_sampling`: static absence of the deleted
   `safe_idx`/`lose_idx` 50/50-split vocabulary, presence of the
   argmax-based `nnSafe` perspective, AND a real execution of the
   COMMITTED `build_corpus` against a crafted fixture bridge whose single
   material composition is deliberately skewed 10 safe / 90 losing
   Black-turn boards (never 50/50): the stratified code this pebble
   deletes would force an exact 10/10 split whenever `black_target=20`
   (`half = black_target // 2`, both classes present); the fixed uniform
   stride sampling instead preserves the real 10/90 skew it was given
   (2 safe / 18 losing for this exact fixture -- pinned below, the
   deterministic `_stride_pick` output for THIS input, not a tolerance
   band). A safe/lose split of 10/10 here proves the stratification is
   still live; anything else proves it is gone.
2. `wave0_distill_regenerated`: `reports/distill_4pc.json` reports
   `attention_edges_used: false` honestly, every candidate's
   `grounded_concepts` list is preserved without a uniform-truncation
   artifact (lengths must actually vary across candidates -- all 41
   pinned to the same count is exactly the truncation bug this pebble
   fixes), every candidate's `latent_activation_frequency` is in
   `[0, 1]`, the held-out tactical blunder rate carries its exact
   supporting counts, and `checkpoint_sha256` matches the real on-disk
   SHA-256 of `ml/train_4pc_checkpoint.npz` (recomputed from disk here,
   never trusted from the report) and from `reports/train_4pc.json`.
   `reports/sfe_expressivity_4pc.json` carries `ok: true` and the
   required `2Kv2K`/`2Kv1K1M` bank-reachability strata.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys

STRATIFICATION_VOCAB_RE = [re.compile(r"\bsafe_idx\b"), re.compile(r"\blose_idx\b")]

FIXTURE_N = 100
FIXTURE_N_SAFE = 10
FIXTURE_BLACK_TARGET = 20
FIXTURE_WHITE_TARGET = 5
EXPECTED_SAFE_PICKED = 2
EXPECTED_LOSE_PICKED = 18


def _load_distill_ir(ctx):
    """Imports the real, committed `ml/distill_ir.py` by file path (never a
    package import that could resolve to some other copy on `sys.path`)."""
    path = ctx.root / "ml" / "distill_ir.py"
    spec = importlib.util.spec_from_file_location("gate_checks._distill_ir_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _nn_safe_perspective_ok(txt: str) -> bool:
    m = re.search(r"value_argmax\s*=\s*np\.argmax\(\s*value_probs", txt)
    if not m:
        return False
    m = re.search(r"nn_safe_arr\s*=.*", txt)
    if not m:
        return False
    line = m.group(0)
    return all(tok in line for tok in ("wt_arr", "CLS_WIN", "CLS_LOSS"))


def _check_uniform_corpus_sampling(ctx) -> bool:
    path = ctx.root / "ml" / "distill_ir.py"
    if not path.exists():
        ctx.fail("cheese_distill_source", "missing ml/distill_ir.py")
        return False
    txt = path.read_text(encoding="utf-8")
    problems = []
    hits = [p.pattern for p in STRATIFICATION_VOCAB_RE if p.search(txt)]
    if hits:
        problems.append(f"build_corpus still carries oracle-stratification vocabulary: {hits}")
    if not _nn_safe_perspective_ok(txt):
        problems.append(
            "nnSafe is not the argmax-based, turn-consistent Safe_Black perspective "
            "(expected a `value_argmax = np.argmax(value_probs...)` plus an `nn_safe_arr` "
            "assignment gated on `wt_arr` against both `CLS_WIN` and `CLS_LOSS`)"
        )
    if problems:
        ctx.fail("cheese_distill_source", "; ".join(problems))
        return False

    try:
        di = _load_distill_ir(ctx)
    except Exception as e:  # pragma: no cover - surfaced via fail(), never swallowed
        ctx.fail("cheese_distill_corpus_behavior", f"ml/distill_ir.py failed to import: {e}")
        return False

    import numpy as np

    bm_all, wm_all, kg_all, cls = [], [], [], {}
    for i in range(FIXTURE_N):
        bm = 1 << (i % 25)
        wm = 1 << (25 + (i // 25))
        bm_all.append(bm)
        wm_all.append(wm)
        kg_all.append(0)
        cls[(bm, wm, False)] = di.CLS_WIN if i < FIXTURE_N_SAFE else di.CLS_LOSS
        cls[(bm, wm, True)] = di.CLS_UNKNOWN

    class _FixtureBridge:
        def enumerate_boards(self):
            return (
                np.array(bm_all, dtype=np.uint32),
                np.array(wm_all, dtype=np.uint32),
                np.array(kg_all, dtype=np.uint32),
            )

        def encode_full(self, bm, wm, kg, white_turn):
            return (int(bm), int(wm), bool(white_turn))

    boards, labels, _held_out = di.build_corpus(
        _FixtureBridge(), cls, black_target=FIXTURE_BLACK_TARGET, white_target=FIXTURE_WHITE_TARGET,
    )
    black_labels = [lbl for board, lbl in zip(boards, labels) if not board[3]]
    safe_picked = sum(1 for lbl in black_labels if lbl != di.CLS_LOSS)
    lose_picked = sum(1 for lbl in black_labels if lbl == di.CLS_LOSS)

    if safe_picked == lose_picked:
        ctx.fail(
            "cheese_distill_corpus_behavior",
            f"build_corpus picked an exact {safe_picked}/{lose_picked} safe/losing split from a "
            f"{FIXTURE_N_SAFE}/{FIXTURE_N - FIXTURE_N_SAFE} skewed fixture -- still oracle-stratified 50/50",
        )
        return False
    if (safe_picked, lose_picked) != (EXPECTED_SAFE_PICKED, EXPECTED_LOSE_PICKED):
        ctx.fail(
            "cheese_distill_corpus_behavior",
            f"build_corpus picked safe/lose={safe_picked}/{lose_picked}, expected the deterministic "
            f"uniform-stride result {EXPECTED_SAFE_PICKED}/{EXPECTED_LOSE_PICKED} for this fixture",
        )
        return False
    ctx.pass_(
        "cheese_distill_corpus_behavior",
        f"build_corpus preserved the fixture's {FIXTURE_N_SAFE}/{FIXTURE_N - FIXTURE_N_SAFE} skew "
        f"as {safe_picked}/{lose_picked}, never forcing 50/50",
    )
    return True


def _check_wave0_distill_regenerated(ctx) -> bool:
    distill_path = ctx.root / "reports" / "distill_4pc.json"
    expr_path = ctx.root / "reports" / "sfe_expressivity_4pc.json"
    train_path = ctx.root / "reports" / "train_4pc.json"
    ckpt_path = ctx.root / "ml" / "train_4pc_checkpoint.npz"
    if not ctx.require_files(
        "cheese_distill_reports_present",
        ["reports/distill_4pc.json", "reports/sfe_expressivity_4pc.json", "reports/train_4pc.json",
         "ml/train_4pc_checkpoint.npz"],
    ):
        return False

    problems = []
    distill = json.loads(distill_path.read_text(encoding="utf-8"))
    expr = json.loads(expr_path.read_text(encoding="utf-8"))
    train = json.loads(train_path.read_text(encoding="utf-8"))

    if distill.get("attention_edges_used") is not False:
        problems.append(f"attention_edges_used={distill.get('attention_edges_used')!r} != false")

    candidates = distill.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        problems.append("missing/empty candidates")
    else:
        gc_lens = sorted({len(c.get("grounded_concepts") or []) for c in candidates})
        if len(gc_lens) <= 1:
            problems.append(f"every candidate's grounded_concepts has the SAME length {gc_lens} -- truncation artifact")
        freqs = [c.get("latent_activation_frequency") for c in candidates]
        bad_freqs = [f for f in freqs if not isinstance(f, (int, float)) or isinstance(f, bool) or not (0.0 <= f <= 1.0)]
        if bad_freqs:
            problems.append(f"latent_activation_frequency out of [0,1]: {bad_freqs}")

    for field in ("held_out_tactical_states", "held_out_tactical_sym_blunders", "held_out_tactical_nn_blunders"):
        val = distill.get(field)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or val < 0:
            problems.append(f"{field}={val!r} missing/invalid exact tactical-blunder count")

    expected_sha = train.get("checkpoint_sha256")
    on_disk_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    if not expected_sha or on_disk_sha != expected_sha:
        problems.append(
            f"reports/train_4pc.json checkpoint_sha256={expected_sha!r} != "
            f"recomputed on-disk ml/train_4pc_checkpoint.npz sha256={on_disk_sha!r}"
        )
    if distill.get("checkpoint_sha256") != expected_sha:
        problems.append(
            f"reports/distill_4pc.json checkpoint_sha256={distill.get('checkpoint_sha256')!r} != "
            f"reports/train_4pc.json checkpoint_sha256={expected_sha!r}"
        )

    if expr.get("ok") is not True:
        problems.append(f"reports/sfe_expressivity_4pc.json ok={expr.get('ok')!r} != true")
    expr_strata = {s.get("stratum") for s in (expr.get("strata") or [])}
    missing_strata = {"2Kv2K", "2Kv1K1M"} - expr_strata
    if missing_strata:
        problems.append(f"reports/sfe_expressivity_4pc.json missing required strata: {sorted(missing_strata)}")

    if problems:
        ctx.fail("cheese_distill_reports_honest", "; ".join(problems))
        return False
    ctx.pass_(
        "cheese_distill_reports_honest",
        f"{len(candidates)} candidates, grounded_concepts lengths vary, "
        f"checkpoint_sha256 verified on-disk, sfe_expressivity_4pc.json ok=true",
    )
    return True


def run(ctx) -> None:
    uniform_corpus_sampling = _check_uniform_corpus_sampling(ctx)
    wave0_distill_regenerated = _check_wave0_distill_regenerated(ctx)
    ctx.surfaced["uniform_corpus_sampling"] = uniform_corpus_sampling
    ctx.surfaced["wave0_distill_regenerated"] = wave0_distill_regenerated
