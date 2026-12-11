#!/usr/bin/env python3
"""chk-56f: full-population Baseline A / Baseline B SFE ablations.

Writes `reports/sfe_null_baselines_4pc.json`.

**Baseline A (expanded trivial-occupancy classifier)**: the best F1 any
member of `CheckersSynth.CheckersDomain.checkersPredDomain`'s OWN literal
predicate family (`liftMask`'s `empty`/`nonempty`/`odd`/`even` over the 3
raw occupancy channels `blk`/`wht`/`kng`) plus every pairwise `combineAnd`/
`orE` composition achieves against the real retrograde Safe_Black ground
truth, searched over the COMPLETE, non-degenerate `<=4`-piece board
population (never a sample) for both the Black-turn-only set
(6,408,836 boards) and the mixed (Black+White-turn) set (12,817,672
states). `MaskExpr.blackMask`/`whiteMask`/`kingsMask` are a literal
identity read of a board's own `blackMen`/`whiteMen`/`kings` fields
(`CheckersCore.Invariant.MaskExpr.eval`), so this family is evaluated here
via plain vectorized NumPy bitwise arithmetic -- never a second mirror of
move-generation/transition logic -- and is cross-checked bit-for-bit
against the real `lake exe synth_cli --eval-check` evaluator on a real
board sample (`_verify_predicate_family_against_lean`) before the full
6.4M-scale numpy search is trusted; a mismatch raises rather than silently
falling back.

**Baseline B (full null-baseline ablation)**: `ml/distill_ir.py`'s real
corpus sampling + `batched_export_distill` + `lake exe synth_cli --distill`
driver is reused UNCHANGED (never re-implemented) for three identical
Wave-0 (no DAgger-rollout) distillation passes over the SAME corpus:

1. `real` -- the real trained checkpoint (`ml/train_4pc_checkpoint.npz`).
2. `slot_permuted_latents` -- the real checkpoint's own export, with every
   board's own `entityLatents` `entityIdx` (physical-square) labels
   replaced by an independent, uniformly random FULL permutation of that
   board's own occupied slots (never a partial/half-shuffle) -- a
   null-hypothesis test of whether grounding survives breaking the true
   per-square NN-latent<->geometry correspondence.
3. `random_init` -- a freshly, randomly initialized `PieceHypergraphAZ`
   with IDENTICAL architecture, never trained, exported the same way.

Every variant's synthesized (fortress, policy) pair is then extracted per
material stratum (41 strata, `report["candidates"]`) and evaluated against
ITS OWN exact-composition subset of the complete board population via the
real `lake exe synth_cli --eval-check` evaluator (never a second
`BitboardExpr`/`PolicyExpr` interpreter) -- aggregated across all 41 strata
this covers the complete 6,408,836-board Black-turn population (and its
12,817,672-state mixed-turn superset) exactly once each, with exact
integer TP/FP/FN/TN counts. Policy legality is checked via the real
compiled `ckr_bridge.move_legal_atomic` oracle (never a second legality
mirror).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import baselines.ckr_bridge as ckr_bridge  # noqa: E402  compiled checkers_ir.cuh ctypes binding
import baselines.run_baselines as run_baselines  # noqa: E402  reuse the real solve_tb compile/run/dump-reader
import ml.distill_ir as di  # noqa: E402  reuse the real corpus/export/synth_cli driver, never a second copy

LEAN_DIR = ROOT / "lean"
MASK32 = 0xFFFFFFFF
CLS_DRAW, CLS_WIN, CLS_LOSS = 0, 1, 2  # matches `cpp/retrograde/solve_tb.cu`'s enum

RANDOM_INIT_SEED = 56_412_026     # Baseline B variant 3: random-init network (torch.manual_seed)
SLOT_PERMUTE_SEED = 56_412_027    # Baseline B variant 2: within-board entityLatents permutation
VERIFY_SAMPLE_SIZE = 4_000        # real boards cross-checked bit-for-bit against real Lean eval-check

EXPECTED_BLACK_TURN_BOARDS = 6_408_836
EXPECTED_MIXED_TURN_STATES = 12_817_672


def _popcount32(arr: np.ndarray) -> np.ndarray:
    """Vectorized 32-bit SWAR popcount, matching `CheckersCore.Invariant.popcount32`
    bit-for-bit (same algorithm as `ml.train_az_sae`'s own bitboard features)."""
    a = arr.astype(np.uint32)
    a = a - ((a >> np.uint32(1)) & np.uint32(0x55555555))
    a = (a & np.uint32(0x33333333)) + ((a >> np.uint32(2)) & np.uint32(0x33333333))
    a = (a + (a >> np.uint32(4))) & np.uint32(0x0F0F0F0F)
    return ((a * np.uint32(0x01010101)) >> np.uint32(24)).astype(np.int64)


def _material_key_vec(bm: np.ndarray, wm: np.ndarray, kg: np.ndarray):
    """Vectorized `ml.distill_ir.material_key`: `(black_men, black_kings,
    white_men, white_kings)`, elementwise over the full board population."""
    return (
        _popcount32(bm & ~kg & MASK32),
        _popcount32(bm & kg),
        _popcount32(wm & ~kg & MASK32),
        _popcount32(wm & kg),
    )


def boards_to_json(bm: np.ndarray, wm: np.ndarray, kg: np.ndarray, turn_label: str) -> list[dict]:
    return [
        {"blackMen": int(b), "whiteMen": int(w), "kings": int(k),
         "turn": turn_label, "midJump": False, "jumperSq": 0}
        for b, w, k in zip(bm.tolist(), wm.tolist(), kg.tolist())
    ]


def eval_check(fortress_ast: dict, policy_ast: dict, boards_json: list[dict],
               scratch_dir: Path, tag: str) -> dict:
    """Real `lake exe synth_cli --eval-check` invocation (`CheckersSynth.
    Emit.runEvalCheck`) -- the SAME real Lean `BitboardExpr.eval`/
    `PolicyExpr.select` `cegar/hybrid_cegar.py` cross-checks against,
    never a second interpreter."""
    in_path = scratch_dir / f"{tag}_in.json"
    out_path = scratch_dir / f"{tag}_out.json"
    in_path.write_text(json.dumps({"fortress": fortress_ast, "policy": policy_ast, "boards": boards_json}))
    proc = subprocess.run(
        ["lake", "exe", "synth_cli", "--eval-check", str(in_path), str(out_path)],
        cwd=LEAN_DIR, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"synth_cli --eval-check failed for {tag}:\n{proc.stdout}\n{proc.stderr}")
    out = json.loads(out_path.read_text())
    in_path.unlink(missing_ok=True)
    out_path.unlink(missing_ok=True)
    return out


def _verify_predicate_family_against_lean(bm: np.ndarray, wm: np.ndarray, kg: np.ndarray,
                                           scratch_dir: Path) -> None:
    """A judge never fails open: proves the vectorized NumPy mirror of
    `checkersPredDomain`'s literal/pairwise predicate family agrees
    bit-for-bit with the real Lean evaluator on a real board sample BEFORE
    the full 6.4M-scale search below is trusted. Raises (never silently
    continues) on any disagreement."""
    n = min(VERIFY_SAMPLE_SIZE, bm.shape[0])
    sbm, swm, skg = bm[:n], wm[:n], kg[:n]
    pc_w = _popcount32(swm)
    pc_k = _popcount32(skg)
    pc_b = _popcount32(sbm)
    checks = [
        ("empty_blk", sbm == 0, {"node": "isEmpty", "e": {"node": "blackMask"}}),
        ("nonempty_wht", swm != 0, {"node": "notE", "e": {"node": "isEmpty", "e": {"node": "whiteMask"}}}),
        ("odd_kng", (pc_k % 2 == 1), {"node": "popcountOdd", "e": {"node": "kingsMask"}}),
        ("even_blk", (pc_b % 2 == 0), {"node": "notE", "e": {"node": "popcountOdd", "e": {"node": "blackMask"}}}),
        ("andE_nonempty_wht_odd_wht", (swm != 0) & (pc_w % 2 == 1),
         {"node": "andE",
          "l": {"node": "notE", "e": {"node": "isEmpty", "e": {"node": "whiteMask"}}},
          "r": {"node": "popcountOdd", "e": {"node": "whiteMask"}}}),
        ("orE_empty_kng_even_wht", (skg == 0) | (pc_w % 2 == 0),
         {"node": "orE",
          "l": {"node": "isEmpty", "e": {"node": "kingsMask"}},
          "r": {"node": "notE", "e": {"node": "popcountOdd", "e": {"node": "whiteMask"}}}}),
    ]
    boards_json = boards_to_json(sbm, swm, skg, "black")
    for name, arr, ast in checks:
        out = eval_check(ast, {"node": "firstLegalJump"}, boards_json, scratch_dir, f"verify_{name}")
        lean_arr = np.array(out["fortress_evals"], dtype=bool)
        if not np.array_equal(lean_arr, arr):
            mismatches = int(np.count_nonzero(lean_arr != arr))
            raise RuntimeError(
                f"Baseline A predicate family NumPy mirror disagrees with real Lean "
                f"eval-check for {name}: {mismatches}/{n} boards mismatch"
            )


def _f1_counts(pred: np.ndarray, label: np.ndarray) -> dict:
    tp = int(np.count_nonzero(pred & label))
    fp = int(np.count_nonzero(pred & ~label))
    fn = int(np.count_nonzero(~pred & label))
    tn = int(np.count_nonzero(~pred & ~label))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _f1_of(counts: dict) -> float:
    denom = 2 * counts["tp"] + counts["fp"] + counts["fn"]
    return (2.0 * counts["tp"] / denom) if denom else 0.0


def trivial_baseline_search(bm: np.ndarray, wm: np.ndarray, kg: np.ndarray,
                             label_black: np.ndarray, label_white: np.ndarray) -> dict:
    """Baseline A: exhaustive best-F1 search over `checkersPredDomain`'s own
    literal (`empty`/`nonempty`/`odd`/`even` x `blk`/`wht`/`kng` = 12) plus
    every pairwise `andE`/`orE` composition (12*12*2 = 288) -- 300
    predicates total -- against the real Safe_Black ground truth, on the
    FULL population, for both the Black-turn-only and mixed-turn sets."""
    lits: dict[str, np.ndarray] = {}
    lits_ast: dict[str, dict] = {}
    for mask_name, arr, ast in (
        ("blk", bm, {"node": "blackMask"}),
        ("wht", wm, {"node": "whiteMask"}),
        ("kng", kg, {"node": "kingsMask"}),
    ):
        pc = _popcount32(arr)
        lits[f"empty({mask_name})"] = (arr == 0)
        lits_ast[f"empty({mask_name})"] = {"node": "isEmpty", "e": ast}
        lits[f"nonempty({mask_name})"] = (arr != 0)
        lits_ast[f"nonempty({mask_name})"] = {"node": "notE", "e": {"node": "isEmpty", "e": ast}}
        lits[f"odd({mask_name})"] = (pc % 2 == 1)
        lits_ast[f"odd({mask_name})"] = {"node": "popcountOdd", "e": ast}
        lits[f"even({mask_name})"] = (pc % 2 == 0)
        lits_ast[f"even({mask_name})"] = {"node": "notE", "e": {"node": "popcountOdd", "e": ast}}

    names = list(lits.keys())
    best_black = None
    best_mixed = None

    def consider(name: str, arr: np.ndarray, ast: dict) -> None:
        nonlocal best_black, best_mixed
        cb = _f1_counts(arr, label_black)
        cw = _f1_counts(arr, label_white)
        cmix = {k: cb[k] + cw[k] for k in ("tp", "fp", "fn", "tn")}
        fb = _f1_of(cb)
        fmix = _f1_of(cmix)
        if best_black is None or fb > best_black["metrics"]["f1"]:
            best_black = {"name": name, "ast": ast, "metrics": {**cb, "f1": fb}}
        if best_mixed is None or fmix > best_mixed["metrics"]["f1"]:
            best_mixed = {"name": name, "ast": ast, "metrics": {**cmix, "f1": fmix}}

    for name in names:
        consider(name, lits[name], lits_ast[name])
    for i in names:
        for j in names:
            a_arr, a_ast = lits[i], lits_ast[i]
            b_arr, b_ast = lits[j], lits_ast[j]
            consider(f"andE({i},{j})", a_arr & b_arr, {"node": "andE", "l": a_ast, "r": b_ast})
            consider(f"orE({i},{j})", a_arr | b_arr, {"node": "orE", "l": a_ast, "r": b_ast})

    return {
        "predicate_family_size": len(names) + 2 * len(names) * len(names),
        "black_turn": best_black,
        "mixed_turn": best_mixed,
    }


def permute_entity_latents(samples: list[dict], seed: int) -> list[dict]:
    """Baseline B variant 2 (null baseline): for every board sample,
    applies an independent, uniformly random FULL permutation of its own
    `entityLatents`' `entityIdx` (physical-square) labels among that
    board's own occupied slots (never a partial/half-shuffle, and never a
    single global permutation shared across boards) -- breaking the true
    per-square NN-latent<->geometry correspondence while leaving every
    other field (the real board, the real `wld` label, `nnSafe`,
    `actionsQ`) untouched."""
    rng = np.random.default_rng(seed)
    out = []
    for s in samples:
        s2 = dict(s)
        ents = s["entityLatents"]
        distinct = sorted({e["entityIdx"] for e in ents})
        if len(distinct) >= 2:
            perm = rng.permutation(len(distinct))
            mapping = {old: distinct[int(p)] for old, p in zip(distinct, perm)}
        else:
            mapping = {d: d for d in distinct}
        s2["entityLatents"] = [{**e, "entityIdx": mapping[e["entityIdx"]]} for e in ents]
        out.append(s2)
    return out


def build_random_init_model(device):
    """Baseline B variant 3: a freshly, randomly initialized
    `PieceHypergraphAZ` with IDENTICAL architecture to the real trained
    checkpoint, never trained. Returns `(model, state_sha256)` -- the
    SHA-256 of its own (seeded, reproducible) random weights, for
    provenance parity with the real checkpoint's `checkpoint_sha256`."""
    import torch
    import ml.train_az_sae as train_az_sae

    torch.manual_seed(RANDOM_INIT_SEED)
    model = train_az_sae.PieceHypergraphAZ(d=train_az_sae.D_MODEL, n_steps=train_az_sae.RECURRENT_STEPS).to(device)
    model.eval()
    sd = model.state_dict()
    blob = b"".join(sd[k].detach().cpu().numpy().astype(np.float32).tobytes() for k in sorted(sd.keys()))
    return model, sha256(blob).hexdigest()


def evaluate_variant_full_population(report: dict, bm: np.ndarray, wm: np.ndarray, kg: np.ndarray,
                                      cls: np.ndarray, bridge: "ckr_bridge.CkrBridge",
                                      scratch_dir: Path, tag: str) -> dict:
    """Evaluates every one of the 41 synthesized `(fortress, policy)` pairs
    against ITS OWN exact material-composition subset of the complete,
    non-degenerate `<=4`-piece board population (`cls[2*rank]` = Black-turn
    / `cls[2*rank+1]` = White-turn real retrograde WLD label, matching
    `ml.distill_ir.init_wld`'s own indexing convention) -- aggregating
    exact TP/FP/FN/TN across all 41 strata covers the complete
    6,408,836-board Black-turn population and its 12,817,672-state
    mixed-turn superset exactly once each. Policy legality is checked via
    the real compiled `ckr_bridge.move_legal_atomic` oracle."""
    candidates_by_id = {c["id"]: c for c in report["candidates"]}
    bk, bK, w_m, wK = _material_key_vec(bm, wm, kg)

    agg_black = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    agg_mixed = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    legal_count = 0
    legal_total = 0
    stratum_board_counts: dict[str, int] = {}

    for stratum in report["strata"]:
        cid = stratum["candidate_id"]
        cand = candidates_by_id[cid]
        fortress_ast = cand["bitboard_expr"]["ast"]
        policy_ast = cand["policy_expr"]["ast"]
        mask = (
            (bk == stratum["black_men"]) & (bK == stratum["black_kings"])
            & (w_m == stratum["white_men"]) & (wK == stratum["white_kings"])
        )
        idx = np.nonzero(mask)[0]
        stratum_board_counts[cid] = int(idx.size)
        if idx.size == 0:
            continue
        sbm, swm, skg = bm[idx], wm[idx], kg[idx]
        black_json = boards_to_json(sbm, swm, skg, "black")
        white_json = boards_to_json(sbm, swm, skg, "white")
        out = eval_check(fortress_ast, policy_ast, black_json + white_json, scratch_dir, f"{tag}_{cid}")
        n = idx.size
        evals = np.array(out["fortress_evals"], dtype=bool)
        black_pred, white_pred = evals[:n], evals[n:]
        black_moves = out["policy_moves"][:n]

        cls_black = cls[2 * idx]
        cls_white = cls[2 * idx + 1]
        label_black = cls_black != CLS_LOSS
        label_white = cls_white != CLS_WIN

        cb = _f1_counts(black_pred, label_black)
        cw = _f1_counts(white_pred, label_white)
        for k in ("tp", "fp", "fn", "tn"):
            agg_black[k] += cb[k]
            agg_mixed[k] += cb[k] + cw[k]

        for bm_i, wm_i, kg_i, mv in zip(sbm.tolist(), swm.tolist(), skg.tolist(), black_moves):
            from_sq, direction, is_jump = int(mv[0]), int(mv[1]), bool(mv[2])
            legal_total += 1
            if bridge.move_legal_atomic(bm_i, wm_i, kg_i, False, False, 0, from_sq, direction, is_jump):
                legal_count += 1

    total_black = sum(stratum_board_counts.values())
    return {
        "black_turn": {**agg_black, "f1": _f1_of(agg_black)},
        "mixed_turn": {**agg_mixed, "f1": _f1_of(agg_mixed)},
        "black_turn_boards_evaluated": total_black,
        "mixed_turn_states_evaluated": 2 * total_black,
        "stratum_board_counts": stratum_board_counts,
        "policy_legal_moves": legal_count,
        "policy_moves_evaluated": legal_total,
        "policy_legal_move_rate": (legal_count / legal_total) if legal_total else 0.0,
    }


def main() -> int:
    import torch
    import ml.train_az_sae as train_az_sae

    with tempfile.TemporaryDirectory(prefix="sfe_ablations_") as tmp:
        tmp_path = Path(tmp)

        bin_path = run_baselines._compile_solve_tb(tmp_path)
        _report_json, dump_path = run_baselines._run_solve_tb(bin_path, tmp_path)
        boards, cls, num_boards, n_states = run_baselines._load_dump(dump_path)
        if num_boards != EXPECTED_BLACK_TURN_BOARDS or n_states != EXPECTED_MIXED_TURN_STATES:
            raise RuntimeError(
                f"unexpected real retrograde population size: {num_boards} boards / "
                f"{n_states} states (expected {EXPECTED_BLACK_TURN_BOARDS} / {EXPECTED_MIXED_TURN_STATES})"
            )

        bm_full = boards[:, 0].astype(np.uint32)
        wm_full = boards[:, 1].astype(np.uint32)
        kg_full = boards[:, 2].astype(np.uint32)
        label_black_full = cls[0::2] != CLS_LOSS
        label_white_full = cls[1::2] != CLS_WIN

        so_path = ckr_bridge.compile_bridge(tmp_path)
        bridge = ckr_bridge.CkrBridge(so_path)

        _verify_predicate_family_against_lean(bm_full, wm_full, kg_full, tmp_path)
        baseline_a = trivial_baseline_search(bm_full, wm_full, kg_full, label_black_full, label_white_full)

        corpus, corpus_cls, corpus_held_out = di.build_corpus(bridge, cls)

        device = torch.device("cpu")
        model, checkpoint_sha256 = di.load_p09_checkpoint()
        samples_real = di._export_samples(
            model, so_path, bridge, train_az_sae, corpus, corpus_cls, device, cls, is_held_out=corpus_held_out,
        )
        samples_permuted = permute_entity_latents(samples_real, SLOT_PERMUTE_SEED)
        model_random, random_init_state_sha256 = build_random_init_model(device)
        samples_random = di._export_samples(
            model_random, so_path, bridge, train_az_sae, corpus, corpus_cls, device, cls, is_held_out=corpus_held_out,
        )

        ir_sha256 = di.compute_ir_sha256()
        variant_samples = {
            "real": samples_real,
            "slot_permuted_latents": samples_permuted,
            "random_init": samples_random,
        }
        variant_checkpoint_sha = {
            "real": checkpoint_sha256,
            "slot_permuted_latents": checkpoint_sha256,
            "random_init": random_init_state_sha256,
        }

        variants_out: dict[str, dict] = {}
        for tag, vsamples in variant_samples.items():
            req = {
                "checkpoint_sha256": variant_checkpoint_sha[tag],
                "ir_sha256": ir_sha256,
                "sae_latent_dim": int(train_az_sae.D_SPARSE),
                "wld_source": "solve_tb_host_backend_dump",
                "rollout_boards_merged": 0,
                "samples": vsamples,
            }
            scratch_report = tmp_path / f"distill_{tag}.json"
            report = di.run_synth_cli("distill", req, out_path=scratch_report)
            distill_report_sha256 = sha256(scratch_report.read_bytes()).hexdigest()
            full_pop = evaluate_variant_full_population(
                report, bm_full, wm_full, kg_full, cls, bridge, tmp_path, tag,
            )
            variants_out[tag] = {
                "distill_report_sha256": distill_report_sha256,
                "checkpoint_sha256": variant_checkpoint_sha[tag],
                "sample_scale_grounding": {
                    "note": "sample-scale (held-out corpus subset), computed for free inside this SAME --distill call -- NOT the full-population metric below",
                    "corpus_size": report.get("corpus_size"),
                    "grounding_mean_f1": report.get("grounding_mean_f1"),
                    "mixed_turn_grounding_mean_f1": report.get("mixed_turn_grounding_mean_f1"),
                    "trivial_baseline_f1": report.get("trivial_baseline_f1"),
                    "f1_lift_vs_trivial": report.get("f1_lift_vs_trivial"),
                },
                "full_population": full_pop,
                "f1_lift_vs_baseline_a": {
                    "black_turn": full_pop["black_turn"]["f1"] - baseline_a["black_turn"]["metrics"]["f1"],
                    "mixed_turn": full_pop["mixed_turn"]["f1"] - baseline_a["mixed_turn"]["metrics"]["f1"],
                },
            }

        black_counts = {tag: v["full_population"]["black_turn_boards_evaluated"] for tag, v in variants_out.items()}
        if not all(c == EXPECTED_BLACK_TURN_BOARDS for c in black_counts.values()):
            raise RuntimeError(f"full-population coverage mismatch across variants: {black_counts}")

        out = {
            "ok": True,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ir_sha256": ir_sha256,
            "checkpoint_sha256": checkpoint_sha256,
            "random_init_seed": RANDOM_INIT_SEED,
            "slot_permutation_seed": SLOT_PERMUTE_SEED,
            "black_turn_boards_total": EXPECTED_BLACK_TURN_BOARDS,
            "mixed_turn_states_total": EXPECTED_MIXED_TURN_STATES,
            "wld_source": "solve_tb_host_backend_dump",
            "baseline_a_expanded": {
                "description": (
                    "best F1 over CheckersSynth.CheckersDomain.checkersPredDomain's own "
                    "literal (empty/nonempty/odd/even x blk/wht/kng) plus every pairwise "
                    "andE/orE predicate, against the real retrograde Safe_Black ground "
                    "truth, searched over the COMPLETE board population (never a sample), "
                    "cross-checked bit-for-bit against real lake exe synth_cli --eval-check"
                ),
                "predicate_family_size": baseline_a["predicate_family_size"],
                "black_turn": baseline_a["black_turn"],
                "mixed_turn": baseline_a["mixed_turn"],
            },
            "baseline_b_full_ablation": variants_out,
        }
        out_path = ROOT / "reports" / "sfe_null_baselines_4pc.json"
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"ok": True, "wrote": str(out_path)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
