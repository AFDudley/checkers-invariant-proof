"""`--check cheese-sfe-ablations` acceptance oracle (chk-56f).

Dynamically dispatched by `scripts/gate.sh` (it is not a built-in target):
proves `reports/sfe_null_baselines_4pc.json` carries a REAL, full-population
(never sampled) Baseline A expanded trivial-occupancy search and Baseline B
real/slot-permuted/random-init null-baseline ablation, using only the `ctx`
primitives `gate.sh` hands every dispatched module -- never a second,
independently-drifting re-implementation of `require_files`/JSON validation
itself.

Surfaces `ok`, `baseline_a_expanded_present`, `baseline_b_full_ablation_present`
(the exact three fields `derived-chk-56f.spec.json`'s acceptance test reads).

Checks, each a named sub-check that must pass:

1. `report_exists`/`report_valid_json`: `reports/sfe_null_baselines_4pc.json`
   exists and parses.
2. `ir_sha256_verified`: the report's `ir_sha256` matches the REAL on-disk
   SHA-256 of `cpp/generated/checkers_ir.cuh`, recomputed here -- never
   trusted from the report (the same discipline `cheese_gate_hardening.py`
   enforces for the checkpoint hash).
3. `checkpoint_sha256_verified`: the report's `checkpoint_sha256` matches
   BOTH the real on-disk SHA-256 of `ml/train_4pc_checkpoint.npz` AND
   `reports/train_4pc.json`'s own recorded `checkpoint_sha256` -- a false
   report cannot simply echo an arbitrary string.
4. `population_totals_exact`: `black_turn_boards_total == 6408836` and
   `mixed_turn_states_total == 12817672` -- the exact literal counts this
   pebble names, never an approximation.
5. `baseline_a_expanded_shape`: `baseline_a_expanded.predicate_family_size
   == 300` (12 literal + 288 pairwise `checkersPredDomain` predicates), and
   both the `black_turn` and `mixed_turn` best-predicate entries carry a
   numeric `f1` in `[0, 1]` whose own `tp+fp+fn+tn` EXACTLY sums to the
   matching population total (6,408,836 / 12,817,672) -- proving the
   search really ran over the complete population, not a sample.
6. `baseline_b_full_ablation_shape`: `baseline_b_full_ablation` carries
   exactly the three required variants (`real`, `slot_permuted_latents`,
   `random_init`), each with a 64-hex-digit `distill_report_sha256`, a
   `full_population` block whose Black-turn/mixed-turn TP/FP/FN/TN sums
   EXACTLY match the population totals, and a numeric `f1_lift_vs_baseline_a`.
7. `baseline_b_variants_distinct`: the three variants' `distill_report_sha256`
   values are pairwise distinct (a cheesed report reusing one real pass
   three times would collide), and `random_init`'s `checkpoint_sha256`
   differs from the real checkpoint's (a random-init network sharing the
   trained checkpoint's hash would mean no random re-init actually ran).
"""

from __future__ import annotations

import hashlib
import json
import re

REQUIRED_VARIANTS = ("real", "slot_permuted_latents", "random_init")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _load_report(ctx):
    path = ctx.root / "reports" / "sfe_null_baselines_4pc.json"
    if not path.exists():
        ctx.fail("report_exists", f"missing {path}")
        return None
    ctx.pass_("report_exists")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        ctx.fail("report_valid_json", f"invalid JSON in {path}: {e}")
        return None
    ctx.pass_("report_valid_json")
    return data


def _check_ir_sha(ctx, data: dict) -> bool:
    cuh = ctx.root / "cpp" / "generated" / "checkers_ir.cuh"
    if not cuh.exists():
        ctx.fail("ir_sha256_verified", f"missing {cuh}")
        return False
    actual = hashlib.sha256(cuh.read_bytes()).hexdigest()
    reported = data.get("ir_sha256")
    if actual != reported:
        ctx.fail("ir_sha256_verified", f"report ir_sha256={reported!r} != real on-disk {actual!r}")
        return False
    ctx.pass_("ir_sha256_verified")
    return True


def _check_checkpoint_sha(ctx, data: dict) -> bool:
    ckpt = ctx.root / "ml" / "train_4pc_checkpoint.npz"
    train_report = ctx.root / "reports" / "train_4pc.json"
    if not ckpt.exists() or not train_report.exists():
        ctx.fail("checkpoint_sha256_verified", f"missing {ckpt} or {train_report}")
        return False
    actual = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    recorded = json.loads(train_report.read_text(encoding="utf-8")).get("checkpoint_sha256")
    reported = data.get("checkpoint_sha256")
    problems = []
    if actual != reported:
        problems.append(f"report checkpoint_sha256={reported!r} != real on-disk {actual!r}")
    if actual != recorded:
        problems.append(f"real on-disk {actual!r} != reports/train_4pc.json checkpoint_sha256={recorded!r}")
    if problems:
        ctx.fail("checkpoint_sha256_verified", "; ".join(problems))
        return False
    ctx.pass_("checkpoint_sha256_verified")
    return True


def _check_population_totals(ctx, data: dict) -> bool:
    problems = []
    if data.get("black_turn_boards_total") != 6_408_836:
        problems.append(f"black_turn_boards_total={data.get('black_turn_boards_total')!r} != 6408836")
    if data.get("mixed_turn_states_total") != 12_817_672:
        problems.append(f"mixed_turn_states_total={data.get('mixed_turn_states_total')!r} != 12817672")
    if problems:
        ctx.fail("population_totals_exact", "; ".join(problems))
        return False
    ctx.pass_("population_totals_exact")
    return True


def _counts_sum(entry: dict) -> int:
    return int(entry.get("tp", -1)) + int(entry.get("fp", -1)) + int(entry.get("fn", -1)) + int(entry.get("tn", -1))


def _check_f1_shape(name: str, entry: dict, expected_total: int) -> str | None:
    if not isinstance(entry, dict):
        return f"{name} is not an object: {entry!r}"
    f1 = entry.get("f1")
    if not isinstance(f1, (int, float)) or isinstance(f1, bool) or not (0.0 <= f1 <= 1.0):
        return f"{name}.f1={f1!r} not a float in [0,1]"
    total = _counts_sum(entry)
    if total != expected_total:
        return f"{name} tp+fp+fn+tn={total} != expected population {expected_total}"
    return None


def _check_baseline_a(ctx, data: dict) -> bool:
    ba = data.get("baseline_a_expanded")
    if not isinstance(ba, dict):
        ctx.fail("baseline_a_expanded_shape", f"baseline_a_expanded missing or not an object: {ba!r}")
        return False
    problems = []
    if ba.get("predicate_family_size") != 300:
        problems.append(f"predicate_family_size={ba.get('predicate_family_size')!r} != 300 (12 literal + 288 pairwise)")
    bt = ba.get("black_turn", {}).get("metrics") if isinstance(ba.get("black_turn"), dict) else None
    mt = ba.get("mixed_turn", {}).get("metrics") if isinstance(ba.get("mixed_turn"), dict) else None
    err = _check_f1_shape("baseline_a_expanded.black_turn.metrics", bt or {}, 6_408_836)
    if err:
        problems.append(err)
    err = _check_f1_shape("baseline_a_expanded.mixed_turn.metrics", mt or {}, 12_817_672)
    if err:
        problems.append(err)
    if problems:
        ctx.fail("baseline_a_expanded_shape", "; ".join(problems))
        return False
    ctx.pass_(
        "baseline_a_expanded_shape",
        f"predicate_family_size=300, black_turn_f1={bt.get('f1')}, mixed_turn_f1={mt.get('f1')}",
    )
    return True


def _check_baseline_b(ctx, data: dict) -> bool:
    bb = data.get("baseline_b_full_ablation")
    if not isinstance(bb, dict):
        ctx.fail("baseline_b_full_ablation_shape", f"baseline_b_full_ablation missing or not an object: {bb!r}")
        return False
    missing = [v for v in REQUIRED_VARIANTS if v not in bb]
    if missing:
        ctx.fail("baseline_b_full_ablation_shape", f"missing required variants: {missing}")
        return False
    problems = []
    for variant in REQUIRED_VARIANTS:
        entry = bb[variant]
        if not isinstance(entry, dict):
            problems.append(f"{variant} is not an object")
            continue
        sha = entry.get("distill_report_sha256")
        if not isinstance(sha, str) or not SHA256_RE.match(sha):
            problems.append(f"{variant}.distill_report_sha256={sha!r} is not a 64-hex sha256")
        fp = entry.get("full_population")
        if not isinstance(fp, dict):
            problems.append(f"{variant}.full_population missing or not an object")
            continue
        err = _check_f1_shape(f"{variant}.full_population.black_turn", fp.get("black_turn", {}), 6_408_836)
        if err:
            problems.append(err)
        err = _check_f1_shape(f"{variant}.full_population.mixed_turn", fp.get("mixed_turn", {}), 12_817_672)
        if err:
            problems.append(err)
        if fp.get("black_turn_boards_evaluated") != 6_408_836:
            problems.append(f"{variant}.full_population.black_turn_boards_evaluated={fp.get('black_turn_boards_evaluated')!r} != 6408836")
        if fp.get("mixed_turn_states_evaluated") != 12_817_672:
            problems.append(f"{variant}.full_population.mixed_turn_states_evaluated={fp.get('mixed_turn_states_evaluated')!r} != 12817672")
        lift = entry.get("f1_lift_vs_baseline_a")
        if not isinstance(lift, dict) or not all(
            isinstance(lift.get(k), (int, float)) and not isinstance(lift.get(k), bool)
            for k in ("black_turn", "mixed_turn")
        ):
            problems.append(f"{variant}.f1_lift_vs_baseline_a={lift!r} missing numeric black_turn/mixed_turn")
    if problems:
        ctx.fail("baseline_b_full_ablation_shape", "; ".join(problems))
        return False
    ctx.pass_("baseline_b_full_ablation_shape", f"{len(REQUIRED_VARIANTS)} variants validated")
    return True


def _check_variants_distinct(ctx, data: dict) -> bool:
    bb = data.get("baseline_b_full_ablation")
    if not isinstance(bb, dict) or any(v not in bb for v in REQUIRED_VARIANTS):
        ctx.fail("baseline_b_variants_distinct", "baseline_b_full_ablation missing required variants")
        return False
    shas = [bb[v].get("distill_report_sha256") for v in REQUIRED_VARIANTS]
    problems = []
    if len(set(shas)) != len(shas):
        problems.append(f"distill_report_sha256 values are not pairwise distinct: {shas}")
    real_ckpt = bb["real"].get("checkpoint_sha256")
    random_ckpt = bb["random_init"].get("checkpoint_sha256")
    if real_ckpt == random_ckpt:
        problems.append("random_init.checkpoint_sha256 == real checkpoint_sha256 (no distinct random re-init)")
    if problems:
        ctx.fail("baseline_b_variants_distinct", "; ".join(problems))
        return False
    ctx.pass_("baseline_b_variants_distinct")
    return True


def run(ctx) -> None:
    data = _load_report(ctx)
    if data is None:
        ctx.surfaced["ok"] = False
        ctx.surfaced["baseline_a_expanded_present"] = False
        ctx.surfaced["baseline_b_full_ablation_present"] = False
        return

    report_ok = data.get("ok") is True
    if not report_ok:
        ctx.fail("report_ok_true", f"reports/sfe_null_baselines_4pc.json ok={data.get('ok')!r} != true")
    else:
        ctx.pass_("report_ok_true")

    ir_ok = _check_ir_sha(ctx, data)
    ckpt_ok = _check_checkpoint_sha(ctx, data)
    totals_ok = _check_population_totals(ctx, data)
    baseline_a_ok = _check_baseline_a(ctx, data)
    baseline_b_ok = _check_baseline_b(ctx, data)
    distinct_ok = _check_variants_distinct(ctx, data)

    ctx.surfaced["baseline_a_expanded_present"] = bool(baseline_a_ok and totals_ok)
    ctx.surfaced["baseline_b_full_ablation_present"] = bool(baseline_b_ok and distinct_ok and totals_ok)
    ctx.surfaced["ok"] = bool(
        report_ok and ir_ok and ckpt_ok and totals_ok and baseline_a_ok and baseline_b_ok and distinct_ok
    )
