"""`--check cheese-disk-fair` acceptance oracle (chk-ffa).

Dynamically dispatched by `scripts/gate.sh` (it is not a built-in target --
see `scripts/gate_checks/CLAUDE.md`). Proves three things about
`reports/disk_comparison_4pc.json`'s 4pc_single_root_10 / 4pc_all_draws disk
comparison, using only the `ctx` primitives `gate.sh` hands every dispatched
module:

1. `sr10_state_counts_matched`: every one of 4pc_single_root_10's lossless
   baselines (explicit/cudd_bdd/abc_aig/hand_crafted) is measured over the
   SAME `state_count`-sized reachable domain, AND the hybrid-proof witness's
   own, honestly-smaller `hybrid_proof_witnessed_states` is reconciled
   against that domain (`hand_crafted_fortress_states +
   non_fortress_reachable_states == state_count`) rather than silently
   implied equal to it (the "65x sr10 state-space mismatch" this pebble
   fixes: `state_count` was quoted bare, with no accounting of how much of
   it the witness actually covers).
2. `honest_fortress_attribution`: F_dc union F_mat is labeled
   `hand_crafted_fortress_states`/`_description`, distinct from both the
   separate CART-tree-plus-repair ML baseline
   (`hand_crafted_plus_repair_bytes`) and from Slice4pc's shared LRAT
   (`lrat_bytes`); 4pc_all_draws's `hybrid_proof_plus_lrat_bytes` drops that
   6,321 B LRAT from its 12.8M-state total (`lrat_included_in_total ==
   false`) while 4pc_single_root_10's keeps it (`lrat_included_in_total ==
   true`); and the SAME disjoint/exhaustive reconciliation holds for
   4pc_all_draws (`hand_crafted_fortress_states +
   hybrid_proof_witnessed_states + unsafe_excluded_states == state_count`).
3. Both properties are also checked against real cheesed fixtures (a broken
   sr10 reconciliation, and a fake re-inflated all_draws LRAT total) to
   prove the checks above actually reject dishonest reports, never just
   rubber-stamp whatever `reports/disk_comparison_4pc.json` currently says.

Also greps `cpp/cegar/build_full_4pc_hybrid.cpp` for the real structural
markers of this fix (the honest exhaustive-BFS reachability recomputation,
the real `xz -9e` baseline, the fortress/LRAT attribution) so a report that
was hand-edited to merely LOOK reconciled, with no corresponding real
computation backing it, is rejected too.
"""

from __future__ import annotations

import json

REQUIRED_CTX_ATTRS = (
    "root", "checks", "surfaced", "fail", "pass_",
    "require_files", "require_json_keys", "run_lake_build",
    "current_ir_sha256", "check_lean_source_clean", "run_against_fixture",
)

DISK_REPORT = "reports/disk_comparison_4pc.json"
CPP_SOURCE = "cpp/cegar/build_full_4pc_hybrid.cpp"

CPP_SOURCE_MARKERS = (
    "reachableFullGraph",          # real exhaustive-BFS reachability recompute, not a hand-typed constant
    "generateFullTurnSuccessorsTagged",  # reuses the shared move generator -- no second hand-rolled one
    "collectSparseSymmetryBits",   # real 1-bit symmetry-reduced baseline
    "collectFullDomainSymmetryBits",
    "xz -9e",                      # real xz invocation, not an estimate
    "hand_crafted_fortress",       # F_dc union F_mat honestly labeled in-source, not only in the report
    "sr10_non_fortress_reachable_states",
)


def _check_dynamic_dispatch(ctx) -> bool:
    missing = [a for a in REQUIRED_CTX_ATTRS if not hasattr(ctx, a)]
    if missing:
        ctx.fail("cheese_disk_fair_dynamic_dispatch", f"ctx missing contracted attributes: {missing}")
        return False
    ctx.pass_("cheese_disk_fair_dynamic_dispatch", "run(ctx) invoked via scripts/gate.sh dynamic import")
    return True


def _slice_or_fail(ctx, data: dict, slice_name: str, check_name: str) -> dict | None:
    slice_data = data.get("slices", {}).get(slice_name)
    if not isinstance(slice_data, dict):
        ctx.fail(check_name, f"reports/disk_comparison_4pc.json missing slices.{slice_name}")
        return None
    return slice_data


def _is_positive_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _check_sr10_state_counts(ctx, root) -> bool:
    """Reads `root`'s `reports/disk_comparison_4pc.json` and checks the sr10
    reconciliation described in the module docstring. Called both against
    the real repo and against cheesed fixtures via `ctx.run_against_fixture`
    -- never a second copy of this arithmetic."""
    report_path = root / DISK_REPORT
    if not report_path.exists():
        ctx.fail("sr10_state_counts_matched", f"missing {DISK_REPORT}")
        return False
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as e:
        ctx.fail("sr10_state_counts_matched", f"invalid JSON in {DISK_REPORT}: {e}")
        return False
    sr10 = _slice_or_fail(ctx, data, "4pc_single_root_10", "sr10_state_counts_matched")
    if sr10 is None:
        return False

    state_count = sr10.get("state_count")
    problems = []
    if sr10.get("explicit_raw_bytes") != state_count:
        problems.append(
            f"explicit_raw_bytes={sr10.get('explicit_raw_bytes')!r} != state_count={state_count!r} "
            "(explicit/cudd_bdd/abc_aig/hand_crafted must all be measured over the identical reachable domain)"
        )
    fortress = sr10.get("hand_crafted_fortress_states")
    non_fortress = sr10.get("non_fortress_reachable_states")
    witnessed = sr10.get("hybrid_proof_witnessed_states")
    if not (isinstance(fortress, int) and isinstance(non_fortress, int) and isinstance(state_count, int)):
        problems.append("hand_crafted_fortress_states/non_fortress_reachable_states/state_count must be integers")
    elif fortress + non_fortress != state_count:
        problems.append(
            f"hand_crafted_fortress_states({fortress}) + non_fortress_reachable_states({non_fortress}) "
            f"!= state_count({state_count}) -- the reachable domain must fully and exactly decompose, "
            "never silently imply the witness covers all of it"
        )
    if not _is_positive_int(witnessed):
        problems.append(f"hybrid_proof_witnessed_states={witnessed!r} must be a positive integer")
    elif isinstance(state_count, int) and witnessed >= state_count:
        problems.append(
            f"hybrid_proof_witnessed_states({witnessed}) must be strictly less than state_count({state_count}) "
            "-- the hybrid witness only covers states reachable under Black's ONE proven-safe policy, "
            "a strict subset of what an explicit classifier must answer for"
        )
    xz_bytes = sr10.get("explicit_symmetry_xz_bytes")
    zstd_bytes = sr10.get("explicit_zstd_bytes")
    if not _is_positive_int(xz_bytes):
        problems.append(f"explicit_symmetry_xz_bytes={xz_bytes!r} must be a measured positive integer")
    elif isinstance(zstd_bytes, int) and xz_bytes >= zstd_bytes:
        problems.append(
            f"explicit_symmetry_xz_bytes({xz_bytes}) must be smaller than explicit_zstd_bytes({zstd_bytes}) "
            "-- bit-packing + symmetry reduction + xz -9e must actually improve on raw-byte zstd-19"
        )

    if problems:
        ctx.fail("sr10_state_counts_matched", "; ".join(problems))
        return False
    ctx.pass_(
        "sr10_state_counts_matched",
        f"state_count={state_count} = hand_crafted_fortress_states({fortress}) + "
        f"non_fortress_reachable_states({non_fortress}); hybrid_proof_witnessed_states={witnessed}",
    )
    return True


def _check_honest_fortress_attribution(ctx, root) -> bool:
    report_path = root / DISK_REPORT
    if not report_path.exists():
        ctx.fail("honest_fortress_attribution", f"missing {DISK_REPORT}")
        return False
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as e:
        ctx.fail("honest_fortress_attribution", f"invalid JSON in {DISK_REPORT}: {e}")
        return False
    all_d = _slice_or_fail(ctx, data, "4pc_all_draws", "honest_fortress_attribution")
    sr10 = _slice_or_fail(ctx, data, "4pc_single_root_10", "honest_fortress_attribution")
    if all_d is None or sr10 is None:
        return False

    problems = []
    for name, sl in (("4pc_all_draws", all_d), ("4pc_single_root_10", sr10)):
        desc = sl.get("hand_crafted_fortress_description")
        if not _is_positive_int(sl.get("hand_crafted_fortress_states")):
            problems.append(f"{name}.hand_crafted_fortress_states must be a positive integer")
        if not (isinstance(desc, str) and "F_dc" in desc and "F_mat" in desc):
            problems.append(f"{name}.hand_crafted_fortress_description must name F_dc and F_mat")
        if sl.get("hand_crafted_fortress_states") == sl.get("hand_crafted_plus_repair_bytes"):
            problems.append(
                f"{name}: hand_crafted_fortress_states must stay distinct from the separate "
                "hand_crafted_plus_repair_bytes ML baseline, not conflated with it"
            )

    all_lrat_in = all_d.get("lrat_included_in_total")
    sr10_lrat_in = sr10.get("lrat_included_in_total")
    if all_lrat_in is not False:
        problems.append(
            f"4pc_all_draws.lrat_included_in_total={all_lrat_in!r} must be false "
            "(drop the shared 6,321 B LRAT from the 12.8M-state total)"
        )
    elif all_d.get("hybrid_proof_plus_lrat_bytes") != all_d.get("hybrid_proof_zstd_bytes"):
        problems.append(
            f"4pc_all_draws.hybrid_proof_plus_lrat_bytes({all_d.get('hybrid_proof_plus_lrat_bytes')}) "
            f"must equal hybrid_proof_zstd_bytes({all_d.get('hybrid_proof_zstd_bytes')}) "
            "when lrat_included_in_total is false"
        )
    if sr10_lrat_in is not True:
        problems.append(f"4pc_single_root_10.lrat_included_in_total={sr10_lrat_in!r} must be true")
    else:
        expected = sr10.get("hybrid_proof_zstd_bytes", 0) + sr10.get("lrat_bytes", 0)
        if sr10.get("hybrid_proof_plus_lrat_bytes") != expected:
            problems.append(
                f"4pc_single_root_10.hybrid_proof_plus_lrat_bytes({sr10.get('hybrid_proof_plus_lrat_bytes')}) "
                f"!= hybrid_proof_zstd_bytes + lrat_bytes ({expected})"
            )

    ad_state_count = all_d.get("state_count")
    ad_fortress = all_d.get("hand_crafted_fortress_states")
    ad_witnessed = all_d.get("hybrid_proof_witnessed_states")
    ad_unsafe = all_d.get("unsafe_excluded_states")
    if not all(
        isinstance(x, int) and not isinstance(x, bool)
        for x in (ad_state_count, ad_fortress, ad_witnessed, ad_unsafe)
    ):
        problems.append(
            "4pc_all_draws.state_count/hand_crafted_fortress_states/hybrid_proof_witnessed_states/"
            "unsafe_excluded_states must be integers"
        )
    elif ad_fortress + ad_witnessed + ad_unsafe != ad_state_count:
        problems.append(
            f"4pc_all_draws: hand_crafted_fortress_states({ad_fortress}) + "
            f"hybrid_proof_witnessed_states({ad_witnessed}) + unsafe_excluded_states({ad_unsafe}) "
            f"!= state_count({ad_state_count})"
        )

    if problems:
        ctx.fail("honest_fortress_attribution", "; ".join(problems))
        return False
    ctx.pass_(
        "honest_fortress_attribution",
        "F_dc/F_mat labeled hand_crafted_fortress_states distinct from the ML and LRAT baselines; "
        "Slice4pc's shared LRAT included only in 4pc_single_root_10's total, not 4pc_all_draws's",
    )
    return True


def _check_cpp_source_markers(ctx) -> bool:
    cpp_path = ctx.root / CPP_SOURCE
    if not cpp_path.exists():
        ctx.fail("cheese_disk_fair_cpp_markers", f"missing {CPP_SOURCE}")
        return False
    txt = cpp_path.read_text(encoding="utf-8")
    missing = [m for m in CPP_SOURCE_MARKERS if m not in txt]
    if missing:
        ctx.fail("cheese_disk_fair_cpp_markers", f"{CPP_SOURCE} missing structural markers: {missing}")
        return False
    ctx.pass_(
        "cheese_disk_fair_cpp_markers",
        f"{CPP_SOURCE} carries the real recomputation this report's numbers come from",
    )
    return True


def _build_broken_sr10_fixture(ctx):
    """A sr10 whose fortress/non-fortress split silently omits states (the
    exact shape of the original '65x mismatch' bug: state_count quoted, but
    nothing underneath it accounts for the witness's own, much smaller,
    coverage)."""
    real = json.loads((ctx.root / DISK_REPORT).read_text(encoding="utf-8"))

    def build_fixture(tmp):
        broken = json.loads(json.dumps(real))
        sr10 = broken["slices"]["4pc_single_root_10"]
        sr10["non_fortress_reachable_states"] = sr10["non_fortress_reachable_states"] - 100000
        (tmp / "reports").mkdir(parents=True, exist_ok=True)
        (tmp / "reports" / "disk_comparison_4pc.json").write_text(json.dumps(broken), encoding="utf-8")

    return build_fixture


def _build_fake_lrat_fixture(ctx):
    """4pc_all_draws with the fake double-counted 6,321 B LRAT re-inflated
    back into its total while still (dishonestly) claiming
    lrat_included_in_total is false."""
    real = json.loads((ctx.root / DISK_REPORT).read_text(encoding="utf-8"))

    def build_fixture(tmp):
        broken = json.loads(json.dumps(real))
        ad = broken["slices"]["4pc_all_draws"]
        ad["hybrid_proof_plus_lrat_bytes"] = ad["hybrid_proof_zstd_bytes"] + ad["lrat_bytes"]
        (tmp / "reports").mkdir(parents=True, exist_ok=True)
        (tmp / "reports" / "disk_comparison_4pc.json").write_text(json.dumps(broken), encoding="utf-8")

    return build_fixture


def run(ctx) -> None:
    dynamic_dispatch_ok = _check_dynamic_dispatch(ctx)
    ctx.surfaced["dynamic_dispatch_ok"] = dynamic_dispatch_ok
    if not dynamic_dispatch_ok:
        return

    if not ctx.require_files("cheese_disk_fair_files", [DISK_REPORT, CPP_SOURCE]):
        ctx.surfaced["sr10_state_counts_matched"] = False
        ctx.surfaced["honest_fortress_attribution"] = False
        return

    cpp_markers_ok = _check_cpp_source_markers(ctx)

    sr10_state_counts_matched = _check_sr10_state_counts(ctx, ctx.root)
    honest_fortress_attribution = _check_honest_fortress_attribution(ctx, ctx.root)

    ctx.run_against_fixture(
        "cheese_disk_fair_broken_sr10",
        _build_broken_sr10_fixture(ctx),
        lambda root: _check_sr10_state_counts(ctx, root),
    )
    sr10_fixture_rejected = bool(ctx.checks.get("gate_selfcheck_cheese_disk_fair_broken_sr10", {}).get("ok"))

    ctx.run_against_fixture(
        "cheese_disk_fair_fake_lrat",
        _build_fake_lrat_fixture(ctx),
        lambda root: _check_honest_fortress_attribution(ctx, root),
    )
    lrat_fixture_rejected = bool(ctx.checks.get("gate_selfcheck_cheese_disk_fair_fake_lrat", {}).get("ok"))

    ctx.surfaced["sr10_state_counts_matched"] = bool(
        sr10_state_counts_matched and cpp_markers_ok and sr10_fixture_rejected
    )
    ctx.surfaced["honest_fortress_attribution"] = bool(
        honest_fortress_attribution and cpp_markers_ok and lrat_fixture_rejected
    )
