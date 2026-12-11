"""`--check cheese-negative-fixtures` acceptance oracle (chk-86e).

Dynamically dispatched by `scripts/gate.sh` (it is not a built-in target):
proves the hardened validators `check_hyp_model`, `check_hyp_cegar`,
`check_hyp_disk`, `check_generic_sfe` (plus the `ctx`-exposed
`check_lean_source_clean`) actually reject corrupted input, using the REAL
check functions -- never a second, independently-drifting re-implementation
of their validation logic.

The `ctx` contract (`scripts/gate_checks/CLAUDE.md`) exposes only a fixed
subset of gate.sh's primitives. `check_hyp_model`/`check_hyp_cegar`/
`check_hyp_disk`/`check_generic_sfe` are not part of that subset, but
`scripts/gate.sh` runs its body as `python3 -` (stdin), so those functions
live as attributes of `sys.modules["__main__"]` inside the same process that
imported and is calling this module. Reaching into that module object reuses
gate.sh's own functions verbatim -- it is not a parallel copy of their logic,
it *is* their logic, invoked through the one name Python already gave the
running gate.sh process.

Five fixtures, each built as an isolated temporary tree that mirrors the
real repository via symlinks (so every file the check reads that is *not*
the deliberately corrupted one is the single real on-disk copy, never a
duplicated snapshot) except for exactly one overridden path:

1. `check_hyp_model` / `ml/train_4pc_checkpoint.npz` tampered (one flipped
   byte, same length so `checkpoint_bytes` still matches on-disk size) ->
   the recorded `checkpoint_sha256` no longer matches on-disk bytes.
2. `check_lean_source_clean` / a Lean file whose only `#print axioms`
   occurrence is inside a `--` comment.
3. `check_hyp_cegar` / `cpp/cegar/cegar_close.cpp` replaced with a file where
   `firstLegalJump` (and the other policy combinators) appear only inside a
   `//` comment.
4. `check_hyp_disk` / `reports/disk_comparison_4pc.json` with one
   `*_bytes` metric zeroed out.
5. `check_generic_sfe` / `reports/distill_4pc.json` with every candidate's
   `grounded_concepts` cleared to `[]`.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _mirror_with_override(tmp_root: Path, real_root: Path, override_rel: str, content: bytes) -> None:
    """Mirrors `real_root` into `tmp_root` as symlinks at every level, except
    along the single `override_rel` path, which is materialized as a real
    file holding `content`. Every sibling file -- including at intermediate
    directory levels -- stays a symlink to the one real repository copy, so
    nothing the check reads outside the deliberate corruption can drift from
    the real source."""
    parts = Path(override_rel).parts

    def walk(tmp_dir: Path, real_dir: Path, remaining: tuple[str, ...]) -> None:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        head, rest = remaining[0], remaining[1:]
        for item in real_dir.iterdir():
            if item.name == head:
                continue
            (tmp_dir / item.name).symlink_to(item, target_is_directory=item.is_dir())
        if rest:
            walk(tmp_dir / head, real_dir / head, rest)
        else:
            (tmp_dir / head).write_bytes(content)

    walk(tmp_root, real_root, parts)


def _build_checkpoint_sha_mismatch(ctx):
    def build_fixture(tmp: Path) -> None:
        real_bytes = (ctx.root / "ml" / "train_4pc_checkpoint.npz").read_bytes()
        tampered = bytearray(real_bytes)
        tampered[0] ^= 0xFF
        _mirror_with_override(tmp, ctx.root, "ml/train_4pc_checkpoint.npz", bytes(tampered))

    return build_fixture


def _build_lean_axioms_commented_fixture():
    def build_fixture(tmp: Path) -> None:
        (tmp / "fixture.lean").write_text(
            "-- #print axioms CheckedTheorem\ntheorem placeholder : True := trivial\n",
            encoding="utf-8",
        )

    return build_fixture


def _build_cegar_combinator_commented(ctx):
    def build_fixture(tmp: Path) -> None:
        content = (
            b"// firstLegalJump firstLegalMoveFrom orElse named only in this comment\n"
            b"void unrelated_stub() {}\n"
        )
        _mirror_with_override(tmp, ctx.root, "cpp/cegar/cegar_close.cpp", content)

    return build_fixture


def _build_disk_zero_bytes(ctx):
    def build_fixture(tmp: Path) -> None:
        import json

        data = json.loads((ctx.root / "reports" / "disk_comparison_4pc.json").read_text(encoding="utf-8"))
        data["slices"]["4pc_all_draws"]["explicit_raw_bytes"] = 0
        _mirror_with_override(
            tmp, ctx.root, "reports/disk_comparison_4pc.json",
            json.dumps(data).encode("utf-8"),
        )

    return build_fixture


def _build_generic_sfe_zero_grounded(ctx):
    def build_fixture(tmp: Path) -> None:
        import json

        data = json.loads((ctx.root / "reports" / "distill_4pc.json").read_text(encoding="utf-8"))
        for candidate in data.get("candidates", []):
            if isinstance(candidate, dict):
                candidate["grounded_concepts"] = []
        _mirror_with_override(
            tmp, ctx.root, "reports/distill_4pc.json",
            json.dumps(data).encode("utf-8"),
        )

    return build_fixture


def run(ctx) -> None:
    gate = sys.modules["__main__"]

    fixtures = [
        ("checkpoint_sha_mismatch", _build_checkpoint_sha_mismatch(ctx), gate.check_hyp_model),
        (
            "lean_axioms_commented",
            _build_lean_axioms_commented_fixture(),
            lambda root: ctx.check_lean_source_clean(
                "cheese_negative_lean_axioms", ["fixture.lean"], root=root,
            ),
        ),
        ("cegar_combinator_commented", _build_cegar_combinator_commented(ctx), gate.check_hyp_cegar),
        ("disk_zero_bytes", _build_disk_zero_bytes(ctx), gate.check_hyp_disk),
        ("generic_sfe_zero_grounded", _build_generic_sfe_zero_grounded(ctx), gate.check_generic_sfe),
    ]

    results: dict[str, bool] = {}
    for label, build_fixture, check_fn in fixtures:
        ctx.run_against_fixture(label, build_fixture, check_fn)
        results[label] = bool(ctx.checks.get(f"gate_selfcheck_{label}", {}).get("ok"))

    all_negative_fixtures_rejected = bool(results) and all(results.values())
    fixture_count_ge_5 = len(results) >= 5

    ctx.surfaced["fixture_results"] = results
    ctx.surfaced["fixture_count"] = len(results)
    ctx.surfaced["fixture_count_ge_5"] = fixture_count_ge_5
    ctx.surfaced["all_negative_fixtures_rejected"] = all_negative_fixtures_rejected

    if all_negative_fixtures_rejected and fixture_count_ge_5:
        ctx.pass_(
            "cheese_negative_fixtures",
            f"{len(results)} negative fixtures all correctly rejected: {sorted(results)}",
        )
    else:
        ctx.fail("cheese_negative_fixtures", f"fixture_results={results}")
