"""`--check cheese-gate-hardening` acceptance oracle (chk-321).

Dynamically dispatched by `scripts/gate.sh` (it is not a built-in target):
proves the gate's own hardening actually holds, using only the `ctx`
primitives `gate.sh` hands every dispatched module -- never a second,
independently-drifting re-implementation of `check_hyp_model`/
`check_recurrent_sae`/`check_lean_source_clean` themselves.

Three properties, surfaced as `dynamic_dispatch_ok`, `checkpoint_sha_verified`,
`lean_axioms_stripped_ok`:

1. Dynamic dispatch itself: this module only runs because `cheese-gate-
   hardening` was not a built-in target and `gate.sh`'s fallback imported
   `scripts/gate_checks/cheese_gate_hardening.py` by file path and called
   `run(ctx)`. Verified by confirming every attribute the `ctx` contract
   (`scripts/gate_checks/CLAUDE.md`) promises is actually present.
2. On-disk checkpoint SHA-256 verification: the real repo's
   `reports/train_4pc.json` `checkpoint_sha256` must match the real on-disk
   `ml/train_4pc_checkpoint.npz` (no false negative), and a fixture whose
   `ml/train_4pc_checkpoint.npz` bytes are tampered while the recorded
   `checkpoint_sha256` is left alone must be rejected (no false accept) --
   proving the SHA-256 is recomputed from disk, never read back out of the
   same report that is supposedly being verified.
3. Lean axiom-surface stripping: a fixture whose only `#print axioms`
   occurrence is inside a `--` comment must be rejected by
   `check_lean_source_clean`'s `require_print_axioms` gate, proving the
   search runs against comment-stripped source, never raw text.
"""

from __future__ import annotations

import hashlib
import json

REQUIRED_CTX_ATTRS = (
    "root", "checks", "surfaced", "fail", "pass_",
    "require_files", "require_json_keys", "run_lake_build",
    "current_ir_sha256", "check_lean_source_clean", "run_against_fixture",
)


def _check_dynamic_dispatch(ctx) -> bool:
    missing = [a for a in REQUIRED_CTX_ATTRS if not hasattr(ctx, a)]
    if missing:
        ctx.fail("cheese_dynamic_dispatch", f"ctx missing contracted attributes: {missing}")
        return False
    not_callable = [a for a in REQUIRED_CTX_ATTRS[3:] if not callable(getattr(ctx, a))]
    if not_callable:
        ctx.fail("cheese_dynamic_dispatch", f"ctx attributes not callable: {not_callable}")
        return False
    ctx.pass_(
        "cheese_dynamic_dispatch",
        "run(ctx) invoked via scripts/gate.sh dynamic import of "
        "scripts/gate_checks/cheese_gate_hardening.py; all contracted ctx attributes present",
    )
    return True


def _checkpoint_sha_check_fn(ctx):
    """Standalone on-disk SHA-256 verification, run both against the real
    repo and against a tampered fixture via `ctx.run_against_fixture` --
    never calling back into `check_hyp_model`/`check_recurrent_sae` (not
    part of the ctx contract)."""

    def check_fn(root):
        train_path = root / "reports" / "train_4pc.json"
        checkpoint_path = root / "ml" / "train_4pc_checkpoint.npz"
        if not train_path.exists() or not checkpoint_path.exists():
            ctx.fail("cheese_checkpoint_sha", "missing reports/train_4pc.json or ml/train_4pc_checkpoint.npz")
            return
        try:
            expected = json.loads(train_path.read_text(encoding="utf-8")).get("checkpoint_sha256")
        except Exception as e:
            ctx.fail("cheese_checkpoint_sha", f"invalid JSON in reports/train_4pc.json: {e}")
            return
        actual = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        if isinstance(expected, str) and actual == expected:
            ctx.pass_("cheese_checkpoint_sha", f"on-disk sha256 matches recorded checkpoint_sha256 ({expected})")
        else:
            ctx.fail("cheese_checkpoint_sha", f"checkpoint_sha256={expected!r} != on-disk sha256 {actual!r}")

    return check_fn


def _build_tampered_checkpoint_fixture(ctx):
    def build_fixture(tmp):
        real_train = (ctx.root / "reports" / "train_4pc.json").read_text(encoding="utf-8")
        (tmp / "reports").mkdir(parents=True, exist_ok=True)
        (tmp / "reports" / "train_4pc.json").write_text(real_train, encoding="utf-8")
        (tmp / "ml").mkdir(parents=True, exist_ok=True)
        # Same recorded checkpoint_sha256, deliberately different on-disk bytes.
        (tmp / "ml" / "train_4pc_checkpoint.npz").write_bytes(b"tampered-checkpoint-bytes-chk-321")

    return build_fixture


def _check_checkpoint_sha_hardening(ctx) -> bool:
    check_fn = _checkpoint_sha_check_fn(ctx)

    check_fn(ctx.root)
    real_state_ok = bool(ctx.checks.get("cheese_checkpoint_sha", {}).get("ok"))

    ctx.run_against_fixture(
        "cheese_checkpoint_sha_tamper",
        _build_tampered_checkpoint_fixture(ctx),
        check_fn,
    )
    tamper_rejected = bool(ctx.checks.get("gate_selfcheck_cheese_checkpoint_sha_tamper", {}).get("ok"))

    verified = real_state_ok and tamper_rejected
    if verified:
        ctx.pass_(
            "cheese_checkpoint_sha_hardening",
            "real on-disk checkpoint matches recorded sha256, tampered checkpoint correctly rejected",
        )
    else:
        ctx.fail(
            "cheese_checkpoint_sha_hardening",
            f"real_state_ok={real_state_ok} tamper_rejected={tamper_rejected}",
        )
    return verified


def _build_commented_axioms_fixture():
    def build_fixture(tmp):
        (tmp / "fixture.lean").write_text(
            "-- #print axioms Foo\n"
            "theorem bar : True := trivial\n",
            encoding="utf-8",
        )

    return build_fixture


def _check_lean_axioms_stripped(ctx) -> bool:
    ctx.run_against_fixture(
        "cheese_lean_axioms_commented",
        _build_commented_axioms_fixture(),
        lambda root: ctx.check_lean_source_clean("cheese_axioms_fixture", ["fixture.lean"], root=root),
    )
    rejected = bool(ctx.checks.get("gate_selfcheck_cheese_lean_axioms_commented", {}).get("ok"))
    if rejected:
        ctx.pass_(
            "cheese_lean_axioms_stripped",
            "a `#print axioms` occurrence only inside a `--` comment is correctly rejected "
            "(require_print_axioms searches comment-stripped source, never raw text)",
        )
    else:
        ctx.fail(
            "cheese_lean_axioms_stripped",
            "check_lean_source_clean accepted a `#print axioms` directive that only appears inside a comment",
        )
    return rejected


def run(ctx) -> None:
    dynamic_dispatch_ok = _check_dynamic_dispatch(ctx)
    ctx.surfaced["dynamic_dispatch_ok"] = dynamic_dispatch_ok
    if not dynamic_dispatch_ok:
        return

    checkpoint_sha_verified = _check_checkpoint_sha_hardening(ctx)
    ctx.surfaced["checkpoint_sha_verified"] = checkpoint_sha_verified

    lean_axioms_stripped_ok = _check_lean_axioms_stripped(ctx)
    ctx.surfaced["lean_axioms_stripped_ok"] = lean_axioms_stripped_ok
