"""`--check cheese-lean-compiled` acceptance oracle (chk-716).

Dynamically dispatched by `scripts/gate.sh` (not a built-in target): proves
the hybrid-proof -> lrat-certificate -> alternating-closure chain's Lean side
actually *compiles* -- not merely parses as source text -- and that the
theorem files the certificate is built from carry a clean *runtime* axiom
surface.

Uses the `ctx.run_lake_build` primitive `gate.sh` hands every dispatched
module for `lake build`, per `scripts/gate_checks/CLAUDE.md`. The runtime
`lake env lean` axiom-print inspection below has no existing `ctx`
primitive: `ctx.check_lean_source_clean` only bans source-level tokens and
checks that a `#print axioms` directive is *present* in the source text, it
never actually runs `lean` to inspect what that directive prints. This
module therefore owns that one piece of logic directly rather than
reimplementing `run_lake_build`/`fail`/`pass_` themselves.
"""

from __future__ import annotations

import re
import subprocess

# Plain `lean_lib`/`lean_exe` targets (see lean/lakefile.lean): a bare
# `lake build <target>` compiles every submodule lake already knows belongs
# to it.
LEAN_LIB_TARGETS = ("CheckersCore", "GenericSFE", "CheckersSynth")
LEAN_EXE_TARGET = "synth_cli"

# Proof modules within the `CheckersProofs` library that the certificate
# pipeline depends on directly; each is independently reachable as a lake
# build target without building the whole library.
LEAN_PROOF_MODULE_TARGETS = (
    "CheckersProofs.Slice4pc",
    "CheckersProofs.Full4pcCore",
    "CheckersProofs.SingleRoot10",
)

# Files whose *runtime* `#print axioms` output is inspected (not merely
# grepped as source text) -- the hybrid-proof entrypoints the
# lrat-certificate -> alternating-closure obligation is certified through.
AXIOM_AUDIT_FILES = (
    "CheckersCore/Theorems.lean",
    "CheckersProofs/Slice4pc.lean",
    "CheckersProofs/Full4pcCore.lean",
    "CheckersProofs/SingleRoot10.lean",
)

BANNED_AXIOM_TOKENS = ("sorryAx", "Lean.ofReduceBool", "native_decide")
NATIVE_DECIDE_SOURCE_RE = re.compile(r"\bnative_decide\b")
SORRY_SOURCE_RE = re.compile(r"\bsorry\b")


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    return re.sub(r"--.*", "", text)


def _run_self_test(ctx) -> bool:
    name = f"lean_build_{LEAN_EXE_TARGET}_self_test"
    proc = subprocess.run(
        ["lake", "exe", LEAN_EXE_TARGET, "--self-test"],
        cwd=ctx.root / "lean",
        capture_output=True,
        text=True,
    )
    out = (proc.stdout + proc.stderr).strip()
    if proc.returncode != 0 or "self-test ok" not in out:
        ctx.fail(name, out[-800:])
        return False
    ctx.pass_(name, out)
    return True


def _audit_axioms(ctx, rel_path: str) -> bool:
    """Runs `lake env lean <rel_path>` and inspects the real `#print axioms`
    stdout for banned tokens -- never trusts source text alone (a comment
    claiming cleanliness proves nothing about what Lean actually checked)."""
    name = f"lean_axioms_runtime::{rel_path}"
    source_path = ctx.root / "lean" / rel_path
    if not source_path.exists():
        ctx.fail(name, f"missing {rel_path}")
        return False

    source = _strip_lean_comments(source_path.read_text(encoding="utf-8"))
    if SORRY_SOURCE_RE.search(source):
        ctx.fail(name, f"{rel_path}: sorry found in source")
        return False
    if NATIVE_DECIDE_SOURCE_RE.search(source):
        ctx.fail(name, f"{rel_path}: native_decide found in source")
        return False

    proc = subprocess.run(
        ["lake", "env", "lean", rel_path],
        cwd=ctx.root / "lean",
        capture_output=True,
        text=True,
    )
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        ctx.fail(name, out[-800:])
        return False
    if "depends on axioms" not in out:
        ctx.fail(name, f"{rel_path}: no `#print axioms` output observed")
        return False
    hit = next((tok for tok in BANNED_AXIOM_TOKENS if tok in out), None)
    if hit is not None:
        ctx.fail(name, f"{rel_path}: banned axiom token {hit!r} in #print axioms output")
        return False
    ctx.pass_(name, out.strip()[-400:])
    return True


def run(ctx) -> None:
    build_oks = [ctx.run_lake_build(f"lean_build_{t}", module=t) for t in LEAN_LIB_TARGETS]
    build_oks.append(ctx.run_lake_build(f"lean_build_{LEAN_EXE_TARGET}", module=LEAN_EXE_TARGET))
    build_oks.append(_run_self_test(ctx))
    build_oks += [ctx.run_lake_build(f"lean_build_{t}", module=t) for t in LEAN_PROOF_MODULE_TARGETS]

    axiom_oks = [_audit_axioms(ctx, p) for p in AXIOM_AUDIT_FILES]

    ctx.surfaced["all_lean_modules_compiled"] = all(build_oks)
    ctx.surfaced["all_axioms_clean"] = all(axiom_oks)
