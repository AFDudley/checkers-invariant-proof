"""`--check cheese-verify-honest` acceptance oracle (chk-e47).

Dynamically dispatched by `scripts/gate.sh` (it is not a built-in target):
proves the two 4pc Lean closure verifiers (`scripts/verify_sr10_lean.py`,
`scripts/verify_4pc_imbalanced_lean.py`) no longer fake closure verification
with bare Python `assert` statements, and that the `4pc_single_root_10`
witness byte size/SHA-256 these scripts report always covers EXACTLY the
state count they claim to have Lean-verified -- never a different,
separately generated witness artifact.

Three properties, surfaced as `ok` (whole-module gate), `no_python_assert_sham`,
`witness_file_size_consistent`:

1. `no_python_assert_sham`: neither closure verifier contains a bare `assert`
   statement (AST-level, not a text grep -- a `--` comment or a string
   literal containing the word `assert` must not satisfy this). A bare
   `assert` is stripped entirely under `python -O`, turning a real
   closure-violation judge into a silent pass -- exactly the fail-open
   judge `principal.md` forbids. Hardened against a false negative: a
   tampered copy of `verify_sr10_lean.py` that reintroduces one `assert`
   must still be rejected by the same detector.
2. `witness_file_size_consistent`: `verify_sr10_lean.py`'s `write_full_witness`
   is called, for real, on synthetic state lists; the returned byte count
   and SHA-256 are independently recomputed from the file it actually wrote
   on disk and must match exactly, and the state count recoverable from the
   file's own header must equal `len(black_states) + len(white_states)` --
   proving the witness artifact can never silently diverge from the state
   count reported alongside it. This is reinforced by a static check that
   `verify_sr10_lean.py`'s `main()` reports `witness_states` using the same
   `black_states`/`white_states` expression it uses for `total_T_states`,
   and calls `write_full_witness` with those same two bound names -- so the
   reported witness can never be swapped for an unrelated, differently
   sized artifact at the call site.
3. Real Lean proof closure: `lake build` + axiom-surface check (zero
   `sorryAx`, zero `_native.native_decide`) on the actually-committed
   `CheckersProofs.SingleRoot10` and `CheckersProofs.Full4pcCore` modules,
   via the same `ctx.run_lake_build`/`ctx.check_lean_source_clean`
   primitives every other gate check uses -- never a second,
   independently-drifting re-implementation.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import re
import struct
import tempfile
from pathlib import Path

TARGET_SCRIPTS = (
    "scripts/verify_sr10_lean.py",
    "scripts/verify_4pc_imbalanced_lean.py",
)

CORE_LEAN_FILES = (
    "lean/CheckersProofs/SingleRoot10.lean",
    "lean/CheckersProofs/Full4pcCore.lean",
)

CORE_LEAN_MODULES = ("CheckersProofs.SingleRoot10", "CheckersProofs.Full4pcCore")


def _assert_count(source: str) -> int:
    return sum(1 for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Assert))


def _scan_for_bare_asserts(root: Path) -> list[str]:
    offenders = []
    for rel in TARGET_SCRIPTS:
        p = root / rel
        if not p.exists():
            offenders.append(f"missing {rel}")
            continue
        try:
            n = _assert_count(p.read_text(encoding="utf-8"))
        except SyntaxError as e:
            offenders.append(f"{rel}: could not parse ({e}) -- cannot prove zero bare assert")
            continue
        if n:
            offenders.append(f"{rel}: {n} bare assert statement(s)")
    return offenders


def _check_no_python_assert_sham(ctx) -> bool:
    offenders = _scan_for_bare_asserts(ctx.root)
    real_state_ok = not offenders
    if real_state_ok:
        ctx.pass_(
            "cheese_no_assert_real",
            f"zero bare assert statements (AST-level) across {len(TARGET_SCRIPTS)} closure verifiers",
        )
    else:
        ctx.fail("cheese_no_assert_real", "; ".join(offenders))

    def build_tampered(tmp: Path) -> None:
        for rel in TARGET_SCRIPTS:
            src = (ctx.root / rel).read_text(encoding="utf-8")
            dest = tmp / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if rel == TARGET_SCRIPTS[0]:
                dest.write_text(src + "\n\nassert True, 'reintroduced sham assert'\n", encoding="utf-8")
            else:
                dest.write_text(src, encoding="utf-8")

    def check_fn(root: Path) -> None:
        bad = _scan_for_bare_asserts(root)
        if bad:
            ctx.fail("cheese_no_assert_fixture", "; ".join(bad))
        else:
            ctx.pass_("cheese_no_assert_fixture", "ok")

    ctx.run_against_fixture("cheese_no_assert_tamper", build_tampered, check_fn)
    tamper_rejected = bool(ctx.checks.get("gate_selfcheck_cheese_no_assert_tamper", {}).get("ok"))
    if tamper_rejected:
        ctx.pass_("cheese_no_assert_hardening", "a reintroduced bare assert is correctly detected")
    else:
        ctx.fail(
            "cheese_no_assert_hardening",
            "detector failed to reject a fixture with a reintroduced bare assert",
        )

    return real_state_ok and tamper_rejected


def _load_verify_sr10_module(ctx):
    path = ctx.root / "scripts" / "verify_sr10_lean.py"
    spec = importlib.util.spec_from_file_location("cheese_verify_honest_sr10", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_witness_roundtrip(ctx, tmp_path: Path) -> bool:
    """Real behavioral proof: `write_full_witness` never lets its reported
    byte size/SHA-256 diverge from what is actually on disk, nor from the
    state count it was asked to encode."""
    module = _load_verify_sr10_module(ctx)
    black_states = [(1, 2, 3), (4, 5, 6), (7, 8, 9)]
    white_states = [(10, 11, 12)]
    out_path = tmp_path / "witness_roundtrip.bin"
    reported_bytes, reported_sha256 = module.write_full_witness(black_states, white_states, out_path)

    on_disk = out_path.read_bytes()
    actual_bytes = len(on_disk)
    actual_sha256 = hashlib.sha256(on_disk).hexdigest()
    hdr_black, hdr_white = struct.unpack("<QQ", on_disk[:16])

    size_ok = reported_bytes == actual_bytes
    sha_ok = reported_sha256 == actual_sha256
    count_ok = (hdr_black, hdr_white) == (len(black_states), len(white_states))

    if size_ok and sha_ok and count_ok:
        ctx.pass_(
            "cheese_witness_roundtrip",
            f"write_full_witness({len(black_states)}+{len(white_states)} states) reported "
            f"bytes/sha256 exactly match the on-disk file, header state count matches input",
        )
        return True
    ctx.fail(
        "cheese_witness_roundtrip",
        f"size_ok={size_ok} ({reported_bytes} vs {actual_bytes}) sha_ok={sha_ok} "
        f"count_ok={count_ok} (header={ (hdr_black, hdr_white) } vs input={(len(black_states), len(white_states))})",
    )
    return False


def _check_witness_call_site_consistent(ctx) -> bool:
    """Static check that `verify_sr10_lean.py`'s `main()` reports
    `witness_states` using the exact same `black_states`/`white_states`
    expression as `total_T_states`, and calls `write_full_witness` with
    those same two bound names -- so the reported witness can never be
    swapped for a differently sized artifact at the call site."""
    src = (ctx.root / "scripts" / "verify_sr10_lean.py").read_text(encoding="utf-8")
    total_expr = r"len\(black_states\)\s*\+\s*len\(white_states\)"
    problems = []
    if not re.search(r'"total_T_states":\s*' + total_expr, src):
        problems.append("total_T_states is not reported as len(black_states) + len(white_states)")
    if not re.search(r'"witness_states":\s*' + total_expr, src):
        problems.append("witness_states is not reported as len(black_states) + len(white_states)")
    if not re.search(r"write_full_witness\(\s*black_states\s*,\s*white_states\s*,", src):
        problems.append("write_full_witness is not called with (black_states, white_states, ...)")
    if problems:
        ctx.fail("cheese_witness_call_site", "; ".join(problems))
        return False
    ctx.pass_(
        "cheese_witness_call_site",
        "witness_states/total_T_states/write_full_witness all derive from the same "
        "black_states/white_states bound in main()",
    )
    return True


def _check_witness_file_size_consistent(ctx) -> bool:
    with tempfile.TemporaryDirectory(prefix="cheese-verify-honest-witness-") as tmp:
        roundtrip_ok = _check_witness_roundtrip(ctx, Path(tmp))
    call_site_ok = _check_witness_call_site_consistent(ctx)
    return roundtrip_ok and call_site_ok


def _check_real_lean_closure(ctx) -> bool:
    build_ok = all(
        ctx.run_lake_build(f"cheese_lake_build_{m.rsplit('.', 1)[-1]}", m) for m in CORE_LEAN_MODULES
    )
    axioms_ok = ctx.check_lean_source_clean("cheese_core_lean_axioms_clean", list(CORE_LEAN_FILES))
    return build_ok and axioms_ok


def run(ctx) -> None:
    no_python_assert_sham = _check_no_python_assert_sham(ctx)
    ctx.surfaced["no_python_assert_sham"] = no_python_assert_sham

    witness_file_size_consistent = _check_witness_file_size_consistent(ctx)
    ctx.surfaced["witness_file_size_consistent"] = witness_file_size_consistent

    _check_real_lean_closure(ctx)
