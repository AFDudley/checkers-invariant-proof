"""`--check cheese-cegar-midjump` acceptance oracle (chk-554).

Dynamically dispatched by `scripts/gate.sh` (it is not a built-in target, see
`scripts/gate_checks/CLAUDE.md`): proves `cpp/cegar/cegar_close.cpp`'s
`midJump = true` Black-turn continuation genuinely evaluates the candidate's
`PolicyExpr` (the `selectPolicyExpr` evaluator added alongside this check),
never the old hardcoded ascending-direction `firstLegalJump` scan it used to
fall back to -- `hybrid_cegar.py`'s vectorized `select_vec` can only ever
resolve `pi` at a Black full-turn-START board (`tb_dump.bin`'s dense index
has no mid-jump dimension), so every continuation decision inside a
multi-jump chain has to be evaluated inside `cegar_close.cpp` itself.

Two properties, surfaced as `midjump_policy_evaluated` and
`midjump_branching_test_passed`:

1. `midjump_policy_evaluated`: a real compiled-and-run C++ harness
   (`#include`s `cegar_close.cpp` directly, guarded by `CEGAR_CLOSE_NO_MAIN`
   so the real binary's own `main` is untouched) evaluates FOUR distinct
   `PolicyExpr` combinators (`choose`, `firstLegalJump`, `firstLegalMoveFrom`,
   `orElse`) against one hand-built multi-jump `midJump = true` Black
   `CheckersBoardState` with a king pinned at `jumperSq` and a legal jump in
   all four directions, and every one resolves to a REAL move that
   `checkers_is_legal` accepts (respecting the pinned `jumperSq`) -- plus a
   fifth `choose` naming an off-`jumperSq` move is confirmed REJECTED by
   that same legality check, proving `jumperSq` is enforced by the real
   `CheckersBoardState.midJump` rule, never skipped. The static source check
   additionally confirms `closeCandidate`'s midJump Black-turn branch itself
   calls `selectPolicyExpr(*midJumpPolicy, ...)` -- the evaluator is wired
   into the real closure pass, never an orphaned function nobody calls.
2. `midjump_branching_test_passed`: the three move-selecting combinators
   (`choose`, `firstLegalJump`, `firstLegalMoveFrom`) pick THREE MUTUALLY
   DISTINCT legal continuation directions from the same pinned square on the
   same board state (proving the evaluator genuinely branches on policy
   structure, never a constant scan standing in for it), and `orElse`
   wrapping an illegal primary falls back to exactly `firstLegalJump`'s own
   pick (proving the fallback combinator's own semantics, not just that
   SOMETHING differs).
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

_CLOSE_SRC_REL = "cpp/cegar/cegar_close.cpp"

_HARNESS_CPP = r"""
#define CEGAR_CLOSE_NO_MAIN
#include "__CLOSE_SRC__"

int main() {
  // Black KING pinned at jumperSq=9, midJump=true, with a real White man at
  // each of the 4 diagonal mid squares (13, 14, 5, 6) and every landing
  // square (16, 18, 0, 2) empty: all four jump directions are genuinely
  // legal from this one pinned square -- `checkers_is_legal`'s own
  // `m.fromSq != s.jumperSq` rule already excludes every OTHER square, so
  // no separate jumperSq filter is needed anywhere in this harness.
  uint32_t bm = (1u << 9);
  uint32_t wm = (1u << 13) | (1u << 14) | (1u << 5) | (1u << 6);
  uint32_t kg = (1u << 9);
  CheckersBoardState cur{bm, wm, kg, /*whiteTurn=*/false, /*midJump=*/true, /*jumperSq=*/9};

  PolicyExprPtr polA = firstLegalJump();
  PolicyExprPtr polB = choose(CheckersAtomicMove{9, 2, true});
  PolicyExprPtr polC = firstLegalMoveFrom(MaskConst{1u << 9}, 3, true);
  PolicyExprPtr polD = orElse(choose(CheckersAtomicMove{5, 0, true}), firstLegalJump());
  PolicyExprPtr polE = choose(CheckersAtomicMove{5, 0, true});  // off-jumperSq: never legal mid-jump

  CheckersAtomicMove a = selectPolicyExpr(*polA, cur);
  CheckersAtomicMove b = selectPolicyExpr(*polB, cur);
  CheckersAtomicMove c = selectPolicyExpr(*polC, cur);
  CheckersAtomicMove d = selectPolicyExpr(*polD, cur);
  CheckersAtomicMove e = selectPolicyExpr(*polE, cur);

  bool aLegal = checkers_is_legal(cur, a);
  bool bLegal = checkers_is_legal(cur, b);
  bool cLegal = checkers_is_legal(cur, c);
  bool dLegal = checkers_is_legal(cur, d);
  bool eRejected = !checkers_is_legal(cur, e);

  printf(
      "{\"policy_a\": [%u,%u,%d], \"policy_a_legal\": %s, "
      "\"policy_b\": [%u,%u,%d], \"policy_b_legal\": %s, "
      "\"policy_c\": [%u,%u,%d], \"policy_c_legal\": %s, "
      "\"policy_d\": [%u,%u,%d], \"policy_d_legal\": %s, "
      "\"illegal_choose_rejected\": %s}\n",
      (unsigned)a.fromSq, (unsigned)a.dir, (int)a.isJump, aLegal ? "true" : "false",
      (unsigned)b.fromSq, (unsigned)b.dir, (int)b.isJump, bLegal ? "true" : "false",
      (unsigned)c.fromSq, (unsigned)c.dir, (int)c.isJump, cLegal ? "true" : "false",
      (unsigned)d.fromSq, (unsigned)d.dir, (int)d.isJump, dLegal ? "true" : "false",
      eRejected ? "true" : "false");
  return 0;
}
"""


def _strip_cpp_comments(txt: str) -> str:
    """Same two-pass strip `scripts/gate.sh`'s own `_strip_cpp_comments`
    uses -- never a second, independently-drifting comment-stripping
    algorithm (this one just isn't exposed on `GateCtx`)."""
    t = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    t = re.sub(r"//.*", "", t)
    return t


def _check_midjump_wired(ctx) -> bool:
    close_path = ctx.root / _CLOSE_SRC_REL
    if not close_path.exists():
        ctx.fail("cheese_midjump_files", f"missing {_CLOSE_SRC_REL}")
        return False
    stripped = _strip_cpp_comments(close_path.read_text(encoding="utf-8"))
    if not re.search(r"selectPolicyExpr\(\*midJumpPolicy", stripped):
        ctx.fail(
            "cheese_midjump_wired",
            f"{_CLOSE_SRC_REL}'s midJump Black-turn continuation no longer calls "
            "selectPolicyExpr(*midJumpPolicy, ...) in real (non-comment) code -- "
            "the hardcoded ascending-direction bypass must be REPLACED, not "
            "merely supplemented by an unused evaluator",
        )
        return False
    if re.search(r"PolicyExpr always prioritizes", stripped):
        ctx.fail(
            "cheese_midjump_wired",
            f"{_CLOSE_SRC_REL} still carries the old hardcoded-bypass comment/logic",
        )
        return False
    ctx.pass_(
        "cheese_midjump_wired",
        "closeCandidate's midJump Black-turn branch calls "
        "selectPolicyExpr(*midJumpPolicy, ...) in real code",
    )
    return True


def run(ctx) -> None:
    wired_ok = _check_midjump_wired(ctx)
    close_path = ctx.root / _CLOSE_SRC_REL

    with tempfile.TemporaryDirectory(prefix="cheese_cegar_midjump_") as tmp:
        tmp_dir = Path(tmp)
        harness_path = tmp_dir / "harness.cpp"
        harness_path.write_text(
            _HARNESS_CPP.replace("__CLOSE_SRC__", str(close_path)), encoding="utf-8"
        )
        bin_path = tmp_dir / "harness"

        compile_proc = subprocess.run(
            ["g++", "-O2", "-std=c++17", "-x", "c++", "-o", str(bin_path), str(harness_path)],
            capture_output=True, text=True,
        )
        if compile_proc.returncode != 0:
            ctx.fail(
                "cheese_midjump_harness_compile",
                (compile_proc.stdout + compile_proc.stderr)[-2000:],
            )
            ctx.surfaced["midjump_policy_evaluated"] = False
            ctx.surfaced["midjump_branching_test_passed"] = False
            return
        ctx.pass_(
            "cheese_midjump_harness_compile",
            "compiled a real C++ harness #including cegar_close.cpp directly",
        )

        run_proc = subprocess.run([str(bin_path)], capture_output=True, text=True)
        if run_proc.returncode != 0:
            ctx.fail(
                "cheese_midjump_harness_run",
                (run_proc.stdout + run_proc.stderr)[-2000:],
            )
            ctx.surfaced["midjump_policy_evaluated"] = False
            ctx.surfaced["midjump_branching_test_passed"] = False
            return
        try:
            result = json.loads(run_proc.stdout.strip())
        except Exception as e:  # noqa: BLE001 -- reported verbatim, never swallowed
            ctx.fail(
                "cheese_midjump_harness_run",
                f"harness emitted non-JSON stdout: {run_proc.stdout!r} ({e})",
            )
            ctx.surfaced["midjump_policy_evaluated"] = False
            ctx.surfaced["midjump_branching_test_passed"] = False
            return
        ctx.pass_(
            "cheese_midjump_harness_run",
            "harness ran selectPolicyExpr against a real multi-jump midJump=true Black state",
        )

    all_legal = (
        result.get("policy_a_legal") is True
        and result.get("policy_b_legal") is True
        and result.get("policy_c_legal") is True
        and result.get("policy_d_legal") is True
        and result.get("illegal_choose_rejected") is True
    )
    a = tuple(result.get("policy_a") or [])
    b = tuple(result.get("policy_b") or [])
    c = tuple(result.get("policy_c") or [])
    d = tuple(result.get("policy_d") or [])
    branches_differ = bool(a) and bool(b) and bool(c) and a != b and a != c and b != c
    orelse_fallback_matches_first_legal_jump = bool(a) and d == a

    midjump_policy_evaluated = wired_ok and all_legal
    midjump_branching_test_passed = branches_differ and orelse_fallback_matches_first_legal_jump

    if not midjump_policy_evaluated:
        ctx.fail(
            "cheese_midjump_policy_evaluated",
            f"harness result did not prove genuine jumperSq-respecting PolicyExpr "
            f"evaluation (wired_ok={wired_ok}): {result}",
        )
    else:
        ctx.pass_(
            "cheese_midjump_policy_evaluated",
            "every PolicyExpr combinator resolved a real, jumperSq-legal "
            "continuation and the off-jumperSq choose was correctly rejected",
        )
    if not midjump_branching_test_passed:
        ctx.fail(
            "cheese_midjump_branching",
            f"distinct PolicyExpr policies did not select distinct continuation "
            f"directions (or orElse fallback diverged from firstLegalJump): {result}",
        )
    else:
        ctx.pass_(
            "cheese_midjump_branching",
            f"choose/firstLegalJump/firstLegalMoveFrom picked distinct directions "
            f"{a}, {b}, {c}; orElse fallback matched firstLegalJump {d}",
        )

    ctx.surfaced["midjump_policy_evaluated"] = midjump_policy_evaluated
    ctx.surfaced["midjump_branching_test_passed"] = midjump_branching_test_passed
