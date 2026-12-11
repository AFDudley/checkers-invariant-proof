#!/usr/bin/env bash
# Commit-boundary executable gate for checkers-invariant-proof (docs/process.md).
# Emits one flat JSON object on stdout and exits non-zero on any failure.
# Usage:
#   bash scripts/gate.sh               # default commit-boundary checks
#   bash scripts/gate.sh --check p01   # per-pebble red-before-green acceptance check (p01..p22, arch-core..arch-cert, hyp-distill, sfe-distill, hyp-cegar, sfe-cegar, hyp-disk, full-4pc-cert, smt-cert, synth-viper, recurrent-sae, generic-sfe, sfe-tablebase-blind)
#   bash scripts/gate.sh --check arch-selfcheck  # proves arch-core..arch-cert reject cheesed fixtures
#   bash scripts/gate.sh --check any-other-target  # dynamic dispatch: imports scripts/gate_checks/any_other_target.py and calls run(ctx) (see scripts/gate_checks/CLAUDE.md)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

TARGET_CHECK=""
if [ "${1:-}" = "--check" ] && [ -n "${2:-}" ]; then
  TARGET_CHECK="$2"
fi

python3 - "$TARGET_CHECK" <<'PYEOF'
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

target = sys.argv[1].lower()
root = Path.cwd()
checks = {}
ok = True
surfaced: dict[str, object] = {}

def fail(name: str, msg: str) -> None:
    global ok
    ok = False
    checks[name] = {"ok": False, "error": msg}

def pass_(name: str, detail: str = "ok") -> None:
    checks[name] = {"ok": True, "detail": detail}

def require_files(name: str, paths: list[str], *, root: Path = root) -> bool:
    missing = [p for p in paths if not (root / p).exists()]
    if missing:
        fail(name, f"missing required files: {', '.join(missing)}")
        return False
    pass_(name, f"{len(paths)} files present")
    return True

def require_regex(name: str, rel_path: str, patterns: list[str], *, root: Path = root) -> bool:
    p = root / rel_path
    if not p.exists():
        fail(name, f"missing {rel_path}")
        return False
    txt = p.read_text(encoding="utf-8")
    missing = [pat for pat in patterns if not re.search(pat, txt, re.M)]
    if missing:
        fail(name, f"{rel_path} missing patterns: {', '.join(missing)}")
        return False
    pass_(name, f"{rel_path} matched {len(patterns)} symbols")
    return True

def run_lake_build(name: str, module: str | None = None, *, root: Path = root) -> bool:
    cmd = ["lake", "build"] + ([module] if module else [])
    proc = subprocess.run(cmd, cwd=root / "lean", capture_output=True, text=True)
    if proc.returncode != 0:
        fail(name, (proc.stdout + proc.stderr)[-800:])
        return False
    pass_(name, " ".join(cmd))
    return True

def current_ir_sha256(root: Path = root) -> str | None:
    h = root / "cpp" / "generated" / "checkers_ir.sha256"
    c = root / "cpp" / "generated" / "checkers_ir.cuh"
    if not (h.exists() and c.exists()):
        return None
    actual = hashlib.sha256(c.read_bytes()).hexdigest()
    expected = h.read_text(encoding="utf-8").strip().split()[0]
    return actual if actual == expected else None

def require_json_keys(name: str, rel_path: str, keys: list[str], *, require_ir_sha: bool = False, min_int: dict[str, int] | None = None, exact_int: dict[str, int] | None = None, root: Path = root) -> bool:
    p = root / rel_path
    if not p.exists():
        fail(name, f"missing {rel_path}")
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        fail(name, f"invalid JSON in {rel_path}: {e}")
        return False
    missing = [k for k in keys if k not in data]
    if missing:
        fail(name, f"{rel_path} missing keys: {', '.join(missing)}")
        return False
    if require_ir_sha:
        ir_sha = current_ir_sha256(root)
        if not ir_sha:
            fail(name, f"{rel_path} requires verified cpp/generated/checkers_ir.cuh + .sha256 (P05)")
            return False
        if data.get("ir_sha256") != ir_sha:
            fail(name, f"{rel_path} ir_sha256={data.get('ir_sha256')!r} != generated {ir_sha!r}")
            return False
    if min_int:
        for k, floor in min_int.items():
            val = data.get(k)
            if not isinstance(val, (int, float)) or val < floor:
                fail(name, f"{rel_path} {k}={val!r} < required minimum {floor}")
                return False
    if exact_int:
        for k, exp in exact_int.items():
            val = data.get(k)
            if val != exp:
                fail(name, f"{rel_path} {k}={val!r} != required {exp}")
                return False
    pass_(name, f"{rel_path} validated")
    return True

# --- Stratum 5/6 hardened per-pebble validators (p08-p12) -------------------
MOVE_GEN_FN_RE = re.compile(r"^\s*def\s+(_stepTarget|_jumpTarget|_applyJump|_applyQuiet)\s*\(", re.M)

def find_duplicate_move_generators(paths: list[str], *, root: Path) -> list[str]:
    """Hand-written move-generator functions duplicating cpp/generated/'s
    canonical codegen output, found in files outside cpp/generated/."""
    hits = []
    for rel in paths:
        p = root / rel
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        hits.extend(f"{rel}:{m.group(1)}" for m in MOVE_GEN_FN_RE.finditer(txt))
    return hits

def check_p08(root: Path) -> None:
    if not require_files("p08_baselines_4pc", ["baselines/run_baselines.py", "reports/baselines_4pc.json"], root=root):
        return
    dup = find_duplicate_move_generators(["baselines/run_baselines.py"], root=root)
    if dup:
        fail("p08_no_duplicate_move_gen", f"hand-written move generator(s) duplicating cpp/generated/: {', '.join(dup)}")
        return
    pass_("p08_no_duplicate_move_gen")
    if not require_json_keys(
        "p08_baselines_json", "reports/baselines_4pc.json",
        ["tb_dump_sha256", "explicit", "cudd_bdd", "abc_aig", "hand_crafted", "ir_sha256"],
        require_ir_sha=True, root=root,
    ):
        return
    data = json.loads((root / "reports/baselines_4pc.json").read_text(encoding="utf-8"))
    tablebase_bytes = data.get("explicit", {}).get("all_draws", {}).get("tablebase_bytes")
    zstd_bytes = data.get("explicit", {}).get("all_draws", {}).get("zstd_compressed_bytes")
    bdd_nodes = data.get("cudd_bdd", {}).get("all_draws", {}).get("bdd_node_count")
    bdd_tool = data.get("cudd_bdd", {}).get("bdd_tool")
    aig_gates = data.get("abc_aig", {}).get("all_draws", {}).get("aig_gate_count")
    cec_verified = data.get("abc_aig", {}).get("cec_verified")
    train_samples = data.get("hand_crafted", {}).get("all_draws", {}).get("train_samples")
    surfaced.update({
        "zstd_compressed_bytes": zstd_bytes,
        "bdd_node_count": bdd_nodes,
        "aig_gate_count": aig_gates,
        "cec_verified": cec_verified,
        "bdd_tool": bdd_tool,
    })
    problems = []
    tb_num = tablebase_bytes if isinstance(tablebase_bytes, (int, float)) else None
    if tb_num is None:
        problems.append("missing explicit.all_draws.tablebase_bytes")
    if not isinstance(zstd_bytes, (int, float)) or zstd_bytes <= 10000:
        problems.append(f"zstd_compressed_bytes={zstd_bytes!r} <= 10000")
    if tb_num is None or not isinstance(bdd_nodes, (int, float)) or not (bdd_nodes < tb_num):
        problems.append(f"cudd_bdd.all_draws.bdd_node_count={bdd_nodes!r} not < tablebase_bytes={tablebase_bytes!r}")
    if bdd_tool != "dd.cudd":
        problems.append(f"cudd_bdd.bdd_tool={bdd_tool!r} != 'dd.cudd'")
    if tb_num is None or not isinstance(aig_gates, (int, float)) or not (aig_gates < tb_num):
        problems.append(f"abc_aig.all_draws.aig_gate_count={aig_gates!r} not < tablebase_bytes={tablebase_bytes!r}")
    if cec_verified is not True:
        problems.append(f"abc_aig.cec_verified={cec_verified!r} != true")
    if not isinstance(train_samples, (int, float)) or train_samples < 100000:
        problems.append(f"hand_crafted.all_draws.train_samples={train_samples!r} < 100000")
    if problems:
        fail("p08_baselines_hardened", "; ".join(problems))
        return
    pass_("p08_baselines_hardened")

def check_p09(root: Path) -> None:
    if not require_files("p09_resnet_sae", ["ml/train_az_sae.py", "reports/train_4pc.json"], root=root):
        return
    if not require_json_keys(
        "p09_train_json", "reports/train_4pc.json",
        ["val_wld_accuracy", "sae_l0", "checkpoint_sha256", "dataset_source", "num_train_states",
         "class_counts", "param_l2_delta", "sae_reconstruction_mse_delta", "ir_sha256"],
        require_ir_sha=True, root=root,
    ):
        return
    data = json.loads((root / "reports/train_4pc.json").read_text(encoding="utf-8"))
    dataset_source = data.get("dataset_source")
    num_train_states = data.get("num_train_states")
    param_l2_delta = data.get("param_l2_delta")
    sae_mse_delta = data.get("sae_reconstruction_mse_delta")
    surfaced.update({
        "dataset_source": dataset_source,
        "num_train_states": num_train_states,
        "param_l2_delta": param_l2_delta,
        "sae_reconstruction_mse_delta": sae_mse_delta,
    })
    problems = []
    if dataset_source != "solve_tb_dump":
        problems.append(f"dataset_source={dataset_source!r} != 'solve_tb_dump'")
    states_num = num_train_states if isinstance(num_train_states, (int, float)) else None
    if states_num is None or states_num < 1_000_000:
        problems.append(f"num_train_states={num_train_states!r} < 1000000")
    class_counts = data.get("class_counts")
    if not isinstance(class_counts, dict) or not class_counts:
        problems.append("missing class_counts")
    elif states_num:
        degenerate = [
            cls for cls, cnt in class_counts.items()
            if not isinstance(cnt, (int, float)) or cnt <= 0.10 * states_num
        ]
        if degenerate:
            problems.append(f"degenerate class_counts (<=10% of num_train_states): {degenerate}")
    if not isinstance(param_l2_delta, (int, float)) or param_l2_delta <= 0:
        problems.append(f"param_l2_delta={param_l2_delta!r} <= 0")
    if not isinstance(sae_mse_delta, (int, float)) or sae_mse_delta >= 0:
        problems.append(f"sae_reconstruction_mse_delta={sae_mse_delta!r} >= 0")
    if problems:
        fail("p09_train_hardened", "; ".join(problems))
        return
    pass_("p09_train_hardened")

def check_p10(root: Path) -> None:
    if not require_files("p10_distill_ir", ["ml/distill_ir.py", "reports/distill_4pc.json"], root=root):
        return
    if not require_json_keys(
        "p10_distill_json", "reports/distill_4pc.json",
        ["candidates", "leakage_ranked", "checkpoint_sha256", "ir_sha256"],
        require_ir_sha=True, root=root,
    ):
        return
    distill = json.loads((root / "reports/distill_4pc.json").read_text(encoding="utf-8"))
    train_path = root / "reports" / "train_4pc.json"
    train_checkpoint = json.loads(train_path.read_text(encoding="utf-8")).get("checkpoint_sha256") if train_path.exists() else None
    distill_checkpoint = distill.get("checkpoint_sha256")
    candidates = distill.get("candidates")
    lean_validated = isinstance(candidates, list) and bool(candidates) and all(
        isinstance(c, dict) and c.get("lean_validated") is True for c in candidates
    )
    surfaced["lean_validated"] = lean_validated
    problems = []
    if not train_path.exists():
        problems.append("missing reports/train_4pc.json for checkpoint cross-check")
    elif train_checkpoint is None or distill_checkpoint != train_checkpoint:
        problems.append(f"checkpoint_sha256={distill_checkpoint!r} != reports/train_4pc.json checkpoint_sha256={train_checkpoint!r}")
    if not isinstance(candidates, list) or not candidates:
        problems.append("missing/empty candidates")
    elif not lean_validated:
        problems.append("not every candidate has lean_validated == true")
    if problems:
        fail("p10_distill_hardened", "; ".join(problems))
        return
    pass_("p10_distill_hardened")

REQUIRED_HYP_DISTILL_STRATA = {"1Kv1K", "2Kv1K", "1K1Mv1K", "2Kv2K", "2Kv1K1M", "2Mv2M"}

# Source-level ban on the deleted hand-picked board-geometry vocabulary:
# `REGIONS`/`RANK_MASKS`/`COL0_MASK`/`COL3_MASK`/`RIM_MASK`/
# `DOUBLE_CORNER_MASK`/`CENTER_MASK` (replaced by `extract_nn_spatial_masks`'s
# real SAE-attribution-derived `MConst` masks), `preferred_direction_order`
# (replaced by `nn_direction_order`'s real policy-head softmax-mass order),
# and the turn-tagged `IsBlackTurn`/`IsMidJump` fortress atoms (turn
# filtering now happens once at the policy-synthesis boundary). Matches
# only an actual definition (assignment / `def` / `class`), never a prose
# mention of the removed name in a comment or docstring explaining its
# removal.
HARDCODED_DISTILL_VOCAB_RE = [
    r"^REGIONS\s*=",
    r"^RANK_MASKS\s*=",
    r"^COL0_MASK\s*=",
    r"^COL3_MASK\s*=",
    r"^RIM_MASK\s*=",
    r"^DOUBLE_CORNER_MASK\s*=",
    r"^CENTER_MASK\s*=",
    r"^\s*def\s+preferred_direction_order\s*\(",
    r"^\s*class\s+IsBlackTurn\b",
    r"^\s*class\s+IsMidJump\b",
]

def check_hyp_distill(root: Path) -> None:
    """H2/sfe-distill: `reports/distill_4pc.json` must carry per-material-
    stratum candidates, ordered bottom-up across piece counts 2/3/4, with
    `strata_count >= 4` and bottom-up strata metadata -- never just P10's
    flat per-latent candidate list -- AND the real NN/SAE spatial-mask +
    policy-head distillation fields (`nn_policy_distilled`,
    `nn_extracted_masks_count`, `nn_policy_agreement`), with
    `ml/distill_ir.py` itself never falling back to the deleted hardcoded
    `REGIONS`/`preferred_direction_order` vocabulary."""
    if not require_files("hyp_distill_files", ["ml/distill_ir.py", "reports/distill_4pc.json"], root=root):
        return
    if not require_json_keys(
        "hyp_distill_json", "reports/distill_4pc.json",
        [
            "candidates", "leakage_ranked", "strata", "strata_count", "checkpoint_sha256", "ir_sha256",
            "nn_policy_distilled", "nn_extracted_masks_count", "nn_policy_agreement",
        ],
        require_ir_sha=True, min_int={"strata_count": 4}, root=root,
    ):
        return
    distill = json.loads((root / "reports/distill_4pc.json").read_text(encoding="utf-8"))
    train_path = root / "reports" / "train_4pc.json"
    train_checkpoint = json.loads(train_path.read_text(encoding="utf-8")).get("checkpoint_sha256") if train_path.exists() else None
    distill_checkpoint = distill.get("checkpoint_sha256")
    candidates = distill.get("candidates")
    strata = distill.get("strata")
    strata_count = distill.get("strata_count")
    lean_validated = isinstance(candidates, list) and bool(candidates) and all(
        isinstance(c, dict) and c.get("lean_validated") is True for c in candidates
    )
    nn_policy_distilled = distill.get("nn_policy_distilled")
    nn_extracted_masks_count = distill.get("nn_extracted_masks_count")
    nn_policy_agreement = distill.get("nn_policy_agreement")
    surfaced.update({
        "strata_count": strata_count,
        "lean_validated": lean_validated,
        "nn_policy_distilled": nn_policy_distilled is True,
        "nn_extracted_masks_count": nn_extracted_masks_count,
        "nn_policy_agreement": nn_policy_agreement,
    })
    problems = []
    if not train_path.exists():
        problems.append("missing reports/train_4pc.json for checkpoint cross-check")
    elif train_checkpoint is None or distill_checkpoint != train_checkpoint:
        problems.append(f"checkpoint_sha256={distill_checkpoint!r} != reports/train_4pc.json checkpoint_sha256={train_checkpoint!r}")
    if not isinstance(candidates, list) or not candidates:
        problems.append("missing/empty candidates")
    else:
        if not lean_validated:
            problems.append("not every candidate has lean_validated == true")
        ids = [c.get("id") for c in candidates]
        if not ids or len(set(ids)) != len(ids):
            problems.append(f"candidates must be deduplicated by id, got: {ids}")
        rates = [c.get("legal_move_rate", {}).get("legal_move_rate") for c in candidates]
        if not all(isinstance(r, (int, float)) and r > 0 for r in rates):
            problems.append(f"every candidate legal_move_rate must be > 0, got: {rates}")
        missing_stratum_field = [c["id"] for c in candidates if not isinstance(c.get("material_stratum"), dict)]
        if missing_stratum_field:
            problems.append(f"candidates missing material_stratum metadata: {missing_stratum_field}")
    if not isinstance(strata, list) or not strata:
        problems.append("missing/empty strata (bottom-up material-stratum metadata)")
    else:
        piece_counts = [s.get("piece_count") for s in strata]
        if any(not isinstance(p, (int, float)) for p in piece_counts) or piece_counts != sorted(piece_counts):
            problems.append(f"strata must be ordered bottom-up by ascending piece_count, got: {piece_counts}")
        labels = {s.get("label") for s in strata}
        missing_labels = REQUIRED_HYP_DISTILL_STRATA - labels
        if missing_labels:
            problems.append(f"strata missing required material strata: {sorted(missing_labels)}")
    strata_len = len(strata) if isinstance(strata, list) else None
    if not isinstance(strata_count, (int, float)) or (strata_len is not None and strata_count != strata_len):
        problems.append(f"strata_count={strata_count!r} must equal len(strata)={strata_len!r}")
    if nn_policy_distilled is not True:
        problems.append(f"nn_policy_distilled={nn_policy_distilled!r} != true")
    if not isinstance(nn_extracted_masks_count, (int, float)) or isinstance(nn_extracted_masks_count, bool) or nn_extracted_masks_count <= 0:
        problems.append(f"nn_extracted_masks_count={nn_extracted_masks_count!r} <= 0")
    if not isinstance(nn_policy_agreement, (int, float)) or isinstance(nn_policy_agreement, bool) or nn_policy_agreement <= 0:
        problems.append(f"nn_policy_agreement={nn_policy_agreement!r} <= 0")
    schema_path = root / "contracts" / "hyp_schema.json"
    if not schema_path.exists():
        problems.append("missing contracts/hyp_schema.json")
    else:
        try:
            schema_doc = json.loads(schema_path.read_text(encoding="utf-8"))
            report_schema = schema_doc["schemas"]["distill_report"]
        except Exception as e:
            problems.append(f"invalid contracts/hyp_schema.json: {e}")
        else:
            schema_problems = validate_schema(distill, report_schema, schema_doc)
            if schema_problems:
                problems.append("contracts/hyp_schema.json distill_report violations: " + "; ".join(schema_problems))
    distill_txt = (root / "ml/distill_ir.py").read_text(encoding="utf-8")
    hardcoded_hits = [pat for pat in HARDCODED_DISTILL_VOCAB_RE if re.search(pat, distill_txt, re.M)]
    if hardcoded_hits:
        problems.append(f"ml/distill_ir.py still defines deleted hardcoded vocabulary (REGIONS/preferred_direction_order/etc): {hardcoded_hits}")
    if problems:
        fail("hyp_distill_hardened", "; ".join(problems))
        return
    pass_("hyp_distill_hardened")


def check_sfe_distill(root: Path) -> None:
    """sfe-distill: the real NN/SAE spatial-mask + policy-head
    distillation acceptance oracle -- identical hardened validation to
    `check_hyp_distill` (never a second, independently-drifting copy of
    the same checks), surfacing `nn_policy_distilled`/
    `nn_extracted_masks_count`/`nn_policy_agreement`/`lean_validated` for
    the acceptance test to observe."""
    check_hyp_distill(root)


def check_p11(root: Path) -> None:
    if not require_files("p11_hybrid_cegar", ["cegar/hybrid_cegar.py", "reports/cegar_4pc.json"], root=root):
        return
    if not require_json_keys(
        "p11_cegar_json", "reports/cegar_4pc.json",
        ["pareto_frontier", "unclosed_exits", "states_checked", "ir_sha256"],
        require_ir_sha=True, min_int={"states_checked": 100000}, exact_int={"unclosed_exits": 0}, root=root,
    ):
        return
    data = json.loads((root / "reports/cegar_4pc.json").read_text(encoding="utf-8"))
    pareto = data.get("pareto_frontier")
    no_sample_cap = "exit_boundary_sample_cap" not in data
    exhaustive = bool(pareto) and isinstance(pareto, list) and no_sample_cap and all(
        isinstance(p.get("exit_boundary_states_examined"), (int, float))
        and isinstance(p.get("boards_in_F_final"), (int, float))
        and p["exit_boundary_states_examined"] >= p["boards_in_F_final"]
        for p in pareto
    )
    closing_T_closed = bool(pareto) and isinstance(pareto, list) and all(
        p.get("unresolved_exits") == 0 for p in pareto
    )
    unclosed_exits = data.get("unclosed_exits")
    surfaced.update({"exhaustive": exhaustive, "closing_T_closed": closing_T_closed, "unclosed_exits": unclosed_exits})
    problems = []
    if not pareto:
        problems.append("missing/empty pareto_frontier")
    if not no_sample_cap:
        problems.append("exit_boundary_sample_cap present: exit-boundary search must be exhaustive, not capped")
    if not exhaustive:
        problems.append("exit-boundary search is not exhaustive over every Pareto point")
    if not closing_T_closed:
        problems.append("closing_T does not close every Pareto point's exits (unresolved_exits != 0 somewhere)")
    if unclosed_exits != 0:
        problems.append(f"unclosed_exits={unclosed_exits!r} != 0")
    if problems:
        fail("p11_cegar_hardened", "; ".join(problems))
        return
    pass_("p11_cegar_hardened")

FORTRESS_OBLIGATION_RE = re.compile(r"(?i)safety|closure")

def check_p12(root: Path) -> None:
    if not require_files("p12_cert_4pc", ["lean/CheckersProofs/Slice4pc.lean", "reports/cert_4pc.json"], root=root):
        return
    if not run_lake_build("p12_lake_build", "CheckersProofs.Slice4pc", root=root):
        return
    ax = subprocess.run(
        ["lake", "env", "lean", "CheckersProofs/Slice4pc.lean"],
        cwd=root / "lean",
        capture_output=True,
        text=True,
    )
    ax_out = ax.stdout + ax.stderr
    if ax.returncode != 0 or "sorryAx" in ax_out:
        fail("p12_axioms_clean", ax_out[-800:])
        return
    pass_("p12_axioms_clean")
    if not require_json_keys(
        "p12_cert_json", "reports/cert_4pc.json",
        ["bitwuzla_unsat", "bitwuzla_obligation", "proof_size", "lrat_bytes", "lean_witness", "ir_sha256"],
        require_ir_sha=True, root=root,
    ):
        return
    data = json.loads((root / "reports/cert_4pc.json").read_text(encoding="utf-8"))
    fortress_ast_size = (data.get("lean_witness") or {}).get("fortress_ast_size")
    fortress_nonvacuous = isinstance(fortress_ast_size, (int, float)) and fortress_ast_size > 2
    obligation = data.get("bitwuzla_obligation")
    obligation_ok = isinstance(obligation, str) and bool(FORTRESS_OBLIGATION_RE.search(obligation))
    bitwuzla_field = data.get("bitwuzla_unsat") is True
    bitwuzla_unsat = bitwuzla_field and obligation_ok
    lrat_bytes = data.get("lrat_bytes")
    surfaced.update({
        "fortress_nonvacuous": fortress_nonvacuous,
        "bitwuzla_unsat": bitwuzla_unsat,
        "lrat_bytes": lrat_bytes,
        "fortress_ast_size": fortress_ast_size,
    })
    problems = []
    if not fortress_nonvacuous:
        problems.append(f"lean_witness.fortress_ast_size={fortress_ast_size!r} <= 2 (vacuous fortress witness)")
    if not bitwuzla_field:
        problems.append(f"bitwuzla_unsat={data.get('bitwuzla_unsat')!r} != true")
    if not obligation_ok:
        problems.append(f"bitwuzla_obligation={obligation!r} is not a fortress Safety/Closure obligation")
    if not isinstance(lrat_bytes, (int, float)) or lrat_bytes <= 0:
        problems.append(f"lrat_bytes={lrat_bytes!r} <= 0")
    if problems:
        fail("p12_cert_hardened", "; ".join(problems))
        return
    pass_("p12_cert_hardened")

# --- Stratum 6 arch-* validators (arch-core..arch-cert, chk-a95) ------------
# Each arch-* target hardens a Stage-1/2/3 subsystem beyond the shallow
# require_json_keys-only p08-p22 checks above: real structural assertions
# against the committed Lean/C++/Python sources plus the report JSON they
# produce. `--check arch-selfcheck` proves every one of these validators
# actually rejects a cheesed fixture (the same pattern `gate-selfcheck`
# already uses for p08-p12), never trusting a check that has not been seen
# to fail on a bad input.
NATIVE_DECIDE_RE = re.compile(r"\bnative_decide\b")

def _strip_lean_comments(txt: str) -> str:
    t = re.sub(r"/-.*?-/", "", txt, flags=re.S)
    t = re.sub(r"--.*", "", t)
    return t

def _strip_cpp_comments(txt: str) -> str:
    t = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    t = re.sub(r"//.*", "", t)
    return t

def check_cpp_source_patterns(name: str, rel_path: str, patterns: list[str], *, root: Path = root) -> bool:
    """The `check_lean_source_clean` pattern applied to C++ `//`/`/* */`
    comments: every pattern must appear in comment-stripped source, never
    only inside a comment mentioning the symbol by name (the
    check_hyp_cegar hardening -- a docstring-style comment naming
    `firstLegalJump`/`firstLegalMoveFrom`/`orElse` is not the same as the
    policy combinators actually being wired into real code)."""
    p = root / rel_path
    if not p.exists():
        fail(name, f"missing {rel_path}")
        return False
    stripped = _strip_cpp_comments(p.read_text(encoding="utf-8"))
    missing = [pat for pat in patterns if not re.search(pat, stripped, re.M)]
    if missing:
        fail(name, f"{rel_path} missing patterns in comment-stripped source: {', '.join(missing)}")
        return False
    pass_(name, f"{rel_path} matched {len(patterns)} symbols in comment-stripped source")
    return True

def _verify_checkpoint_sha256(name: str, root: Path, expected: object, *, checkpoint_rel: str = "ml/train_4pc_checkpoint.npz") -> bool:
    """Verifies the actual on-disk SHA-256 of `checkpoint_rel` matches the
    `checkpoint_sha256` recorded in a report JSON -- never trusting the
    recorded field alone (a corrupted/truncated checkpoint with a stale-but-
    present checkpoint_sha256 string must be rejected)."""
    checkpoint_path = root / checkpoint_rel
    if not checkpoint_path.exists():
        fail(name, f"missing {checkpoint_rel}")
        return False
    actual = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if not isinstance(expected, str) or actual != expected:
        fail(name, f"checkpoint_sha256={expected!r} != on-disk sha256 of {checkpoint_rel} ({actual!r})")
        return False
    pass_(name, f"on-disk sha256 of {checkpoint_rel} matches recorded checkpoint_sha256")
    return True

def check_lean_source_clean(name: str, rel_paths: list[str], *, require_print_axioms: bool = True, root: Path = root) -> bool:
    """Source-level ban: zero `sorry`/`sorryAx` and zero `native_decide`
    tactic usage across the given Lean files, with a `#print axioms` marker
    present to prove the axiom surface is actually inspected (the p04c/p12
    pattern) -- catches the cheap cases without needing a real `lake build`."""
    problems = []
    seen_print_axioms = False
    for rel in rel_paths:
        p = root / rel
        if not p.exists():
            problems.append(f"missing {rel}")
            continue
        raw = p.read_text(encoding="utf-8")
        stripped = _strip_lean_comments(raw)
        if re.search(r"\bsorry\b", stripped):
            problems.append(f"{rel}: sorry found")
        if NATIVE_DECIDE_RE.search(stripped):
            problems.append(f"{rel}: native_decide found (banned)")
        if "#print axioms" in stripped:
            seen_print_axioms = True
    if require_print_axioms and not seen_print_axioms:
        problems.append("no `#print axioms` found across: " + ", ".join(rel_paths))
    if problems:
        fail(name, "; ".join(problems))
        return False
    pass_(name)
    return True

def check_arch_core(root: Path) -> None:
    if not require_files("arch_core_files", [
        "lean/CheckersCore/State.lean", "lean/CheckersCore/Invariant.lean",
        "lean/CheckersCore/Theorems.lean", "glossary.md",
    ], root=root):
        return
    if not check_lean_source_clean("arch_core_theorems_clean", ["lean/CheckersCore/Theorems.lean"], root=root):
        return
    if not require_regex(
        "arch_core_state_canonical", "lean/CheckersCore/State.lean",
        [r"jumperSq\s*==\s*0#5", r"midJump"], root=root,
    ):
        return
    if not require_regex(
        "arch_core_invariant_shapes", "lean/CheckersCore/Invariant.lean",
        [
            r"\bjumperMask\b",
            r"popcountAtMost\s*\(bound\s*:\s*BitVec 6\)",
            r"\btablebasePolicy\b",
            r"\bList\s+BoardState\b",
            r"s\.midJump\s*=\s*true\s*→\s*∃",
            r"¬\s*isLoss\s*s\s*=\s*true\s*∧\s*∃",
        ],
        root=root,
    ):
        return
    inv_txt = (root / "lean/CheckersCore/Invariant.lean").read_text(encoding="utf-8")
    if re.search(r"\bquiesce\b", inv_txt):
        fail("arch_core_no_quiesce", "BitboardExpr.quiesce no-op must be deleted")
        return
    pass_("arch_core_no_quiesce")
    policy_block = re.search(r"inductive\s+PolicyExpr\s+where(.*?)deriving", inv_txt, re.S)
    ctor_count = len(re.findall(r"^\s*\|\s*\w+", policy_block.group(1), re.M)) if policy_block else 0
    if ctor_count < 4:
        fail("arch_core_policy_combinators", f"PolicyExpr has {ctor_count} constructors, need >=4 symbolic combinators")
        return
    pass_("arch_core_policy_combinators")
    glossary_txt = (root / "glossary.md").read_text(encoding="utf-8").lower()
    core_dir = root / "lean" / "CheckersCore"
    missing_types = []
    for p in sorted(core_dir.glob("*.lean")) if core_dir.exists() else []:
        if p.name in ("Codegen.lean", "CodegenMain.lean"):
            continue
        txt = _strip_lean_comments(p.read_text(encoding="utf-8"))
        for m in re.finditer(r"^(?:structure|inductive)\s+([A-Z]\w*)", txt, re.M):
            kebab = re.sub(r"(?<!^)(?=[A-Z])", "-", m.group(1)).lower()
            if kebab not in glossary_txt and m.group(1).lower() not in glossary_txt:
                missing_types.append(m.group(1))
    if missing_types:
        fail("arch_core_glossary_coverage", f"public types missing from glossary.md: {sorted(set(missing_types))}")
        return
    pass_("arch_core_glossary_coverage")

def check_arch_codegen(root: Path) -> None:
    if not require_files("arch_codegen_files", [
        "lean/CheckersCore/Codegen.lean", "cpp/generated/checkers_ir.cuh",
    ], root=root):
        return
    gen_txt = (root / "lean/CheckersCore/Codegen.lean").read_text(encoding="utf-8")
    if re.search(r"^#eval\s+regenerate\s*$", gen_txt, re.M):
        fail("arch_codegen_no_eval_sideeffect", "Codegen.lean must not run `#eval regenerate` unconditionally on every build; needs a non-side-effecting `--check` CLI mode instead")
        return
    pass_("arch_codegen_no_eval_sideeffect")
    if re.search(r"\bkCheckersIrSmtObligation\b", gen_txt):
        fail("arch_codegen_no_dead_obligation", "dead kCheckersIrSmtObligation must be deleted")
        return
    pass_("arch_codegen_no_dead_obligation")
    smt_names = ["ValidState", "Step", "BitboardExpr", "PolicyExpr", "HybridProof",
                 "Initiation", "Safety", "BlackClosure", "WhiteClosure"]
    missing_smt = [n for n in smt_names if not re.search(rf"\b{n}\b", gen_txt)]
    if not re.search(r"define-fun", gen_txt) or not re.search(r"check-sat", gen_txt) or missing_smt:
        fail("arch_codegen_smt_targets", f"Codegen.lean must emit QF_BV define-fun/check-sat obligations for {smt_names}; missing identifiers: {missing_smt}")
        return
    pass_("arch_codegen_smt_targets")
    if not require_regex("arch_codegen_cuh_bounds", "cpp/generated/checkers_ir.cuh", [r"(?:sq|fromSq)\)?\s*(?:>=|<)\s*32u?", r"dir\)?\s*(?:>=|<)\s*4u?"], root=root):
        return
    pass_("arch_codegen_stratum5")

def check_arch_retro(root: Path) -> None:
    if not require_files("arch_retro_files", [
        "cpp/retrograde/board_rank.hpp", "cpp/retrograde/solve_tb.cu",
        "baselines/ckr_bridge.cpp", "baselines/ckr_bridge.py",
    ], root=root):
        return
    bridge_txt = (root / "baselines/ckr_bridge.cpp").read_text(encoding="utf-8")
    if re.search(r"\bg_boards\b", bridge_txt):
        fail("arch_retro_no_global_leak", "baselines/ckr_bridge.cpp must not leak board state through a global g_boards; expose an atomic (midJump, jumperSq) API instead")
        return
    pass_("arch_retro_no_global_leak")
    if not re.search(r"\bmidJump\b", bridge_txt) or not re.search(r"\bjumperSq\b", bridge_txt):
        fail("arch_retro_atomic_api", "baselines/ckr_bridge.cpp must expose atomic (midJump, jumperSq) state, not just full-turn results")
        return
    pass_("arch_retro_atomic_api")
    rank_txt = (root / "cpp/retrograde/board_rank.hpp").read_text(encoding="utf-8")
    if not re.search(r"\brankSlice\b", rank_txt) or not re.search(r"\bunrankSlice\b", rank_txt):
        fail("arch_retro_material_sliced_rank", "board_rank.hpp must implement material-sliced (bm,bk,wm,wk) rankSlice/unrankSlice")
        return
    pass_("arch_retro_material_sliced_rank")
    solve_txt = (root / "cpp/retrograde/solve_tb.cu").read_text(encoding="utf-8")
    missing = [p for p in [r"0xFF", r"\bdouble\b"] if not re.search(p, solve_txt)]
    if missing:
        fail("arch_retro_cuda_sweep", f"solve_tb.cu missing double-buffered sweep / 0xFF draw-distance markers: {missing}")
        return
    pass_("arch_retro_cuda_sweep")

def check_arch_fleet(root: Path) -> None:
    if not require_files("arch_fleet_files", [
        "scripts/fleet_schedule.py", "scripts/reproduce_all.sh",
        "ansible/provision_workers.yml", "docs/process.md",
    ], root=root):
        return
    repro = root / "scripts" / "reproduce_all.sh"
    if not os.access(repro, os.X_OK):
        fail("arch_fleet_repro_executable", "scripts/reproduce_all.sh must be executable")
        return
    pass_("arch_fleet_repro_executable")
    sched_txt = (root / "scripts/fleet_schedule.py").read_text(encoding="utf-8")
    missing = [p for p in [r"\bflock\b", r"(?i)vram", r"\bkelce\b", r"\barcade\b", r"\bmarks\b"] if not re.search(p, sched_txt)]
    if missing:
        fail("arch_fleet_schedule_shape", f"scripts/fleet_schedule.py missing required markers: {missing}")
        return
    pass_("arch_fleet_schedule_shape")
    if not re.search(r"Two-Zone", (root / "docs/process.md").read_text(encoding="utf-8")):
        fail("arch_fleet_process_docs", "docs/process.md must document the Two-Zone Compute/Verify boundary")
        return
    pass_("arch_fleet_process_docs")

def check_arch_baselines(root: Path) -> None:
    if not require_files("arch_baselines_files", ["baselines/run_baselines.py", "reports/baselines_4pc.json"], root=root):
        return
    if not require_json_keys(
        "arch_baselines_json", "reports/baselines_4pc.json",
        ["explicit", "cudd_bdd", "abc_aig", "hand_crafted", "ir_sha256"],
        require_ir_sha=True, root=root,
    ):
        return
    data = json.loads((root / "reports/baselines_4pc.json").read_text(encoding="utf-8"))
    methods = [data.get(b, {}).get("single_root", {}).get("eval_method") for b in ["explicit", "cudd_bdd", "abc_aig", "hand_crafted"]]
    if any(m is None for m in methods) or len(set(methods)) != len(methods):
        fail("arch_baselines_independent_single_root", f"each baseline must independently evaluate the 10 single-root openings with its own distinct eval_method (no copied oracle self-check), got: {methods}")
        return
    pass_("arch_baselines_independent_single_root")
    if "safety_closure" in data.get("cudd_bdd", {}).get("all_draws", {}):
        fail("arch_baselines_no_hardcoded_safety", "cudd_bdd.all_draws.safety_closure must not be a hardcoded literal")
        return
    pass_("arch_baselines_no_hardcoded_safety")
    artifact = data.get("abc_aig", {}).get("all_draws", {}).get("artifact_path")
    if artifact and not (root / artifact).exists():
        fail("arch_baselines_artifact_exists", f"abc_aig.all_draws.artifact_path={artifact!r} does not exist")
        return
    pass_("arch_baselines_artifact_exists")
    if data.get("abc_aig", {}).get("cec_verified") is not True:
        fail("arch_baselines_cec_verified", "abc_aig.cec_verified must be true")
        return
    pass_("arch_baselines_cec_verified")

def check_arch_ml(root: Path) -> None:
    if not require_files("arch_ml_files", ["ml/train_az_sae.py", "reports/train_4pc.json"], root=root):
        return
    ml_txt = (root / "ml/train_az_sae.py").read_text(encoding="utf-8")
    has_pixel_cnn = bool(re.search(r"nn\.Conv2d", ml_txt))
    has_hypergraph = bool(re.search(r"piece_hypergraph|hyperedge", ml_txt))
    if not has_pixel_cnn and not has_hypergraph:
        fail("arch_ml_resnet_sae_shape", "ml/train_az_sae.py must implement either the 2D Conv ResNet (nn.Conv2d) or the piece-hypergraph network (piece_hypergraph/hyperedge markers)")
        return
    missing = [p for p in [r"\bbias", r"unit.norm|unit_norm", r"[Tt]op.?[Kk]"] if not re.search(p, ml_txt)]
    if missing:
        fail("arch_ml_resnet_sae_shape", f"ml/train_az_sae.py missing required SAE markers (biases+unit-norm decoder+Top-k): {missing}")
        return
    pass_("arch_ml_resnet_sae_shape")
    if not require_json_keys(
        "arch_ml_report_json", "reports/train_4pc.json",
        ["val_wld_accuracy", "sae_l0", "checkpoint_sha256", "sae_eval_split", "ir_sha256"],
        require_ir_sha=True, min_int={"val_wld_accuracy": 0.95}, root=root,
    ):
        return
    data = json.loads((root / "reports/train_4pc.json").read_text(encoding="utf-8"))
    surfaced.update({
        "val_wld_accuracy": data.get("val_wld_accuracy"),
        "sae_eval_split": data.get("sae_eval_split"),
        "sae_reconstruction_mse_delta": data.get("sae_reconstruction_mse_delta"),
    })
    if data.get("sae_eval_split") not in ("val", "validation"):
        fail("arch_ml_held_out_sae_eval", f"sae_eval_split={data.get('sae_eval_split')!r} must be 'val' or 'validation' (held-out), never 'train'")
        return
    pass_("arch_ml_held_out_sae_eval")

def check_arch_distill(root: Path) -> None:
    if not require_files("arch_distill_files", ["ml/distill_ir.py", "reports/distill_4pc.json"], root=root):
        return
    if not require_json_keys(
        "arch_distill_json", "reports/distill_4pc.json",
        ["candidates", "leakage_ranked", "checkpoint_sha256", "ir_sha256"],
        require_ir_sha=True, root=root,
    ):
        return
    data = json.loads((root / "reports/distill_4pc.json").read_text(encoding="utf-8"))
    candidates = data.get("candidates")
    ids = [c.get("id") for c in candidates] if isinstance(candidates, list) else []
    if not ids or len(set(ids)) != len(ids):
        fail("arch_distill_dedup_candidates", f"candidates must be deduplicated by id, got: {ids}")
        return
    pass_("arch_distill_dedup_candidates")
    distill_txt = (root / "ml/distill_ir.py").read_text(encoding="utf-8")
    if not re.search(r"\.black\b|turn\s*==\s*Side\.black|black.*to.*move", distill_txt, re.I):
        fail("arch_distill_black_to_move_filter", "ml/distill_ir.py must strictly filter Black-to-move states in policy synthesis")
        return
    pass_("arch_distill_black_to_move_filter")
    if re.search(r"def\s+\w*numpy_resnet\w*\(", distill_txt, re.I):
        fail("arch_distill_no_duplicate_resnet", "ml/distill_ir.py must not duplicate NumPy ResNet inference; it must load P09's checkpoint through the shared trunk")
        return
    pass_("arch_distill_no_duplicate_resnet")

def check_arch_cegar(root: Path) -> None:
    if not require_files("arch_cegar_files", [
        "cpp/cegar/cegar_close.cpp", "cegar/hybrid_cegar.py", "reports/cegar_4pc.json", "reports/witness_4pc.json",
    ], root=root):
        return
    if not require_json_keys(
        "arch_cegar_json", "reports/cegar_4pc.json",
        ["pareto_frontier", "unclosed_exits", "states_checked", "cegar_passes", "proof_size", "ir_sha256"],
        require_ir_sha=True,
        exact_int={"unclosed_exits": 0},
        min_int={"cegar_passes": 1, "states_checked": 100000},
        root=root,
    ):
        return
    data = json.loads((root / "reports/cegar_4pc.json").read_text(encoding="utf-8"))
    bl = data.get("excluded_boards", data.get("hash_blacklisted_boards"))
    if bl != 0:
        fail("arch_cegar_zero_blacklist", f"excluded_boards/hash_blacklisted_boards={bl!r} != 0 (zero_hash_blacklisting required)")
        return
    pass_("arch_cegar_zero_blacklist")
    cpp_txt = (root / "cpp/cegar/cegar_close.cpp").read_text(encoding="utf-8")
    if re.search(r"excluded\[\]|effFromOverride|effFrom\b", cpp_txt):
        fail("arch_cegar_no_blacklist", "cegar_close.cpp still has an upfront oracle pre-filter/excluded[] blacklist/effFrom override table")
        return
    pass_("arch_cegar_no_blacklist")
    baselines_path = root / "reports/baselines_4pc.json"
    if baselines_path.exists():
        tb_bytes = json.loads(baselines_path.read_text(encoding="utf-8")).get("explicit", {}).get("all_draws", {}).get("tablebase_bytes")
        if isinstance(tb_bytes, (int, float)) and not (data.get("proof_size", float("inf")) < tb_bytes):
            fail("arch_cegar_proof_smaller", f"proof_size={data.get('proof_size')!r} not < explicit tablebase_bytes={tb_bytes!r}")
            return
    pass_("arch_cegar_proof_smaller")

def check_arch_cert(root: Path) -> None:
    if not require_files("arch_cert_files", ["lean/CheckersProofs/Slice4pc.lean", "reports/cert_4pc.json"], root=root):
        return
    if not check_lean_source_clean("arch_cert_slice_clean", ["lean/CheckersProofs/Slice4pc.lean"], root=root):
        return
    slice_txt = (root / "lean/CheckersProofs/Slice4pc.lean").read_text(encoding="utf-8")
    if re.search(r"#eval\s+regenerateCert4pc\b", slice_txt):
        fail("arch_cert_no_eval_sideeffect", "Slice4pc.lean must not run `#eval regenerateCert4pc` unconditionally on every build")
        return
    pass_("arch_cert_no_eval_sideeffect")
    if not require_json_keys(
        "arch_cert_json", "reports/cert_4pc.json",
        ["bitwuzla_unsat", "bitwuzla_obligation", "proof_size", "lrat_bytes", "lean_witness", "ir_sha256"],
        require_ir_sha=True, root=root,
    ):
        return
    data = json.loads((root / "reports/cert_4pc.json").read_text(encoding="utf-8"))
    obligation = data.get("bitwuzla_obligation")
    if data.get("bitwuzla_unsat") is not True or not (isinstance(obligation, str) and FORTRESS_OBLIGATION_RE.search(obligation)):
        fail("arch_cert_real_transition_obligation", f"bitwuzla_obligation={obligation!r} must be a genuine Initiation/Safety/Closure transition obligation, not a trivial non-transition lemma")
        return
    pass_("arch_cert_real_transition_obligation")
    if not data.get("p11_pareto_frontier_reference") and not data.get("baselines_4pc_comparison"):
        fail("arch_cert_apples_to_apples", "reports/cert_4pc.json must cite an apples-to-apples slice comparison (p11 Pareto / baselines)")
        return
    pass_("arch_cert_apples_to_apples")

# --- chk-432 hyp-* validators (piece-hypergraph / bottom-up CEGIS / on-disk
# byte comparison, contracts/hyp_schema.json) --------------------------------
def _schema_resolve_ref(ref: str, doc: dict) -> dict:
    if not ref.startswith("#/"):
        raise ValueError(f"unsupported $ref: {ref!r}")
    node: object = doc
    for part in ref[2:].split("/"):
        node = node[part]
    return node

_SCHEMA_PYTYPES = {"object": dict, "array": list, "string": str, "number": (int, float)}

def validate_schema(data: object, schema: dict, doc: dict, path: str = "$") -> list[str]:
    """Minimal dependency-free JSON-Schema subset (type/required/properties/
    items/enum/$ref) validator for contracts/hyp_schema.json; no jsonschema
    package is installed in this environment."""
    if "$ref" in schema:
        schema = _schema_resolve_ref(schema["$ref"], doc)
    t = schema.get("type")
    if t == "integer":
        if not isinstance(data, int) or isinstance(data, bool):
            return [f"{path}: expected integer, got {type(data).__name__}"]
    elif t == "boolean":
        if not isinstance(data, bool):
            return [f"{path}: expected boolean, got {type(data).__name__}"]
    elif t and not isinstance(data, _SCHEMA_PYTYPES.get(t, object)):
        return [f"{path}: expected {t}, got {type(data).__name__}"]
    problems = []
    if "enum" in schema and data not in schema["enum"]:
        problems.append(f"{path}: value {data!r} not in enum {schema['enum']}")
    if t == "object" and isinstance(data, dict):
        for req in schema.get("required", []):
            if req not in data:
                problems.append(f"{path}.{req}: required field missing")
        for key, subschema in schema.get("properties", {}).items():
            if key in data:
                problems.extend(validate_schema(data[key], subschema, doc, f"{path}.{key}"))
    elif t == "array" and isinstance(data, list) and "items" in schema:
        for i, item in enumerate(data):
            problems.extend(validate_schema(item, schema["items"], doc, f"{path}[{i}]"))
    return problems

HYP_MODEL_MARKERS = [r"piece_hypergraph", r"hyperedge", r"opposition|parity", r"ckr_bridge", r"[Tt]op.?[Kk]"]

def check_hyp_model(root: Path) -> None:
    if not require_files("hyp_model_files", [
        "ml/train_az_sae.py", "reports/train_4pc.json", "ml/train_4pc_checkpoint.npz", "baselines/ckr_bridge.py",
    ], root=root):
        return
    ml_txt = (root / "ml/train_az_sae.py").read_text(encoding="utf-8")
    if re.search(r"nn\.Conv2d", ml_txt):
        fail("hyp_model_no_pixel_cnn", "ml/train_az_sae.py still uses nn.Conv2d pixel CNN; must implement a sparse piece-hypergraph network instead")
        return
    pass_("hyp_model_no_pixel_cnn")
    missing = [p for p in HYP_MODEL_MARKERS if not re.search(p, ml_txt)]
    if missing:
        fail("hyp_model_hypergraph_shape", f"ml/train_az_sae.py missing piece-hypergraph network markers (hyperedges/opposition-parity/ckr_bridge conditioning/Top-k SAE): {missing}")
        return
    pass_("hyp_model_hypergraph_shape")
    if not require_json_keys(
        "hyp_model_report_json", "reports/train_4pc.json",
        ["model_architecture", "checkpoint_bytes", "checkpoint_sha256", "val_wld_accuracy", "sae_eval_split", "sae_reconstruction_mse_delta", "ir_sha256"],
        require_ir_sha=True, root=root,
    ):
        return
    data = json.loads((root / "reports/train_4pc.json").read_text(encoding="utf-8"))
    actual_bytes = (root / "ml/train_4pc_checkpoint.npz").stat().st_size
    surfaced.update({
        "model_architecture": data.get("model_architecture"),
        "checkpoint_bytes": data.get("checkpoint_bytes"),
        "val_wld_accuracy": data.get("val_wld_accuracy"),
        "sae_eval_split": data.get("sae_eval_split"),
        "sae_reconstruction_mse_delta": data.get("sae_reconstruction_mse_delta"),
    })
    problems = []
    if data.get("model_architecture") != "piece_hypergraph":
        problems.append(f"model_architecture={data.get('model_architecture')!r} != 'piece_hypergraph'")
    checkpoint_bytes = data.get("checkpoint_bytes")
    if not isinstance(checkpoint_bytes, (int, float)) or isinstance(checkpoint_bytes, bool) or checkpoint_bytes >= 300000:
        problems.append(f"checkpoint_bytes={checkpoint_bytes!r} >= 300000")
    elif checkpoint_bytes != actual_bytes:
        problems.append(f"checkpoint_bytes={checkpoint_bytes!r} != actual on-disk ml/train_4pc_checkpoint.npz size {actual_bytes}")
    val_acc = data.get("val_wld_accuracy")
    if not isinstance(val_acc, (int, float)) or val_acc < 0.96:
        problems.append(f"val_wld_accuracy={val_acc!r} < 0.96")
    if data.get("sae_eval_split") not in ("val", "validation"):
        problems.append(f"sae_eval_split={data.get('sae_eval_split')!r} must be 'val' or 'validation' (held-out)")
    mse_delta = data.get("sae_reconstruction_mse_delta")
    if not isinstance(mse_delta, (int, float)) or mse_delta >= 0:
        problems.append(f"sae_reconstruction_mse_delta={mse_delta!r} >= 0")
    if problems:
        fail("hyp_model_hardened", "; ".join(problems))
        return
    pass_("hyp_model_hardened")
    checkpoint_sha_verified = _verify_checkpoint_sha256("hyp_model_checkpoint_sha", root, data.get("checkpoint_sha256"))
    surfaced["checkpoint_sha_verified"] = checkpoint_sha_verified
    if not checkpoint_sha_verified:
        return

def check_recurrent_sae(root: Path) -> None:
    """recurrent-sae: the weight-tied recurrent PieceHypergraphLayer +
    in-layer Top-k sparse transcoder acceptance oracle -- requires
    check_hyp_model's, check_p09's, check_synth_viper's (which itself runs
    check_sfe_distill), and check_p10's hardened validation (never a second,
    independently-drifting copy of those checks), plus source-level proof
    that the deleted 4-layer unshared `nn.ModuleList(PieceHypergraphLayer)`
    stack and the deleted post-hoc `class TopKSAE` are gone for good."""
    if not require_files("recurrent_sae_source", ["ml/train_az_sae.py"], root=root):
        return
    ml_txt = (root / "ml/train_az_sae.py").read_text(encoding="utf-8")
    code_txt = re.sub(r'(?m)^\s*#.*$', "", ml_txt)
    code_txt = re.sub(r'""".*?"""', "", code_txt, flags=re.S)
    code_txt = re.sub(r"'''.*?'''", "", code_txt, flags=re.S)
    problems = []
    if re.search(r"nn\.ModuleList\s*\(\s*\[?\s*PieceHypergraphLayer", code_txt):
        problems.append("ml/train_az_sae.py still builds an unshared nn.ModuleList of PieceHypergraphLayer")
    if re.search(r"^\s*class\s+TopKSAE\b", code_txt, re.M):
        problems.append("ml/train_az_sae.py still defines a separate post-hoc class TopKSAE")
    if problems:
        fail("recurrent_sae_source", "; ".join(problems))
    else:
        pass_("recurrent_sae_source", "single weight-tied layer, zero separate TopKSAE class")

    if not require_json_keys(
        "recurrent_sae_train_json", "reports/train_4pc.json",
        ["weight_tied_recurrent", "recurrent_steps", "in_layer_sparse_transcoder",
         "val_wld_accuracy", "checkpoint_bytes", "checkpoint_sha256", "ir_sha256"],
        require_ir_sha=True, root=root,
    ):
        return
    data = json.loads((root / "reports/train_4pc.json").read_text(encoding="utf-8"))
    checkpoint_path = root / "ml" / "train_4pc_checkpoint.npz"
    actual_bytes = checkpoint_path.stat().st_size if checkpoint_path.exists() else None
    weight_tied_recurrent = data.get("weight_tied_recurrent") is True
    recurrent_steps = data.get("recurrent_steps")
    in_layer_sparse_transcoder = data.get("in_layer_sparse_transcoder") is True
    checkpoint_bytes = data.get("checkpoint_bytes")
    checkpoint_under_300kb = (
        isinstance(checkpoint_bytes, (int, float)) and not isinstance(checkpoint_bytes, bool)
        and checkpoint_bytes < 300000 and checkpoint_bytes == actual_bytes
    )
    surfaced.update({
        "weight_tied_recurrent": weight_tied_recurrent,
        "in_layer_sparse_transcoder": in_layer_sparse_transcoder,
        "checkpoint_under_300kb": checkpoint_under_300kb,
    })
    problems = []
    if not weight_tied_recurrent:
        problems.append(f"weight_tied_recurrent={data.get('weight_tied_recurrent')!r} != true")
    if not isinstance(recurrent_steps, (int, float)) or isinstance(recurrent_steps, bool) or recurrent_steps < 8:
        problems.append(f"recurrent_steps={recurrent_steps!r} < 8")
    if not in_layer_sparse_transcoder:
        problems.append(f"in_layer_sparse_transcoder={data.get('in_layer_sparse_transcoder')!r} != true")
    val_acc = data.get("val_wld_accuracy")
    if not isinstance(val_acc, (int, float)) or isinstance(val_acc, bool) or val_acc < 0.985:
        problems.append(f"val_wld_accuracy={val_acc!r} < 0.985")
    if not checkpoint_under_300kb:
        if actual_bytes is None:
            problems.append("missing ml/train_4pc_checkpoint.npz")
        else:
            problems.append(f"checkpoint_bytes={checkpoint_bytes!r} must be < 300000 and match actual on-disk size {actual_bytes}")
    if problems:
        fail("recurrent_sae_train_json", "; ".join(problems))
        return
    pass_("recurrent_sae_train_json")
    checkpoint_sha_verified = _verify_checkpoint_sha256("recurrent_sae_checkpoint_sha", root, data.get("checkpoint_sha256"))
    surfaced["checkpoint_sha_verified"] = checkpoint_sha_verified
    if not checkpoint_sha_verified:
        return

    def _run_isolated(fn) -> bool:
        before = set(checks.keys())
        fn(root)
        new_keys = set(checks.keys()) - before
        return all(checks[k].get("ok") for k in new_keys)

    _run_isolated(check_hyp_model)
    _run_isolated(check_p09)
    synth_viper_ok = _run_isolated(check_synth_viper)
    _run_isolated(check_p10)
    surfaced["synth_viper_ok"] = synth_viper_ok


def check_hyp_cegar(root: Path) -> None:
    if not require_files("hyp_cegar_files", [
        "cpp/cegar/cegar_close.cpp", "reports/cegar_4pc.json", "reports/witness_4pc.json",
    ], root=root):
        return
    if not check_cpp_source_patterns(
        "hyp_cegar_policy_combinators", "cpp/cegar/cegar_close.cpp",
        [r"\bfirstLegalJump\b", r"\bfirstLegalMoveFrom\b", r"\borElse\b"], root=root,
    ):
        return
    if not require_json_keys(
        "hyp_cegar_report_json", "reports/cegar_4pc.json",
        ["bottom_up_stratified", "policy_combinators_supported", "excluded_boards", "unclosed_exits", "closing_T_fully_verified", "ir_sha256"],
        require_ir_sha=True, exact_int={"excluded_boards": 0, "unclosed_exits": 0}, root=root,
    ):
        return
    data = json.loads((root / "reports/cegar_4pc.json").read_text(encoding="utf-8"))
    surfaced.update({
        "policy_combinators_supported": data.get("policy_combinators_supported"),
        "excluded_boards": data.get("excluded_boards"),
        "unclosed_exits": data.get("unclosed_exits"),
    })
    problems = []
    if data.get("bottom_up_stratified") is not True:
        problems.append(f"bottom_up_stratified={data.get('bottom_up_stratified')!r} != true")
    if data.get("policy_combinators_supported") is not True:
        problems.append(f"policy_combinators_supported={data.get('policy_combinators_supported')!r} != true")
    if data.get("closing_T_fully_verified") is not True:
        problems.append(f"closing_T_fully_verified={data.get('closing_T_fully_verified')!r} != true")
    cand_points = data.get("candidate_points")
    if isinstance(cand_points, list):
        unsupported = [c.get("candidate_id") for c in cand_points if isinstance(c, dict) and c.get("policy_supported") is False]
        if unsupported:
            problems.append(f"policy_supported:false skips present for candidates: {unsupported}")
    if problems:
        fail("hyp_cegar_hardened", "; ".join(problems))
        return
    pass_("hyp_cegar_hardened")
    if not require_json_keys(
        "hyp_cegar_witness_json", "reports/witness_4pc.json",
        ["witness_piece_count"], exact_int={"witness_piece_count": 4}, root=root,
    ):
        return
    surfaced["witness_piece_count"] = json.loads((root / "reports/witness_4pc.json").read_text(encoding="utf-8")).get("witness_piece_count")
    pass_("hyp_cegar_witness_4piece")

def check_sfe_cegar(root: Path) -> None:
    """sfe-cegar: the real relational-CEGIS-refinement + NN-distillation-
    sourced acceptance oracle for `cegar/hybrid_cegar.py` -- requires
    `check_hyp_cegar`'s own hardened validation (never a second,
    independently-drifting copy of the same bottom-up-stratified/policy-
    combinator/zero-blacklist/4-piece-witness checks) PLUS
    `reports/cegar_4pc.json`'s `relational_atoms_enabled` (the CEGIS atom
    library's relational `diagRay`/`popcountOdd`/2-hop-3-body
    capture-threat atom families actually firing this run) and
    `nn_distill_sourced` (echoing `reports/distill_4pc.json`'s own
    `nn_policy_distilled`, asserted true at `hybrid_cegar.py` load time)
    top-level fields, surfacing `relational_atoms_enabled`,
    `nn_distill_sourced`, `excluded_boards`, `unclosed_exits`, and
    `witness_piece_count` (the last three already surfaced by
    `check_hyp_cegar`) for the acceptance test to observe."""
    check_hyp_cegar(root)
    if not require_files("sfe_cegar_files", ["reports/cegar_4pc.json"], root=root):
        return
    if not require_json_keys(
        "sfe_cegar_json", "reports/cegar_4pc.json",
        ["relational_atoms_enabled", "nn_distill_sourced", "excluded_boards", "unclosed_exits"],
        require_ir_sha=True, exact_int={"excluded_boards": 0, "unclosed_exits": 0}, root=root,
    ):
        return
    data = json.loads((root / "reports/cegar_4pc.json").read_text(encoding="utf-8"))
    surfaced.update({
        "relational_atoms_enabled": data.get("relational_atoms_enabled"),
        "nn_distill_sourced": data.get("nn_distill_sourced"),
    })
    problems = []
    if data.get("relational_atoms_enabled") is not True:
        problems.append(f"relational_atoms_enabled={data.get('relational_atoms_enabled')!r} != true")
    if data.get("nn_distill_sourced") is not True:
        problems.append(f"nn_distill_sourced={data.get('nn_distill_sourced')!r} != true")
    if problems:
        fail("sfe_cegar_hardened", "; ".join(problems))
        return
    pass_("sfe_cegar_hardened")


def check_hyp_disk(root: Path) -> None:
    if not require_files("hyp_disk_files", [
        "contracts/hyp_schema.json", "reports/disk_comparison_4pc.json", "lean/CheckersProofs/Slice4pc.lean",
    ], root=root):
        return
    try:
        schema_doc = json.loads((root / "contracts/hyp_schema.json").read_text(encoding="utf-8"))
    except Exception as e:
        fail("hyp_disk_schema_valid", f"invalid contracts/hyp_schema.json: {e}")
        return
    pass_("hyp_disk_schema_valid")
    try:
        data = json.loads((root / "reports/disk_comparison_4pc.json").read_text(encoding="utf-8"))
    except Exception as e:
        fail("hyp_disk_report_json", f"invalid reports/disk_comparison_4pc.json: {e}")
        return
    report_schema = schema_doc.get("schemas", {}).get("disk_comparison_report")
    if not report_schema:
        fail("hyp_disk_schema_shape", "contracts/hyp_schema.json missing schemas.disk_comparison_report")
        return
    problems = validate_schema(data, report_schema, schema_doc)
    if problems:
        fail("hyp_disk_schema_conforms", "; ".join(problems))
        return
    pass_("hyp_disk_schema_conforms")
    slices = data.get("slices", {})
    for slice_name in ("4pc_all_draws", "4pc_single_root_10"):
        measured = slices.get(slice_name, {}).get("measurement_method")
        if measured != "measured":
            fail("hyp_disk_measured_not_estimated", f"slices.{slice_name}.measurement_method={measured!r} must be 'measured' (actual on-disk bytes, not an estimate)")
            return
    pass_("hyp_disk_measured_not_estimated")
    for slice_name in ("4pc_all_draws", "4pc_single_root_10"):
        cov = slices.get(slice_name, {}).get("hybrid_coverage_fraction")
        if not (isinstance(cov, (int, float)) and not isinstance(cov, bool) and cov == 1.0):
            fail("hyp_disk_full_coverage", f"slices.{slice_name}.hybrid_coverage_fraction={cov!r} must be 1.0 (full 100% slice coverage, no partial sub-slice placeholder)")
            return
    pass_("hyp_disk_full_coverage")
    if data.get("disk_comparison_complete") is not True:
        fail("hyp_disk_complete", f"disk_comparison_complete={data.get('disk_comparison_complete')!r} != true")
        return
    surfaced["disk_comparison_complete"] = data.get("disk_comparison_complete")
    pass_("hyp_disk_complete")
    byte_problems = []
    byte_metric_count = 0
    for slice_name, s in slices.items():
        if not isinstance(s, dict):
            continue
        for key, val in s.items():
            if not key.endswith("_bytes"):
                continue
            byte_metric_count += 1
            if not (isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0):
                byte_problems.append(f"slices.{slice_name}.{key}={val!r} must be > 0")
    if byte_problems:
        fail("hyp_disk_byte_metrics_positive", "; ".join(byte_problems))
        return
    pass_("hyp_disk_byte_metrics_positive", f"{byte_metric_count} byte metrics > 0")
    check_lean_source_clean("hyp_disk_slice4pc_clean", ["lean/CheckersProofs/Slice4pc.lean"], root=root)


def require_slice_report_json(name: str, rel_path: str, *, piece_count: int, min_all_draws: int, root: Path = root) -> bool:
    """Piece-count-parameterized slices_Npc.json validator shared by p13/p17."""
    if not require_json_keys(
        name, rel_path, ["piece_count", "all_draws_count", "single_root_openings", "ir_sha256"],
        require_ir_sha=True, min_int={"all_draws_count": min_all_draws}, exact_int={"piece_count": piece_count},
        root=root,
    ):
        return False
    openings = json.loads((root / rel_path).read_text(encoding="utf-8")).get("single_root_openings")
    if not isinstance(openings, list) or len(openings) != 10:
        got = openings if not isinstance(openings, list) else len(openings)
        fail(name, f"single_root_openings must have exactly 10 entries, got {got!r}")
        return False
    pass_(name)
    return True

def require_cegar_report_json(name: str, rel_path: str, *, min_states: int, extra_keys: list[str], root: Path = root) -> bool:
    """Piece-count-parameterized cegar_Npc.json validator shared by p15/p15b/p18/p18b."""
    keys = ["pareto_frontier", "unclosed_exits", "states_checked", "ir_sha256"] + extra_keys
    kwargs: dict[str, object] = {"exact_int": {"unclosed_exits": 0}, "require_ir_sha": True}
    if min_states:
        kwargs["min_int"] = {"states_checked": min_states}
    return require_json_keys(name, rel_path, keys, root=root, **kwargs)

# --- gate-selfcheck: cheesed fixtures must be rejected -----------------------
def _symlink(tmp_root: Path, name: str) -> None:
    (tmp_root / name).symlink_to(root / name, target_is_directory=True)

def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

def _write_json(path: Path, data: object) -> None:
    _write_text(path, json.dumps(data))

def run_against_fixture(label: str, build_fixture, check_fn) -> None:
    """Builds a cheesed fixture tree, runs check_fn against it in an isolated
    ok/checks/surfaced snapshot, and asserts the fixture was rejected."""
    global ok, checks, surfaced
    with tempfile.TemporaryDirectory(prefix=f"gate-selfcheck-{label}-") as tmp:
        tmp_root = Path(tmp)
        build_fixture(tmp_root)
        saved = (ok, checks, surfaced)
        ok, checks, surfaced = True, {}, {}
        try:
            check_fn(tmp_root)
            fixture_ok, fixture_checks = ok, checks
        finally:
            ok, checks, surfaced = saved
        if fixture_ok:
            fail(f"gate_selfcheck_{label}", f"cheesed fixture must be rejected but passed: {fixture_checks}")
        else:
            pass_(f"gate_selfcheck_{label}", "cheesed fixture correctly rejected")

class GateCtx:
    """Handed to a dynamically-dispatched scripts/gate_checks/<target>.py
    module's `run(ctx)` -- the same primitives the built-in per-pebble
    checks use, so a modular check under scripts/gate_checks/ is never a
    second, independently-drifting re-implementation of require_files/
    require_json_keys/run_lake_build/check_lean_source_clean/
    run_against_fixture. `checks`/`surfaced` are the live module-global
    dicts (mutations are visible to the final flat JSON); `fail`/`pass_`
    close over the module-global `ok`, so calling them from a dispatched
    module still gates the overall exit code."""

    def __init__(self) -> None:
        self.root = root
        self.checks = checks
        self.surfaced = surfaced
        self.fail = fail
        self.pass_ = pass_
        self.require_files = require_files
        self.require_json_keys = require_json_keys
        self.run_lake_build = run_lake_build
        self.current_ir_sha256 = current_ir_sha256
        self.check_lean_source_clean = check_lean_source_clean
        self.run_against_fixture = run_against_fixture

def _build_arch_core_native_decide(tmp: Path) -> None:
    _write_text(tmp / "lean" / "CheckersCore" / "State.lean", "-- fixture stub\n")
    _write_text(tmp / "lean" / "CheckersCore" / "Invariant.lean", "-- fixture stub\n")
    _write_text(tmp / "glossary.md", "# Glossary\n")
    _write_text(tmp / "lean" / "CheckersCore" / "Theorems.lean",
                 "-- #print axioms stub\ntheorem cheat : True := by native_decide\n")

def _build_arch_codegen_eval_sideeffect(tmp: Path) -> None:
    _write_text(tmp / "lean" / "CheckersCore" / "Codegen.lean", "def regenerate : IO Unit := pure ()\n\n#eval regenerate\n")
    _write_text(tmp / "cpp" / "generated" / "checkers_ir.cuh", "// fixture stub\n")

def _build_arch_retro_global_leak(tmp: Path) -> None:
    _write_text(tmp / "cpp" / "retrograde" / "board_rank.hpp", "// fixture stub\n")
    _write_text(tmp / "cpp" / "retrograde" / "solve_tb.cu", "// fixture stub\n")
    _write_text(tmp / "baselines" / "ckr_bridge.py", "# fixture stub\n")
    _write_text(tmp / "baselines" / "ckr_bridge.cpp", "std::vector<Board3> g_boards;\n")

def _build_arch_fleet_missing_markers(tmp: Path) -> None:
    sched = tmp / "scripts" / "fleet_schedule.py"
    _write_text(sched, "# fixture stub: no placement markers\n")
    repro = tmp / "scripts" / "reproduce_all.sh"
    _write_text(repro, "#!/usr/bin/env bash\necho stub\n")
    repro.chmod(0o755)
    _write_text(tmp / "ansible" / "provision_workers.yml", "---\n")
    _write_text(tmp / "nix" / "pins.nix", "{ }\n")
    _write_text(tmp / "docs" / "process.md", "# Process\n")

def _build_arch_baselines_copied_single_root(tmp: Path, *, ir_sha: str) -> None:
    _symlink(tmp, "cpp")
    _write_text(tmp / "baselines" / "run_baselines.py", "# fixture stub\n")
    copied = {"targets": 10, "classification_errors": 0, "accuracy": 1.0, "eval_method": "copied_oracle_self_check"}
    _write_json(tmp / "reports" / "baselines_4pc.json", {
        "explicit": {"single_root": dict(copied)},
        "cudd_bdd": {"single_root": dict(copied), "all_draws": {}},
        "abc_aig": {"single_root": dict(copied), "cec_verified": True, "all_draws": {}},
        "hand_crafted": {"single_root": dict(copied)},
        "ir_sha256": ir_sha,
    })

def _build_arch_ml_1d_mlp(tmp: Path, *, ir_sha: str) -> None:
    _symlink(tmp, "cpp")
    _write_text(tmp / "ml" / "train_az_sae.py", "import torch.nn as nn\nclass Net(nn.Module):\n    def __init__(self):\n        self.fc = nn.Linear(32, 32)\n")
    _write_json(tmp / "reports" / "train_4pc.json", {
        "val_wld_accuracy": 0.99, "sae_l0": 128.0, "checkpoint_sha256": "a" * 64,
        "sae_eval_split": "validation", "ir_sha256": ir_sha,
    })

def _build_arch_distill_duplicate_candidates(tmp: Path, *, ir_sha: str) -> None:
    _symlink(tmp, "cpp")
    _write_text(tmp / "ml" / "distill_ir.py", "# fixture stub, filters turn == Side.black\n")
    _write_json(tmp / "reports" / "distill_4pc.json", {
        "candidates": [{"id": "dup"}, {"id": "dup"}],
        "leakage_ranked": ["dup"],
        "checkpoint_sha256": "b" * 64,
        "ir_sha256": ir_sha,
    })

def _build_arch_cegar_unclosed_t(tmp: Path, *, ir_sha: str) -> None:
    (tmp / "cpp").mkdir(parents=True, exist_ok=True)
    (tmp / "cpp" / "generated").symlink_to(root / "cpp" / "generated", target_is_directory=True)
    _write_text(tmp / "cpp" / "cegar" / "cegar_close.cpp", "// fixture stub, no blacklist\n")
    _write_text(tmp / "cegar" / "hybrid_cegar.py", "# fixture stub\n")
    _write_json(tmp / "reports" / "cegar_4pc.json", {
        "pareto_frontier": [], "unclosed_exits": 3, "states_checked": 14722182,
        "hash_blacklisted_boards": 0, "cegar_passes": 1, "proof_size": 100,
        "ir_sha256": ir_sha,
    })

def _build_arch_cegar_hash_blacklist(tmp: Path, *, ir_sha: str) -> None:
    (tmp / "cpp").mkdir(parents=True, exist_ok=True)
    (tmp / "cpp" / "generated").symlink_to(root / "cpp" / "generated", target_is_directory=True)
    _write_text(tmp / "cpp" / "cegar" / "cegar_close.cpp", "// fixture stub, no blacklist\n")
    _write_text(tmp / "cegar" / "hybrid_cegar.py", "# fixture stub\n")
    _write_json(tmp / "reports" / "cegar_4pc.json", {
        "pareto_frontier": [], "unclosed_exits": 0, "states_checked": 14722182,
        "hash_blacklisted_boards": 7, "cegar_passes": 1, "proof_size": 100,
        "ir_sha256": ir_sha,
    })

def _build_arch_cert_trivial_obligation(tmp: Path, *, ir_sha: str) -> None:
    _symlink(tmp, "cpp")
    _write_text(tmp / "lean" / "CheckersProofs" / "Slice4pc.lean", "-- #print axioms stub\ntheorem placeholder : True := trivial\n")
    _write_json(tmp / "reports" / "cert_4pc.json", {
        "bitwuzla_unsat": True,
        "bitwuzla_obligation": "clear_set_preserves_other_bits",
        "proof_size": 4, "lrat_bytes": 10,
        "lean_witness": {"fortress_ast_size": 2},
        "ir_sha256": ir_sha,
    })

def _build_p08_stubbed_baselines(tmp: Path, *, ir_sha: str) -> None:
    _symlink(tmp, "cpp")
    _write_text(tmp / "baselines" / "run_baselines.py", "#!/usr/bin/env python3\n# fixture stub, no move generator\n")
    _write_json(tmp / "reports" / "baselines_4pc.json", {
        "tb_dump_sha256": "a" * 64,
        "explicit": {"all_draws": {"tablebase_bytes": 14722182, "zstd_compressed_bytes": 514}},
        "cudd_bdd": {"bdd_tool": "dd.cudd", "all_draws": {"bdd_node_count": 14722182}},
        "abc_aig": {"cec_verified": True, "all_draws": {"aig_gate_count": 14722182}},
        "hand_crafted": {"all_draws": {"train_samples": 50}},
        "ir_sha256": ir_sha,
    })

def _build_p08_duplicate_move_gen(tmp: Path, *, ir_sha: str) -> None:
    _symlink(tmp, "cpp")
    _write_text(tmp / "baselines" / "run_baselines.py", "def _stepTarget(d, sq):\n    return sq\n")
    _write_json(tmp / "reports" / "baselines_4pc.json", {
        "tb_dump_sha256": "a" * 64,
        "explicit": {"all_draws": {"tablebase_bytes": 14722182, "zstd_compressed_bytes": 600000}},
        "cudd_bdd": {"bdd_tool": "dd.cudd", "all_draws": {"bdd_node_count": 100000}},
        "abc_aig": {"cec_verified": True, "all_draws": {"aig_gate_count": 90000}},
        "hand_crafted": {"all_draws": {"train_samples": 200000}},
        "ir_sha256": ir_sha,
    })

def _build_p09_synthetic_ml(tmp: Path, *, ir_sha: str) -> None:
    _symlink(tmp, "cpp")
    _write_text(tmp / "ml" / "train_az_sae.py", "# fixture stub\n")
    _write_json(tmp / "reports" / "train_4pc.json", {
        "val_wld_accuracy": 1.0,
        "sae_l0": 128.0,
        "checkpoint_sha256": "b" * 64,
        "dataset_source": "synthetic_random",
        "num_train_states": 128,
        "class_counts": {"win": 128, "loss": 0, "draw": 0},
        "param_l2_delta": 0.0,
        "sae_reconstruction_mse_delta": 0.0,
        "ir_sha256": ir_sha,
    })

def _build_p10_checkpoint_mismatch(tmp: Path, *, ir_sha: str) -> None:
    _symlink(tmp, "cpp")
    _write_text(tmp / "ml" / "distill_ir.py", "# fixture stub\n")
    _write_json(tmp / "reports" / "train_4pc.json", {"checkpoint_sha256": "real_checkpoint_hash"})
    _write_json(tmp / "reports" / "distill_4pc.json", {
        "candidates": [{"id": "c1", "lean_validated": True}, {"id": "c2", "lean_validated": False}],
        "leakage_ranked": ["c1"],
        "checkpoint_sha256": "different_checkpoint_hash",
        "ir_sha256": ir_sha,
    })

def _build_p11_sampled_cegar(tmp: Path, *, ir_sha: str) -> None:
    _symlink(tmp, "cpp")
    _write_text(tmp / "cegar" / "hybrid_cegar.py", "# fixture stub\n")
    _write_json(tmp / "reports" / "cegar_4pc.json", {
        "states_checked": 14722182,
        "unclosed_exits": 0,
        "exit_boundary_sample_cap": 20000,
        "pareto_frontier": [{
            "candidate_id": "distilled_latent_613",
            "boards_in_F_final": 4157257,
            "exit_boundary_states_examined": 20000,
            "unresolved_exits": 0,
        }],
        "ir_sha256": ir_sha,
    })

def _build_p12_vacuous_witness(tmp: Path, *, ir_sha: str) -> None:
    _symlink(tmp, "cpp")
    _symlink(tmp, "lean")
    _write_json(tmp / "reports" / "cert_4pc.json", {
        "bitwuzla_unsat": True,
        "bitwuzla_obligation": "clear_set_preserves_other_bits",
        "lrat_bytes": 8005,
        "proof_size": 4,
        "lean_witness": {"fortress_ast_size": 2, "policy_ast_size": 1, "tablebase_size": 1, "proof_size": 4},
        "ir_sha256": ir_sha,
    })

def _build_hyp_model_pixel_cnn(tmp: Path, *, ir_sha: str) -> None:
    _symlink(tmp, "cpp")
    _write_text(tmp / "baselines" / "ckr_bridge.py", "# fixture stub\n")
    _write_text(tmp / "ml" / "train_az_sae.py",
                 "import torch.nn as nn\nclass PixelResNet(nn.Module):\n    def __init__(self):\n        self.conv = nn.Conv2d(8, 64, 3)\n")
    (tmp / "ml" / "train_4pc_checkpoint.npz").write_bytes(b"0" * 400000)
    _write_json(tmp / "reports" / "train_4pc.json", {
        "model_architecture": "pixel_resnet",
        "checkpoint_bytes": 400000,
        "val_wld_accuracy": 0.99,
        "sae_eval_split": "validation",
        "sae_reconstruction_mse_delta": -1.0,
        "ir_sha256": ir_sha,
    })

def _build_hyp_distill_unstratified(tmp: Path, *, ir_sha: str) -> None:
    _symlink(tmp, "cpp")
    _write_text(tmp / "ml" / "distill_ir.py", "# fixture stub\n")
    _write_json(tmp / "reports" / "distill_4pc.json", {
        "strata": [{
            "bm": 2, "bk": 0, "wm": 2, "wk": 0, "piece_count": 4,
            "candidates": [{
                "bitboard_expr": {}, "policy_expr": {}, "lean_validated": True, "legal_move_rate": 0.8,
            }],
        }],
        "strata_count": 1,
        "lean_validated": True,
        "ir_sha256": ir_sha,
    })

def _build_hyp_distill_hardcoded_regions(tmp: Path, *, ir_sha: str) -> None:
    """Otherwise-fully-passing `reports/distill_4pc.json` (the real
    committed report, copied verbatim) paired with an `ml/distill_ir.py`
    that still defines the deleted hardcoded `REGIONS` board-geometry
    literal -- proves `HARDCODED_DISTILL_VOCAB_RE` is what rejects this
    fixture, not an unrelated missing field."""
    _symlink(tmp, "cpp")
    _write_text(tmp / "reports" / "distill_4pc.json", (root / "reports" / "distill_4pc.json").read_text(encoding="utf-8"))
    _write_text(tmp / "reports" / "train_4pc.json", (root / "reports" / "train_4pc.json").read_text(encoding="utf-8"))
    _write_text(tmp / "contracts" / "hyp_schema.json", (root / "contracts" / "hyp_schema.json").read_text(encoding="utf-8"))
    _write_text(tmp / "ml" / "distill_ir.py", "REGIONS = {\"center\": 0x00000000}\n")

def _build_hyp_cegar_bad_witness(tmp: Path, *, ir_sha: str) -> None:
    (tmp / "cpp").mkdir(parents=True, exist_ok=True)
    (tmp / "cpp" / "generated").symlink_to(root / "cpp" / "generated", target_is_directory=True)
    _write_text(tmp / "cpp" / "cegar" / "cegar_close.cpp", "// firstLegalJump firstLegalMoveFrom orElse\n")
    _write_json(tmp / "reports" / "cegar_4pc.json", {
        "bottom_up_stratified": True,
        "policy_combinators_supported": True,
        "excluded_boards": 0,
        "unclosed_exits": 0,
        "closing_T_fully_verified": True,
        "candidate_points": [{"candidate_id": "x", "policy_supported": False}],
        "ir_sha256": ir_sha,
    })
    _write_json(tmp / "reports" / "witness_4pc.json", {"witness_piece_count": 3})

def _build_hyp_disk_estimated(tmp: Path) -> None:
    schema_src = (root / "contracts" / "hyp_schema.json").read_text(encoding="utf-8")
    _write_text(tmp / "contracts" / "hyp_schema.json", schema_src)
    _write_text(tmp / "lean" / "CheckersProofs" / "Slice4pc.lean", "-- #print axioms stub\ntheorem placeholder : True := trivial\n")
    bad_slice = {
        "measurement_method": "estimated",
        "hybrid_coverage_fraction": 1.0,
        "explicit_raw_bytes": 1000, "explicit_zstd_bytes": 100,
        "cudd_bdd_bytes": 100, "abc_aig_bytes": 100,
        "hand_crafted_plus_repair_bytes": 100, "hybrid_proof_plus_lrat_bytes": 100,
        "bitwuzla_unsat_seconds": 1.0, "lrat_bytes": 100,
    }
    _write_json(tmp / "reports" / "disk_comparison_4pc.json", {
        "disk_comparison_complete": True,
        "slices": {"4pc_all_draws": dict(bad_slice), "4pc_single_root_10": dict(bad_slice)},
    })

def _build_hyp_disk_partial_coverage(tmp: Path) -> None:
    schema_src = (root / "contracts" / "hyp_schema.json").read_text(encoding="utf-8")
    _write_text(tmp / "contracts" / "hyp_schema.json", schema_src)
    _write_text(tmp / "lean" / "CheckersProofs" / "Slice4pc.lean", "-- #print axioms stub\ntheorem placeholder : True := trivial\n")
    partial_slice = {
        "measurement_method": "measured",
        "hybrid_coverage_fraction": 0.001,
        "explicit_raw_bytes": 1000, "explicit_zstd_bytes": 100,
        "cudd_bdd_bytes": 100, "abc_aig_bytes": 100,
        "hand_crafted_plus_repair_bytes": 100, "hybrid_proof_plus_lrat_bytes": 100,
        "bitwuzla_unsat_seconds": 1.0, "lrat_bytes": 100,
    }
    _write_json(tmp / "reports" / "disk_comparison_4pc.json", {
        "disk_comparison_complete": True,
        "slices": {"4pc_all_draws": dict(partial_slice), "4pc_single_root_10": dict(partial_slice)},
    })

# --- chk-550 full-4pc-cert validator (reports/full_4pc_lean_cert.json:
# 41/41 material strata + 10/10 sr10 openings, zero sorryAx/native_decide,
# hybrid_coverage_fraction == 1.0 on both slices, ir_sha256 lock) -----------
def check_full_4pc_cert(root: Path) -> None:
    if not require_files("full_4pc_cert_files", [
        "reports/full_4pc_lean_cert.json",
        "lean/CheckersProofs/Full4pcCore.lean",
        "lean/CheckersProofs/SingleRoot10.lean",
        "lean/CheckersProofs/Slice4pc.lean",
    ], root=root):
        return
    try:
        data = json.loads((root / "reports" / "full_4pc_lean_cert.json").read_text(encoding="utf-8"))
    except Exception as e:
        fail("full_4pc_cert_json", f"invalid JSON in reports/full_4pc_lean_cert.json: {e}")
        return
    pass_("full_4pc_cert_json")
    ir_sha = current_ir_sha256(root)
    slices = data.get("slices", {})
    s_all = slices.get("4pc_all_draws", {})
    s_sr10 = slices.get("4pc_single_root_10", {})
    problems = []
    if not ir_sha or data.get("ir_sha256") != ir_sha:
        problems.append(f"ir_sha256={data.get('ir_sha256')!r} does not match locked cpp/generated/checkers_ir.sha256 ({ir_sha!r})")
    if data.get("axioms_clean") is not True:
        problems.append(f"axioms_clean={data.get('axioms_clean')!r} != true")
    if data.get("zero_sorryAx") is not True:
        problems.append(f"zero_sorryAx={data.get('zero_sorryAx')!r} != true")
    if data.get("zero_native_decide") is not True:
        problems.append(f"zero_native_decide={data.get('zero_native_decide')!r} != true")
    if s_all.get("strata_covered") != 41 or s_all.get("strata_total") != 41:
        problems.append(f"4pc_all_draws strata_covered/strata_total={s_all.get('strata_covered')!r}/{s_all.get('strata_total')!r} != 41/41")
    if s_sr10.get("roots_covered") != 10 or s_sr10.get("roots_total") != 10:
        problems.append(f"4pc_single_root_10 roots_covered/roots_total={s_sr10.get('roots_covered')!r}/{s_sr10.get('roots_total')!r} != 10/10")
    covs: dict[str, object] = {}
    for slice_name, s in (("4pc_all_draws", s_all), ("4pc_single_root_10", s_sr10)):
        cov = s.get("hybrid_coverage_fraction")
        covs[slice_name] = cov
        if not (isinstance(cov, (int, float)) and not isinstance(cov, bool) and cov == 1.0):
            problems.append(f"slices.{slice_name}.hybrid_coverage_fraction={cov!r} != 1.0")
    if problems:
        fail("full_4pc_cert_manifest", "; ".join(problems))
        return
    pass_("full_4pc_cert_manifest")
    if not check_lean_source_clean("full_4pc_cert_lean_clean", [
        "lean/CheckersProofs/Full4pcCore.lean",
        "lean/CheckersProofs/SingleRoot10.lean",
        "lean/CheckersProofs/Slice4pc.lean",
    ], root=root):
        return
    if not run_lake_build("full_4pc_cert_lake_build_core", "CheckersProofs.Full4pcCore", root=root):
        return
    if not run_lake_build("full_4pc_cert_lake_build_sr10", "CheckersProofs.SingleRoot10", root=root):
        return
    check_hyp_disk(root)
    if not ok:
        return
    check_p12(root)
    if not ok:
        return
    run_against_fixture("hyp_disk_partial_coverage", _build_hyp_disk_partial_coverage, check_hyp_disk)
    partial_coverage_rejected = bool(checks.get("gate_selfcheck_hyp_disk_partial_coverage", {}).get("ok"))
    if not partial_coverage_rejected:
        return
    surfaced.update({
        "hybrid_coverage_fraction": min(float(covs["4pc_all_draws"]), float(covs["4pc_single_root_10"])),
        "hyp_disk_partial_coverage": partial_coverage_rejected,
    })


# --- chk-f8f smt-cert validator: lake exe codegen_cli --emit-smt against
# reports/witness_4pc.json, bitwuzla unsat on all four alternating-closure
# obligations (initiation/safety/black_closure/white_closure), plus
# lower_stratum_hits == 0 and witness_piece_count == 4 on the witness
# itself (`glossary.md`'s `hybrid-proof`/`alternating-closure`). -------------
def check_smt_cert(root: Path) -> None:
    if not require_files("smt_cert_witness", ["reports/witness_4pc.json"], root=root):
        return
    witness_path = root / "reports" / "witness_4pc.json"
    try:
        witness = json.loads(witness_path.read_text(encoding="utf-8"))
    except Exception as e:
        fail("smt_cert_witness_json", f"invalid JSON in reports/witness_4pc.json: {e}")
        return
    pass_("smt_cert_witness_json")
    lower_stratum_hits = witness.get("lower_stratum_hits")
    witness_piece_count = witness.get("witness_piece_count")
    with tempfile.TemporaryDirectory() as tmp:
        emit = subprocess.run(
            ["lake", "exe", "codegen_cli", "--emit-smt", str(witness_path.resolve()), tmp],
            cwd=root / "lean", capture_output=True, text=True,
        )
        if emit.returncode != 0:
            fail("smt_cert_emit", (emit.stdout + emit.stderr)[-800:])
            return
        pass_("smt_cert_emit")
        obligation_unsat: dict[str, bool] = {}
        for name in ("initiation", "safety", "black_closure", "white_closure"):
            smt_path = Path(tmp) / f"{name}.smt2"
            if not smt_path.exists():
                fail(f"smt_cert_{name}_file", f"missing {smt_path}")
                return
            try:
                bw = subprocess.run(
                    ["bitwuzla", str(smt_path)], capture_output=True, text=True, timeout=300,
                )
            except subprocess.TimeoutExpired:
                fail(f"smt_cert_{name}_bitwuzla", f"bitwuzla timed out on {name}.smt2")
                return
            first_line = bw.stdout.strip().splitlines()[0] if bw.stdout.strip() else ""
            if first_line not in ("sat", "unsat"):
                fail(f"smt_cert_{name}_bitwuzla", f"bitwuzla gave no sat/unsat verdict for {name}.smt2: {(bw.stdout + bw.stderr)[-400:]}")
                return
            obligation_unsat[name] = (first_line == "unsat")
    surfaced.update({
        "initiation_unsat": obligation_unsat["initiation"],
        "safety_unsat": obligation_unsat["safety"],
        "black_closure_unsat": obligation_unsat["black_closure"],
        "white_closure_unsat": obligation_unsat["white_closure"],
        "lower_stratum_hits": lower_stratum_hits,
        "witness_piece_count": witness_piece_count,
    })
    problems = []
    for name in ("initiation", "safety", "black_closure", "white_closure"):
        if not obligation_unsat[name]:
            problems.append(f"{name}.smt2 was not unsat")
    if lower_stratum_hits != 0:
        problems.append(f"lower_stratum_hits={lower_stratum_hits!r} != 0")
    if witness_piece_count != 4:
        problems.append(f"witness_piece_count={witness_piece_count!r} != 4")
    if problems:
        fail("smt_cert_hardened", "; ".join(problems))
        return
    pass_("smt_cert_hardened")



# --- chk-7d3 synth-viper validator: `lean/CheckersSynth`'s `synth_cli`
# builds and self-tests clean, `ml/distill_ir.py` no longer defines any
# duplicated Python `MaskExpr`/`BitboardExpr`/`PolicyExpr` AST evaluator,
# the committed `reports/distill_4pc.json` carries real VIPER-weighted/
# attention-edge/NN-policy/lean-validated provenance, and the existing
# `sfe-distill` hardened validator still passes against that same report
# (never a second, independently-drifting copy of those checks). ---------
SYNTH_VIPER_BANNED_RE = [
    r"^\s*class\s+MaskExpr\b",
    r"^\s*class\s+BitboardExpr\b",
    r"^\s*class\s+PolicyExpr\b",
    r"^\s*def\s+bexpr_from_json\s*\(",
    r"^\s*def\s+validate_in_lean\s*\(",
]

def check_synth_viper(root: Path) -> None:
    build = subprocess.run(
        ["lake", "build", "CheckersSynth", "synth_cli"],
        cwd=root / "lean", capture_output=True, text=True,
    )
    if build.returncode != 0:
        fail("synth_cli_ok", (build.stdout + build.stderr)[-800:])
    else:
        self_test = subprocess.run(
            ["lake", "exe", "synth_cli", "--self-test"],
            cwd=root / "lean", capture_output=True, text=True,
        )
        if self_test.returncode != 0 or "self-test ok" not in self_test.stdout:
            fail("synth_cli_ok", (self_test.stdout + self_test.stderr)[-800:])
        else:
            pass_("synth_cli_ok", self_test.stdout.strip())

    distill_ir_path = root / "ml" / "distill_ir.py"
    if not distill_ir_path.exists():
        fail("python_ast_deleted", "missing ml/distill_ir.py")
    else:
        distill_ir_txt = distill_ir_path.read_text(encoding="utf-8")
        hits = [pat for pat in SYNTH_VIPER_BANNED_RE if re.search(pat, distill_ir_txt, re.M)]
        if hits:
            fail("python_ast_deleted", f"ml/distill_ir.py still defines a duplicated AST evaluator: {hits}")
        else:
            pass_("python_ast_deleted", "zero duplicated MaskExpr/BitboardExpr/PolicyExpr evaluators")

    distill_json_path = root / "reports" / "distill_4pc.json"
    report_fields = ("viper_weighted", "nn_policy_distilled", "lean_validated")
    if not distill_json_path.exists():
        for field in report_fields:
            fail(field, "missing reports/distill_4pc.json")
    else:
        try:
            distill = json.loads(distill_json_path.read_text(encoding="utf-8"))
        except Exception as e:
            for field in report_fields:
                fail(field, f"invalid JSON in reports/distill_4pc.json: {e}")
        else:
            for field in report_fields:
                if distill.get(field) is True:
                    pass_(field)
                else:
                    fail(field, f"reports/distill_4pc.json {field}={distill.get(field)!r} != true")

    check_sfe_distill(root)


# --- chk-e51 generic-sfe validator: `lean/GenericSFE/` stays
# domain-agnostic, `GenericSFE`/`CheckersSynth`/`synth_cli` build and
# self-test clean, `cegar/hybrid_cegar.py`'s hand-coded policy-variant
# tables are gone for good, `cpp/cegar/cegar_close.cpp`'s CEGIS feedback
# reverse-BFS is an exact fixpoint (never a bounded hop cap), and
# `reports/distill_4pc.json` carries real GenericSFE per-piece transcoder
# grounding + disjoint held-out evaluation fields. ------------------------
GENERIC_SFE_FORBIDDEN_DOMAIN_RE = re.compile(r"\bCheckersCore\b|\bCheckersProofs\b|\bCheckersSynth\b")


def check_generic_sfe(root: Path) -> None:
    """chk-e51: never a second, independently-drifting copy of
    `check_synth_viper`'s or `check_recurrent_sae`'s own validation --
    both are run as part of this check too."""
    sfe_dir = root / "lean" / "GenericSFE"
    sfe_files = sorted(sfe_dir.glob("*.lean")) if sfe_dir.exists() else []
    if not sfe_files:
        fail("generic_sfe_isolated", "missing lean/GenericSFE/*.lean")
    else:
        hits = [p.name for p in sfe_files if GENERIC_SFE_FORBIDDEN_DOMAIN_RE.search(p.read_text(encoding="utf-8"))]
        if hits:
            fail("generic_sfe_isolated", f"lean/GenericSFE files reference domain code: {hits}")
        else:
            pass_("generic_sfe_isolated", f"{len(sfe_files)} files, zero domain imports")

    build = subprocess.run(
        ["lake", "build", "GenericSFE", "CheckersSynth", "synth_cli"],
        cwd=root / "lean", capture_output=True, text=True,
    )
    if build.returncode != 0:
        fail("generic_sfe_build", (build.stdout + build.stderr)[-800:])
    else:
        self_test = subprocess.run(
            ["lake", "exe", "synth_cli", "--self-test"],
            cwd=root / "lean", capture_output=True, text=True,
        )
        if self_test.returncode != 0 or "self-test ok" not in self_test.stdout:
            fail("generic_sfe_build", (self_test.stdout + self_test.stderr)[-800:])
        else:
            pass_("generic_sfe_build", self_test.stdout.strip())

    cegar_path = root / "cegar" / "hybrid_cegar.py"
    if not cegar_path.exists():
        fail("cegar_heuristics_deleted", "missing cegar/hybrid_cegar.py")
    else:
        cegar_txt = cegar_path.read_text(encoding="utf-8")
        hits = [pat for pat in ("dc_shuttle", "dc_guarded_ite", "rim_pref", "kings_pref") if pat in cegar_txt]
        if hits:
            fail("cegar_heuristics_deleted", f"cegar/hybrid_cegar.py still references deleted heuristics: {hits}")
        else:
            pass_("cegar_heuristics_deleted", "zero dc_shuttle/dc_guarded_ite/rim_pref/kings_pref references")

    close_path = root / "cpp" / "cegar" / "cegar_close.cpp"
    if not close_path.exists():
        fail("reverse_bfs_fixpoint", "missing cpp/cegar/cegar_close.cpp")
    else:
        close_txt = close_path.read_text(encoding="utf-8")
        if re.search(r"hop\s*<\s*32", close_txt):
            fail("reverse_bfs_fixpoint", "cpp/cegar/cegar_close.cpp still has a `hop < 32` bounded loop")
        else:
            pass_("reverse_bfs_fixpoint", "exact CSR reverse-BFS, zero hop cap")

    distill_path = root / "reports" / "distill_4pc.json"
    if not distill_path.exists():
        fail("generic_sfe_distilled", "missing reports/distill_4pc.json")
    else:
        try:
            distill = json.loads(distill_path.read_text(encoding="utf-8"))
        except Exception as e:
            fail("generic_sfe_distilled", f"invalid JSON in reports/distill_4pc.json: {e}")
        else:
            problems = []
            if distill.get("generic_sfe") is not True:
                problems.append(f"generic_sfe={distill.get('generic_sfe')!r} != true")
            if distill.get("held_out_evaluated") is not True:
                problems.append(f"held_out_evaluated={distill.get('held_out_evaluated')!r} != true")
            grounding_mean_f1 = distill.get("grounding_mean_f1")
            if not isinstance(grounding_mean_f1, (int, float)) or isinstance(grounding_mean_f1, bool) or grounding_mean_f1 <= 0:
                problems.append(f"grounding_mean_f1={grounding_mean_f1!r} must be > 0")
            for field in ("held_out_blunder_rate", "nn_held_out_blunder_rate",
                          "held_out_tactical_blunder_rate", "nn_held_out_tactical_blunder_rate"):
                val = distill.get(field)
                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    problems.append(f"{field}={val!r} is not numeric")
            candidates = distill.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                problems.append("missing/empty candidates")
            else:
                with_concepts = [c.get("id") for c in candidates
                                  if isinstance(c.get("grounded_concepts"), list) and c.get("grounded_concepts")]
                if not with_concepts:
                    problems.append("zero candidates have non-empty grounded_concepts")
            if problems:
                fail("generic_sfe_distilled", "; ".join(problems))
            else:
                pass_("generic_sfe_distilled", f"{len(with_concepts)}/{len(candidates)} candidates grounded, grounding_mean_f1={grounding_mean_f1}")

    check_synth_viper(root)
    check_recurrent_sae(root)


def check_sfe_tablebase_blind(root: Path) -> None:
    """chk-eab: proves `GenericSFE` synthesis stays tablebase-blind end to
    end -- `GenericSFE.Algebra`'s `NnSample`/`ActionScore` carry no
    `targetSafe`/`isSafe` oracle-labeled field, `reports/distill_4pc.json`
    records the NN-only `synthesis_signal` plus real policy-leaf counts
    (`fallback_chain_leaves`/`grounded_mask_leaves`), `reports/
    sfe_expressivity_4pc.json` carries the real `synth_cli
    --check-expressivity` 2Kv2K/2Kv1K1M bank-reachability verdict, and
    `check_generic_sfe`'s own hardened validation still passes (never a
    second, independently-drifting copy of it)."""
    algebra_path = root / "lean" / "GenericSFE" / "Algebra.lean"
    if not algebra_path.exists():
        fail("sfe_tablebase_blind_algebra", "missing lean/GenericSFE/Algebra.lean")
    else:
        txt = algebra_path.read_text(encoding="utf-8")
        hits = [pat for pat in (r"\btargetSafe\b", r"\bisSafe\b") if re.search(pat, txt)]
        if hits:
            fail("sfe_tablebase_blind_algebra", f"lean/GenericSFE/Algebra.lean still carries an oracle-labeled field: {hits}")
        else:
            pass_("sfe_tablebase_blind_algebra", "NnSample/ActionScore carry zero targetSafe/isSafe fields")

    distill_path = root / "reports" / "distill_4pc.json"
    if not distill_path.exists():
        fail("sfe_tablebase_blind_distill", "missing reports/distill_4pc.json")
    else:
        try:
            distill = json.loads(distill_path.read_text(encoding="utf-8"))
        except Exception as e:
            fail("sfe_tablebase_blind_distill", f"invalid JSON in reports/distill_4pc.json: {e}")
        else:
            problems = []
            if distill.get("synthesis_signal") != "nn_only":
                problems.append(f"synthesis_signal={distill.get('synthesis_signal')!r} != 'nn_only'")
            for field in ("fallback_chain_leaves", "grounded_mask_leaves"):
                val = distill.get(field)
                if not isinstance(val, (int, float)) or isinstance(val, bool) or val < 0:
                    problems.append(f"{field}={val!r} must be a non-negative policy-leaf count")
            for field in ("f1_lift_vs_trivial", "decision_turn_grounding_mean_f1"):
                val = distill.get(field)
                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    problems.append(f"{field}={val!r} is not numeric")
            if problems:
                fail("sfe_tablebase_blind_distill", "; ".join(problems))
            else:
                pass_(
                    "sfe_tablebase_blind_distill",
                    f"synthesis_signal=nn_only, fallback_chain_leaves={distill.get('fallback_chain_leaves')}, "
                    f"grounded_mask_leaves={distill.get('grounded_mask_leaves')}",
                )

    expr_path = root / "reports" / "sfe_expressivity_4pc.json"
    if not expr_path.exists():
        fail("sfe_expressivity_recorded", "missing reports/sfe_expressivity_4pc.json")
    else:
        try:
            expr = json.loads(expr_path.read_text(encoding="utf-8"))
        except Exception as e:
            fail("sfe_expressivity_recorded", f"invalid JSON in reports/sfe_expressivity_4pc.json: {e}")
        else:
            strata = expr.get("strata")
            labels = {s.get("stratum") for s in strata} if isinstance(strata, list) else set()
            problems = []
            if expr.get("ok") is not True:
                problems.append(f"ok={expr.get('ok')!r} != true")
            if not {"2Kv2K", "2Kv1K1M"} <= labels:
                problems.append(f"strata missing required 2Kv2K/2Kv1K1M bank-reachability verdicts, got: {sorted(labels)}")
            if problems:
                fail("sfe_expressivity_recorded", "; ".join(problems))
            else:
                pass_("sfe_expressivity_recorded", f"{len(labels)} bank-reachability strata verdicts recorded")

    before = set(checks.keys())
    check_generic_sfe(root)
    generic_sfe_ok = all(checks[k].get("ok") for k in set(checks.keys()) - before)

    surfaced["tablebase_blind_sfe"] = bool(
        checks.get("sfe_tablebase_blind_algebra", {}).get("ok") is True
        and checks.get("sfe_tablebase_blind_distill", {}).get("ok") is True
        and generic_sfe_ok
    )
    surfaced["expressivity_checked"] = checks.get("sfe_expressivity_recorded", {}).get("ok") is True


# --- Always-on Stratum 0 checks ----------------------------------------------
inv_path = root / ".exophial" / "invariants.ir.json"
glossary_path = root / "glossary.md"
if not inv_path.exists():
    fail("invariants_registry", "missing .exophial/invariants.ir.json")
else:
    try:
        inv = json.loads(inv_path.read_text(encoding="utf-8"))
        ids = [r["id"] for r in inv.get("records", [])]
        if not ids or not all(re.match(r"^CHK-[0-9]{3}$", i) for i in ids):
            fail("invariants_registry", f"invalid CHK ids: {ids}")
        else:
            pass_("invariants_registry", f"{len(ids)} invariants")
    except Exception as e:
        fail("invariants_registry", str(e))

if not glossary_path.exists():
    fail("glossary", "missing glossary.md")
else:
    glossary_text = glossary_path.read_text(encoding="utf-8")
    terms = re.findall(r"^\|\s*`([a-z0-9-]+)`\s*\|", glossary_text, re.M)
    if len(terms) < 6:
        fail("glossary", f"too few glossary terms: {len(terms)}")
    else:
        pass_("glossary", f"{len(terms)} terms")

# --- Always-on Stratum 2 checks (when Lean files exist) ----------------------
inv_lean = root / "lean" / "CheckersCore" / "Invariant.lean"
if inv_lean.exists():
    txt = inv_lean.read_text(encoding="utf-8")
    if re.search(r"^\s*import\s+CheckersCore\.Transition\b", txt, re.M):
        fail("stratum2_invariant_independence", "Invariant.lean must not import CheckersCore.Transition")
    else:
        pass_("stratum2_invariant_independence")

lean_files = sorted((root / "lean").rglob("*.lean"))
domain_lean = [p for p in lean_files if p.name != "lakefile.lean"]
if domain_lean:
    sorry_hits = []
    for p in domain_lean:
        t = re.sub(r"/-.*?-/", "", p.read_text(encoding="utf-8"), flags=re.S)
        t = re.sub(r"--.*", "", t)
        if re.search(r"\bsorry\b", t):
            sorry_hits.append(str(p.relative_to(root)))
    if sorry_hits:
        fail("no_sorry", f"sorry found in: {', '.join(sorry_hits)}")
    else:
        pass_("no_sorry", f"{len(domain_lean)} lean files clean")

    if not target:
        run_lake_build("lake_build")
else:
    pass_("lean_bootstrap", "pre-code BOOT state (0 domain .lean files)")

# --- Always-on Stratum 3 IR hash lock (when generated artifacts exist) -------
gen_cuh = root / "cpp" / "generated" / "checkers_ir.cuh"
hash_file = root / "cpp" / "generated" / "checkers_ir.sha256"
if gen_cuh.exists() or hash_file.exists():
    if not (gen_cuh.exists() and hash_file.exists()):
        fail("ir_hash_lock", "both checkers_ir.cuh and checkers_ir.sha256 must exist")
    else:
        actual = hashlib.sha256(gen_cuh.read_bytes()).hexdigest()
        expected = hash_file.read_text(encoding="utf-8").strip().split()[0]
        if actual != expected:
            fail("ir_hash_lock", f"mismatch: actual={actual} expected={expected}")
        else:
            pass_("ir_hash_lock", actual[:16])

# --- Per-pebble acceptance checks (p01..p22) ---------------------------------
if target == "p01":
    if require_regex(
        "p01_state_types",
        "lean/CheckersCore/State.lean",
        [r"\binductive\s+Side\b", r"\bstructure\s+BoardState\b", r"\bstructure\s+AtomicMove\b", r"\bdef\s+ValidState\b", r"\bdef\s+isLoss\b"],
    ):
        run_lake_build("p01_lake_build", "CheckersCore.State")
elif target == "p02":
    if require_regex(
        "p02_invariant_defs",
        "lean/CheckersCore/Invariant.lean",
        [r"\bBitboardExpr\b", r"\bPolicyExpr\b", r"\bHybridProof\b", r"\bInitiation\b", r"\bSafety\b", r"\bBlackClosure\b", r"\bWhiteClosure\b"],
    ):
        run_lake_build("p02_lake_build", "CheckersCore.Invariant")
elif target == "p03":
    if require_regex(
        "p03_transition_defs",
        "lean/CheckersCore/Transition.lean",
        [r"\bdef\s+hasAnyJump\b", r"\bdef\s+isLegal\b", r"\bdef\s+apply\b"],
    ):
        run_lake_build("p03_lake_build", "CheckersCore.Transition")
elif target == "p04a":
    if require_regex(
        "p04a_reachability",
        "lean/CheckersCore/Reachability.lean",
        [r"\btheorem\b"],
    ):
        run_lake_build("p04a_lake_build", "CheckersCore.Reachability")
elif target == "p04b":
    if require_regex(
        "p04b_perft",
        "lean/CheckersCore/Perft.lean",
        [r"\bperft\b", r"\btheorem\b"],
    ):
        run_lake_build("p04b_lake_build", "CheckersCore.Perft")
elif target == "p04c":
    if require_regex(
        "p04c_theorems",
        "lean/CheckersCore/Theorems.lean",
        [r"\btheorem\b", r"\bValidState\b", r"#print axioms"],
    ):
        if run_lake_build("p04c_lake_build", "CheckersCore.Theorems"):
            ax = subprocess.run(
                ["lake", "env", "lean", "CheckersCore/Theorems.lean"],
                cwd=root / "lean",
                capture_output=True,
                text=True,
            )
            out = ax.stdout + ax.stderr
            if ax.returncode != 0 or "sorryAx" in out or "depends on axioms" not in out:
                fail("p04c_axioms", out[-800:])
            else:
                pass_("p04c_axioms")
elif target == "p04":
    if require_regex(
        "p04_theorems",
        "lean/CheckersCore/Theorems.lean",
        [r"\btheorem\b", r"#print axioms"],
    ):
        if run_lake_build("p04_lake_build", "CheckersCore.Theorems"):
            ax = subprocess.run(
                ["lake", "env", "lean", "CheckersCore/Theorems.lean"],
                cwd=root / "lean",
                capture_output=True,
                text=True,
            )
            out = ax.stdout + ax.stderr
            if ax.returncode != 0 or "sorryAx" in out or "depends on axioms" not in out:
                fail("p04_axioms", out[-800:])
            else:
                pass_("p04_axioms")
elif target == "p05":
    if require_files("p05_codegen_files", ["lean/CheckersCore/Codegen.lean", "cpp/generated/checkers_ir.cuh", "cpp/generated/checkers_ir.sha256"]):
        run_lake_build("p05_lake_build", "CheckersCore.Codegen")
elif target == "p06":
    require_files("p06_fleet_files", ["ansible/provision_workers.yml", "ansible/inventory.yml", "scripts/fleet_dispatch.py"])
elif target == "p07":
    require_files("p07_retrograde_4pc", ["cpp/retrograde/solve_tb.cu", "reports/slices_4pc.json"])
    require_json_keys("p07_manifest_json", "reports/slices_4pc.json", ["piece_count", "all_draws_count", "single_root_openings", "ir_sha256"], require_ir_sha=True, min_int={"all_draws_count": 10000})
elif target == "p08":
    check_p08(root)
elif target == "p09":
    check_p09(root)
elif target == "p10":
    check_p10(root)
elif target == "p11":
    check_p11(root)
elif target == "p12":
    check_p12(root)
elif target == "p13":
    require_slice_report_json("p13_slices_6pc", "reports/slices_6pc.json", piece_count=6, min_all_draws=1000000)
elif target == "p14":
    require_json_keys("p14_baselines_6pc", "reports/baselines_6pc.json", ["explicit", "cudd_bdd", "abc_aig", "hand_crafted", "ir_sha256"], require_ir_sha=True)
elif target == "p15a":
    require_json_keys("p15a_train_6pc", "reports/train_6pc.json", ["val_wld_accuracy", "sae_l0", "checkpoint_sha256", "ir_sha256"], require_ir_sha=True)
elif target == "p15b":
    require_cegar_report_json("p15b_cegar_6pc", "reports/cegar_6pc.json", min_states=1000000, extra_keys=["lookahead_depths"])
elif target == "p15":
    require_cegar_report_json("p15_cegar_6pc", "reports/cegar_6pc.json", min_states=1000000, extra_keys=["lookahead_depths"])
elif target == "p16":
    if require_files("p16_gate_6pc", ["lean/CheckersProofs/Slice6pc.lean", "reports/stage2_gate.json"]):
        if check_lean_source_clean("p16_axioms_clean", ["lean/CheckersProofs/Slice6pc.lean"]):
            if run_lake_build("p16_lake_build", "CheckersProofs.Slice6pc"):
                require_json_keys("p16_gate_json", "reports/stage2_gate.json", ["decision", "proof_size_ratio_vs_bdd", "bitwuzla_max_sec", "ir_sha256"], require_ir_sha=True)
elif target == "p17":
    require_json_keys("p17_slices_8pc", "reports/slices_8pc.json", ["piece_count", "material_slices", "ir_sha256"], require_ir_sha=True, exact_int={"piece_count": 8})
elif target == "p18a":
    require_json_keys("p18a_train_8pc", "reports/train_8pc.json", ["val_wld_accuracy", "sae_l0", "checkpoint_sha256", "ir_sha256"], require_ir_sha=True)
elif target == "p18b":
    require_cegar_report_json("p18b_cegar_8pc", "reports/cegar_8pc.json", min_states=0, extra_keys=["smt_iterations"])
elif target == "p18":
    require_cegar_report_json("p18_cegar_8pc", "reports/cegar_8pc.json", min_states=0, extra_keys=["smt_iterations"])
elif target == "p19a":
    require_json_keys("p19a_baselines_8pc", "reports/baselines_8pc.json", ["explicit", "cudd_bdd", "abc_aig", "hand_crafted", "ir_sha256"], require_ir_sha=True)
elif target == "p19b":
    if require_files("p19b_cert_8pc", ["lean/CheckersProofs/Slice8pc.lean", "reports/cert_8pc.json"]):
        if check_lean_source_clean("p19b_axioms_clean", ["lean/CheckersProofs/Slice8pc.lean"]):
            if run_lake_build("p19b_lake_build", "CheckersProofs.Slice8pc"):
                require_json_keys("p19b_cert_json", "reports/cert_8pc.json", ["bitwuzla_unsat", "proof_size", "lrat_bytes", "ir_sha256"], require_ir_sha=True)
elif target == "p19":
    if require_files("p19_cert_8pc", ["lean/CheckersProofs/Slice8pc.lean", "reports/cert_8pc.json", "reports/baselines_8pc.json"]):
        if check_lean_source_clean("p19_axioms_clean", ["lean/CheckersProofs/Slice8pc.lean"]):
            if run_lake_build("p19_lake_build", "CheckersProofs.Slice8pc"):
                require_json_keys("p19_cert_json", "reports/cert_8pc.json", ["bitwuzla_unsat", "proof_size", "lrat_bytes", "ir_sha256"], require_ir_sha=True)
elif target == "p20":
    require_json_keys("p20_ablations", "reports/ablation_matrix.json", ["lookahead_depths", "targets", "representations", "ir_sha256"], require_ir_sha=True)
elif target == "p21":
    require_json_keys("p21_leakage_audit", "reports/leakage_audit.json", ["feature_support_stats", "cross_slice_transfer", "zero_hash_blacklisting", "ir_sha256"], require_ir_sha=True)
elif target == "p22":
    require_files("p22_repro_bundle", ["scripts/reproduce_all.sh", "reports/tier2_results.md"])
elif target == "arch-core":
    check_arch_core(root)
elif target == "arch-codegen":
    check_arch_codegen(root)
elif target == "arch-retro":
    check_arch_retro(root)
elif target == "arch-fleet":
    check_arch_fleet(root)
elif target == "arch-baselines":
    check_arch_baselines(root)
elif target == "arch-ml":
    check_arch_ml(root)
elif target == "arch-distill":
    check_arch_distill(root)
elif target == "arch-cegar":
    check_arch_cegar(root)
elif target == "arch-cert":
    check_arch_cert(root)
elif target == "hyp-model":
    check_hyp_model(root)
elif target == "hyp-distill":
    check_hyp_distill(root)
elif target == "sfe-distill":
    check_sfe_distill(root)
elif target == "hyp-cegar":
    check_hyp_cegar(root)
elif target == "sfe-cegar":
    check_sfe_cegar(root)
elif target == "hyp-disk":
    check_hyp_disk(root)
elif target == "full-4pc-cert":
    check_full_4pc_cert(root)
elif target == "smt-cert":
    check_smt_cert(root)
elif target == "synth-viper":
    check_synth_viper(root)
elif target == "recurrent-sae":
    check_recurrent_sae(root)
elif target == "generic-sfe":
    check_generic_sfe(root)
elif target == "sfe-tablebase-blind":
    check_sfe_tablebase_blind(root)
elif target == "arch-selfcheck":
    ir_sha = current_ir_sha256()
    if not ir_sha:
        fail("arch_selfcheck_prereq", "cpp/generated/checkers_ir.cuh + .sha256 must be verified before arch-selfcheck can run (P05)")
    else:
        run_against_fixture("arch_core_native_decide", _build_arch_core_native_decide, check_arch_core)
        run_against_fixture("arch_codegen_eval_sideeffect", _build_arch_codegen_eval_sideeffect, check_arch_codegen)
        run_against_fixture("arch_retro_global_leak", _build_arch_retro_global_leak, check_arch_retro)
        run_against_fixture("arch_fleet_missing_markers", _build_arch_fleet_missing_markers, check_arch_fleet)
        run_against_fixture("arch_baselines_copied_single_root", lambda t: _build_arch_baselines_copied_single_root(t, ir_sha=ir_sha), check_arch_baselines)
        run_against_fixture("arch_ml_1d_mlp", lambda t: _build_arch_ml_1d_mlp(t, ir_sha=ir_sha), check_arch_ml)
        run_against_fixture("arch_distill_duplicate_candidates", lambda t: _build_arch_distill_duplicate_candidates(t, ir_sha=ir_sha), check_arch_distill)
        run_against_fixture("arch_cegar_unclosed_t", lambda t: _build_arch_cegar_unclosed_t(t, ir_sha=ir_sha), check_arch_cegar)
        run_against_fixture("arch_cegar_hash_blacklist", lambda t: _build_arch_cegar_hash_blacklist(t, ir_sha=ir_sha), check_arch_cegar)
        run_against_fixture("arch_cert_trivial_obligation", lambda t: _build_arch_cert_trivial_obligation(t, ir_sha=ir_sha), check_arch_cert)
        check_arch_core(root)
        check_arch_codegen(root)
elif target == "gate-selfcheck":
    ir_sha = current_ir_sha256()
    if not ir_sha:
        fail("gate_selfcheck_prereq", "cpp/generated/checkers_ir.cuh + .sha256 must be verified before self-check can run (P05)")
    else:
        run_against_fixture("p08_stubbed_baselines", lambda t: _build_p08_stubbed_baselines(t, ir_sha=ir_sha), check_p08)
        run_against_fixture("p08_duplicate_move_generator", lambda t: _build_p08_duplicate_move_gen(t, ir_sha=ir_sha), check_p08)
        run_against_fixture("p09_synthetic_ml", lambda t: _build_p09_synthetic_ml(t, ir_sha=ir_sha), check_p09)
        run_against_fixture("p10_checkpoint_mismatch", lambda t: _build_p10_checkpoint_mismatch(t, ir_sha=ir_sha), check_p10)
        run_against_fixture("p11_sampled_cegar", lambda t: _build_p11_sampled_cegar(t, ir_sha=ir_sha), check_p11)
        run_against_fixture("p12_vacuous_witness", lambda t: _build_p12_vacuous_witness(t, ir_sha=ir_sha), check_p12)
elif target == "hyp-selfcheck":
    schema_path = root / "contracts" / "hyp_schema.json"
    if not schema_path.exists():
        fail("hyp_selfcheck_schema_exists", "missing contracts/hyp_schema.json")
    else:
        try:
            json.loads(schema_path.read_text(encoding="utf-8"))
            pass_("hyp_selfcheck_schema_valid_json")
        except Exception as e:
            fail("hyp_selfcheck_schema_valid_json", f"invalid JSON in contracts/hyp_schema.json: {e}")
    ir_sha = current_ir_sha256()
    if not ir_sha:
        fail("hyp_selfcheck_prereq", "cpp/generated/checkers_ir.cuh + .sha256 must be verified before hyp-selfcheck can run (P05)")
    else:
        run_against_fixture("hyp_model_pixel_cnn", lambda t: _build_hyp_model_pixel_cnn(t, ir_sha=ir_sha), check_hyp_model)
        run_against_fixture("hyp_distill_unstratified", lambda t: _build_hyp_distill_unstratified(t, ir_sha=ir_sha), check_hyp_distill)
        run_against_fixture("hyp_distill_hardcoded_regions", lambda t: _build_hyp_distill_hardcoded_regions(t, ir_sha=ir_sha), check_hyp_distill)
        run_against_fixture("hyp_cegar_bad_witness", lambda t: _build_hyp_cegar_bad_witness(t, ir_sha=ir_sha), check_hyp_cegar)
        run_against_fixture("hyp_disk_estimated_bytes", _build_hyp_disk_estimated, check_hyp_disk)
        run_against_fixture("hyp_disk_partial_coverage", _build_hyp_disk_partial_coverage, check_hyp_disk)
elif target == "cheese-cegar-atoms":
    script = root / "scripts" / "gate_checks" / "cheese_cegar_atoms.py"
    if not script.exists():
        fail("cheese_cegar_atoms_script_exists", f"missing {script}")
    else:
        proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, cwd=root)
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        result = None
        if lines:
            try:
                result = json.loads(lines[-1])
            except Exception as e:
                fail("cheese_cegar_atoms_json", f"invalid JSON from {script}: {e}; stdout={proc.stdout[-400:]}")
        if result is None and not lines:
            fail("cheese_cegar_atoms_output", f"{script} produced no stdout; stderr={proc.stderr[-400:]}")
        elif result is not None:
            if not isinstance(result, dict) or not isinstance(result.get("ok"), bool):
                fail("cheese_cegar_atoms_shape", f"{script} stdout_json missing boolean 'ok' field: {result!r}")
            else:
                surfaced.update(result)
                if result["ok"]:
                    pass_("cheese_cegar_atoms_ran", f"{script} ok=True")
                else:
                    fail("cheese_cegar_atoms_ran", f"{script} ok=False: {result.get('problems')}")
elif target:
    module_name = target.replace("-", "_")
    module_path = root / "scripts" / "gate_checks" / f"{module_name}.py"
    if not module_path.exists():
        fail("unknown_target", f"unknown --check target: {target}")
    else:
        spec = importlib.util.spec_from_file_location(f"gate_checks.{module_name}", module_path)
        dispatched = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dispatched)
        if not hasattr(dispatched, "run"):
            fail("unknown_target", f"scripts/gate_checks/{module_name}.py has no run(ctx)")
        else:
            dispatched.run(GateCtx())

flat = {"ok": ok, "target": target or "default"}
flat.update(surfaced)
for k, v in checks.items():
    flat[k] = bool(v.get("ok", False))
flat["checks"] = checks
print(json.dumps(flat))
sys.exit(0 if ok else 1)
PYEOF
