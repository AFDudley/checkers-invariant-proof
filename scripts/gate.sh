#!/usr/bin/env bash
# Commit-boundary executable gate for checkers-invariant-proof (docs/process.md).
# Emits one flat JSON object on stdout and exits non-zero on any failure.
# Usage:
#   bash scripts/gate.sh               # default commit-boundary checks
#   bash scripts/gate.sh --check p01   # per-pebble red-before-green acceptance check (p01..p22)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

TARGET_CHECK=""
if [ "${1:-}" = "--check" ] && [ -n "${2:-}" ]; then
  TARGET_CHECK="$2"
fi

python3 - "$TARGET_CHECK" <<'PYEOF'
import hashlib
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
    require_json_keys("p13_slices_6pc", "reports/slices_6pc.json", ["piece_count", "all_draws_count", "single_root_openings", "ir_sha256"], require_ir_sha=True, min_int={"all_draws_count": 1000000})
elif target == "p14":
    require_json_keys("p14_baselines_6pc", "reports/baselines_6pc.json", ["explicit", "cudd_bdd", "abc_aig", "hand_crafted", "ir_sha256"], require_ir_sha=True)
elif target == "p15a":
    require_json_keys("p15a_train_6pc", "reports/train_6pc.json", ["val_wld_accuracy", "sae_l0", "checkpoint_sha256", "ir_sha256"], require_ir_sha=True)
elif target == "p15b":
    require_json_keys("p15b_cegar_6pc", "reports/cegar_6pc.json", ["pareto_frontier", "lookahead_depths", "unclosed_exits", "states_checked", "ir_sha256"], require_ir_sha=True, min_int={"states_checked": 1000000}, exact_int={"unclosed_exits": 0})
elif target == "p15":
    require_json_keys("p15_cegar_6pc", "reports/cegar_6pc.json", ["pareto_frontier", "lookahead_depths", "unclosed_exits", "states_checked", "ir_sha256"], require_ir_sha=True, min_int={"states_checked": 1000000}, exact_int={"unclosed_exits": 0})
elif target == "p16":
    if require_files("p16_gate_6pc", ["lean/CheckersProofs/Slice6pc.lean", "reports/stage2_gate.json"]):
        run_lake_build("p16_lake_build", "CheckersProofs.Slice6pc")
        require_json_keys("p16_gate_json", "reports/stage2_gate.json", ["decision", "proof_size_ratio_vs_bdd", "bitwuzla_max_sec", "ir_sha256"], require_ir_sha=True)
elif target == "p17":
    require_json_keys("p17_slices_8pc", "reports/slices_8pc.json", ["piece_count", "material_slices", "ir_sha256"], require_ir_sha=True)
elif target == "p18a":
    require_json_keys("p18a_train_8pc", "reports/train_8pc.json", ["val_wld_accuracy", "sae_l0", "checkpoint_sha256", "ir_sha256"], require_ir_sha=True)
elif target == "p18b":
    require_json_keys("p18b_cegar_8pc", "reports/cegar_8pc.json", ["pareto_frontier", "smt_iterations", "unclosed_exits", "ir_sha256"], require_ir_sha=True, exact_int={"unclosed_exits": 0})
elif target == "p18":
    require_json_keys("p18_cegar_8pc", "reports/cegar_8pc.json", ["pareto_frontier", "smt_iterations", "unclosed_exits", "ir_sha256"], require_ir_sha=True, exact_int={"unclosed_exits": 0})
elif target == "p19a":
    require_json_keys("p19a_baselines_8pc", "reports/baselines_8pc.json", ["explicit", "cudd_bdd", "abc_aig", "hand_crafted", "ir_sha256"], require_ir_sha=True)
elif target == "p19b":
    if require_files("p19b_cert_8pc", ["lean/CheckersProofs/Slice8pc.lean", "reports/cert_8pc.json"]):
        run_lake_build("p19b_lake_build", "CheckersProofs.Slice8pc")
        require_json_keys("p19b_cert_json", "reports/cert_8pc.json", ["bitwuzla_unsat", "proof_size", "lrat_bytes", "ir_sha256"], require_ir_sha=True)
elif target == "p19":
    if require_files("p19_cert_8pc", ["lean/CheckersProofs/Slice8pc.lean", "reports/cert_8pc.json", "reports/baselines_8pc.json"]):
        run_lake_build("p19_lake_build", "CheckersProofs.Slice8pc")
        require_json_keys("p19_cert_json", "reports/cert_8pc.json", ["bitwuzla_unsat", "proof_size", "lrat_bytes", "ir_sha256"], require_ir_sha=True)
elif target == "p20":
    require_json_keys("p20_ablations", "reports/ablation_matrix.json", ["lookahead_depths", "targets", "representations", "ir_sha256"], require_ir_sha=True)
elif target == "p21":
    require_json_keys("p21_leakage_audit", "reports/leakage_audit.json", ["feature_support_stats", "cross_slice_transfer", "zero_hash_blacklisting", "ir_sha256"], require_ir_sha=True)
elif target == "p22":
    require_files("p22_repro_bundle", ["scripts/reproduce_all.sh", "reports/tier2_results.md"])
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
elif target:
    fail("unknown_target", f"unknown --check target: {target}")

flat = {"ok": ok, "target": target or "default"}
flat.update(surfaced)
for k, v in checks.items():
    flat[k] = bool(v.get("ok", False))
flat["checks"] = checks
print(json.dumps(flat))
sys.exit(0 if ok else 1)
PYEOF
