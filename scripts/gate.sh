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
import re
import subprocess
import sys
from pathlib import Path

target = sys.argv[1].lower()
root = Path.cwd()
checks = {}
ok = True

def fail(name: str, msg: str) -> None:
    global ok
    ok = False
    checks[name] = {"ok": False, "error": msg}

def pass_(name: str, detail: str = "ok") -> None:
    checks[name] = {"ok": True, "detail": detail}

def require_files(name: str, paths: list[str]) -> bool:
    missing = [p for p in paths if not (root / p).exists()]
    if missing:
        fail(name, f"missing required files: {', '.join(missing)}")
        return False
    pass_(name, f"{len(paths)} files present")
    return True

def require_regex(name: str, rel_path: str, patterns: list[str]) -> bool:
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

def run_lake_build(name: str, module: str | None = None) -> bool:
    cmd = ["lake", "build"] + ([module] if module else [])
    proc = subprocess.run(cmd, cwd=root / "lean", capture_output=True, text=True)
    if proc.returncode != 0:
        fail(name, (proc.stdout + proc.stderr)[-800:])
        return False
    pass_(name, " ".join(cmd))
    return True

def current_ir_sha256() -> str | None:
    h = root / "cpp" / "generated" / "checkers_ir.sha256"
    c = root / "cpp" / "generated" / "checkers_ir.cuh"
    if not (h.exists() and c.exists()):
        return None
    actual = hashlib.sha256(c.read_bytes()).hexdigest()
    expected = h.read_text(encoding="utf-8").strip().split()[0]
    return actual if actual == expected else None

def require_json_keys(name: str, rel_path: str, keys: list[str], *, require_ir_sha: bool = False, min_int: dict[str, int] | None = None, exact_int: dict[str, int] | None = None) -> bool:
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
        ir_sha = current_ir_sha256()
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
    require_files("p08_baselines_4pc", ["baselines/run_baselines.py", "reports/baselines_4pc.json"])
    require_json_keys("p08_baselines_json", "reports/baselines_4pc.json", ["explicit", "cudd_bdd", "abc_aig", "hand_crafted", "ir_sha256"], require_ir_sha=True)
elif target == "p09":
    require_files("p09_resnet_sae", ["ml/train_az_sae.py", "reports/train_4pc.json"])
    require_json_keys("p09_train_json", "reports/train_4pc.json", ["val_wld_accuracy", "sae_l0", "checkpoint_sha256", "ir_sha256"], require_ir_sha=True)
elif target == "p10":
    require_files("p10_distill_ir", ["ml/distill_ir.py", "reports/distill_4pc.json"])
    require_json_keys("p10_distill_json", "reports/distill_4pc.json", ["candidates", "leakage_ranked", "ir_sha256"], require_ir_sha=True)
elif target == "p11":
    require_files("p11_hybrid_cegar", ["cegar/hybrid_cegar.py", "reports/cegar_4pc.json"])
    require_json_keys("p11_cegar_json", "reports/cegar_4pc.json", ["pareto_frontier", "unclosed_exits", "states_checked", "ir_sha256"], require_ir_sha=True, min_int={"states_checked": 100000}, exact_int={"unclosed_exits": 0})
elif target == "p12":
    if require_files("p12_cert_4pc", ["lean/CheckersProofs/Slice4pc.lean", "reports/cert_4pc.json"]):
        run_lake_build("p12_lake_build", "CheckersProofs.Slice4pc")
        require_json_keys("p12_cert_json", "reports/cert_4pc.json", ["bitwuzla_unsat", "proof_size", "lrat_bytes", "ir_sha256"], require_ir_sha=True)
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
elif target:
    fail("unknown_target", f"unknown --check target: {target}")

flat = {"ok": ok, "target": target or "default"}
for k, v in checks.items():
    flat[k] = bool(v.get("ok", False))
flat["checks"] = checks
print(json.dumps(flat))
sys.exit(0 if ok else 1)
PYEOF
