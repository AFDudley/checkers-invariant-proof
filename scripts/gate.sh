#!/usr/bin/env bash
# Commit-boundary executable gate for checkers-invariant-proof (docs/process.md).
# Emits one flat JSON object on stdout and exits non-zero on any failure.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python3 - <<'PYEOF'
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

root = Path.cwd()
checks = {}
ok = True

def fail(name: str, msg: str) -> None:
    global ok
    ok = False
    checks[name] = {"ok": False, "error": msg}

def pass_(name: str, detail: str = "ok") -> None:
    checks[name] = {"ok": True, "detail": detail}

# --- Stratum 0: Invariants JSON & Glossary presence --------------------------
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

# --- Stratum 2: Invariant.lean independence & zero sorry ---------------------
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

    proc = subprocess.run(["lake", "build"], cwd=root / "lean", capture_output=True, text=True)
    if proc.returncode != 0:
        fail("lake_build", (proc.stdout + proc.stderr)[-800:])
    else:
        pass_("lake_build")

    theorems_lean = root / "lean" / "CheckersCore" / "Theorems.lean"
    if theorems_lean.exists():
        ax = subprocess.run(
            ["lake", "env", "lean", "CheckersCore/Theorems.lean"],
            cwd=root / "lean",
            capture_output=True,
            text=True,
        )
        out = ax.stdout + ax.stderr
        if ax.returncode != 0 or "sorryAx" in out:
            fail("print_axioms", out[-800:])
        else:
            pass_("print_axioms")
else:
    pass_("lean_bootstrap", "pre-code BOOT state (0 domain .lean files)")

# --- Stratum 3: SHA-256 IR hash binding for generated CUDA/C++ ---------------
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

print(json.dumps({"ok": ok, "checks": checks}))
sys.exit(0 if ok else 1)
PYEOF
