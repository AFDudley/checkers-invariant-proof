#!/usr/bin/env python3
"""--check cheese-cegar-atoms (chk-6e7): emitting probe for `scripts/gate.sh`.

Verifies `cegar/hybrid_cegar.py` no longer carries hand-coded board-geometry
CEGAR-refinement atoms mislabeled as distilled SAE atoms (`RANK_MASKS`,
`COL_MASKS`, `_RIM`, `_DOUBLE_CORNER`, `_CENTER`, `REGIONS`, `whiteJump1Ply`,
`blackJump1Ply`, `captureThreat3Body`, per-square `hasSq`/`noSq` exclusions,
and the dead `certified_lower_strata` witness metadata), that
`build_stratum_atoms` derives its refinement atoms strictly from this
candidate's own `reports/distill_4pc.json` `grounded_concepts` (the same
`_parse_concept_name` GenericSFE base-mask-algebra `build_policy_variants`
already consumes for policy), that `relational_atoms_enabled` is computed
from atoms CEGIS actually *selected* this run (never a static existence
check against the atom library), and that `reports/cegar_4pc.json` /
`reports/witness_4pc.json` cross-report-lock real SHA-256 digests of
`reports/distill_4pc.json`, `ml/train_4pc_checkpoint.npz`, and
`cpp/generated/checkers_ir.cuh`.

Emits exactly one `stdout_json` object of observations and exits 0 iff every
observation it made is affirmatively true -- never a silent pass on a file it
could not read (an unreadable/missing input is a hard failure, not an
omission)."""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HYBRID_CEGAR = ROOT / "cegar" / "hybrid_cegar.py"
CEGAR_REPORT = ROOT / "reports" / "cegar_4pc.json"
WITNESS_REPORT = ROOT / "reports" / "witness_4pc.json"
DISTILL_REPORT = ROOT / "reports" / "distill_4pc.json"
CHECKPOINT = ROOT / "ml" / "train_4pc_checkpoint.npz"
IR_CUH = ROOT / "cpp" / "generated" / "checkers_ir.cuh"

# Named hardcoded board-geometry symbols the request requires deleted.
FORBIDDEN_SYMBOLS = [
    "RANK_MASKS", "COL_MASKS", "_RIM", "_DOUBLE_CORNER", "_DC_A", "_DC_B",
    "_CENTER", "REGIONS", "whiteJump1Ply", "blackJump1Ply", "captureThreat3Body",
    "certified_lower_strata", "lower_certified",
]
FORBIDDEN_PATTERNS = [re.compile(rf"\b{re.escape(sym)}\b") for sym in FORBIDDEN_SYMBOLS]
PER_SQUARE_PATTERN = re.compile(r'f?"(?:has|no)Sq\(')


def fail(problems: list[str], detail: str) -> None:
    problems.append(detail)


def find_function(tree: ast.Module, name: str) -> ast.FunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def main() -> int:
    problems: list[str] = []
    observations: dict[str, object] = {}

    if not HYBRID_CEGAR.exists():
        fail(problems, f"missing {HYBRID_CEGAR}")
        print(json.dumps({"ok": False, "hardcoded_atoms_deleted": False,
                           "distill_hash_locked": False, "problems": problems}))
        return 1
    source = HYBRID_CEGAR.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(HYBRID_CEGAR))
    except SyntaxError as e:
        fail(problems, f"{HYBRID_CEGAR} does not parse: {e}")
        print(json.dumps({"ok": False, "hardcoded_atoms_deleted": False,
                           "distill_hash_locked": False, "problems": problems}))
        return 1

    # (1) Named hardcoded board-geometry symbols/dead metadata gone.
    no_forbidden_symbols = True
    for pat, sym in zip(FORBIDDEN_PATTERNS, FORBIDDEN_SYMBOLS):
        if pat.search(source):
            no_forbidden_symbols = False
            fail(problems, f"forbidden symbol still present in {HYBRID_CEGAR.name}: {sym}")
    no_per_square_atoms = not PER_SQUARE_PATTERN.search(source)
    if not no_per_square_atoms:
        fail(problems, f"per-square hasSq()/noSq() exclusion atoms still present in {HYBRID_CEGAR.name}")
    observations["no_forbidden_symbols"] = no_forbidden_symbols
    observations["no_per_square_atoms"] = no_per_square_atoms

    # (2) build_stratum_atoms derives atoms strictly from grounded_concepts.
    bsa = find_function(tree, "build_stratum_atoms")
    atoms_from_grounded_concepts = False
    if bsa is None:
        fail(problems, "build_stratum_atoms function not found")
    else:
        arg_names = [a.arg for a in bsa.args.args] + [a.arg for a in bsa.args.kwonlyargs]
        body_src = ast.get_source_segment(source, bsa) or ""
        has_param = "grounded_concepts" in arg_names
        calls_parser = "_parse_concept_name(" in body_src
        if not has_param:
            fail(problems, "build_stratum_atoms has no grounded_concepts parameter")
        if not calls_parser:
            fail(problems, "build_stratum_atoms never calls _parse_concept_name (not sourced from grounded_concepts)")
        atoms_from_grounded_concepts = has_param and calls_parser
    observations["atoms_from_grounded_concepts"] = atoms_from_grounded_concepts

    # (3) relational_atoms_enabled computed from atoms actually selected
    # this run (searches for selected_atom_names threading), never a static
    # existence check against the full atom library.
    relational_dynamic = False
    m = re.search(r"relational_atoms_enabled\s*=\s*any\(([\s\S]*?)\)\n(?:\s*\n)?\s*(?:distill_path|report\s*=)",
                  source)
    if m is None:
        fail(problems, "relational_atoms_enabled assignment (any(...) over actually-fired atoms) not found")
    else:
        body = m.group(1)
        relational_dynamic = "selected_atom_names" in body and "startswith" in body
        if not relational_dynamic:
            fail(problems, "relational_atoms_enabled is not computed from selected_atom_names (actual CEGIS firing)")
    if re.search(r'"relational_atoms_enabled"\s*:\s*True\s*,', source):
        relational_dynamic = False
        fail(problems, "relational_atoms_enabled is hardcoded to True in the report dict literal")
    observations["relational_atoms_dynamic"] = relational_dynamic

    hardcoded_atoms_deleted = bool(
        no_forbidden_symbols and no_per_square_atoms and atoms_from_grounded_concepts and relational_dynamic
    )

    # (4)/(5) cross-report SHA-256 locks.
    distill_hash_locked = True
    for path in (CEGAR_REPORT, WITNESS_REPORT, DISTILL_REPORT, CHECKPOINT, IR_CUH):
        if not path.exists():
            fail(problems, f"missing required artifact: {path}")
            distill_hash_locked = False
    if distill_hash_locked:
        try:
            cegar_data = json.loads(CEGAR_REPORT.read_text(encoding="utf-8"))
        except Exception as e:
            fail(problems, f"invalid JSON in {CEGAR_REPORT}: {e}")
            cegar_data = {}
            distill_hash_locked = False
        try:
            witness_data = json.loads(WITNESS_REPORT.read_text(encoding="utf-8"))
        except Exception as e:
            fail(problems, f"invalid JSON in {WITNESS_REPORT}: {e}")
            witness_data = {}
            distill_hash_locked = False

        actual_distill_sha = hashlib.sha256(DISTILL_REPORT.read_bytes()).hexdigest()
        actual_checkpoint_sha = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
        actual_ir_sha = hashlib.sha256(IR_CUH.read_bytes()).hexdigest()

        recorded_distill_sha = cegar_data.get("distill_report_sha256")
        recorded_checkpoint_sha = cegar_data.get("checkpoint_sha256")
        recorded_witness_ir_sha = witness_data.get("ir_sha256")

        observations["distill_report_sha256_matches"] = recorded_distill_sha == actual_distill_sha
        observations["checkpoint_sha256_matches"] = recorded_checkpoint_sha == actual_checkpoint_sha
        observations["witness_ir_sha256_matches"] = recorded_witness_ir_sha == actual_ir_sha
        observations["witness_certified_lower_strata_absent"] = "certified_lower_strata" not in witness_data

        if recorded_distill_sha != actual_distill_sha:
            fail(problems, f"{CEGAR_REPORT.name} distill_report_sha256={recorded_distill_sha!r} "
                            f"!= actual sha256({DISTILL_REPORT.name})={actual_distill_sha!r}")
        if recorded_checkpoint_sha != actual_checkpoint_sha:
            fail(problems, f"{CEGAR_REPORT.name} checkpoint_sha256={recorded_checkpoint_sha!r} "
                            f"!= actual sha256({CHECKPOINT.name})={actual_checkpoint_sha!r}")
        if recorded_witness_ir_sha != actual_ir_sha:
            fail(problems, f"{WITNESS_REPORT.name} ir_sha256={recorded_witness_ir_sha!r} "
                            f"!= actual sha256({IR_CUH.name})={actual_ir_sha!r}")
        if "certified_lower_strata" in witness_data:
            fail(problems, f"{WITNESS_REPORT.name} still carries dead certified_lower_strata metadata")

        distill_hash_locked = bool(
            recorded_distill_sha == actual_distill_sha
            and recorded_checkpoint_sha == actual_checkpoint_sha
            and recorded_witness_ir_sha == actual_ir_sha
            and "certified_lower_strata" not in witness_data
        )

    ok = bool(hardcoded_atoms_deleted and distill_hash_locked)
    result = {
        "ok": ok,
        "hardcoded_atoms_deleted": hardcoded_atoms_deleted,
        "distill_hash_locked": distill_hash_locked,
        "observations": observations,
        "problems": problems,
    }
    print(json.dumps(result))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
