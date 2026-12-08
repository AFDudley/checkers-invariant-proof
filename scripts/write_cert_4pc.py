#!/usr/bin/env python3
"""P12: assembles `reports/cert_4pc.json` from

1. the Lean-side facts `lean/CheckersProofs/Slice4pc.lean`'s `#eval` block
   just computed and wrote to `lean/CheckersProofs/generated/lean_facts.json`
   (real `BitboardExpr`/`PolicyExpr` AST sizes off the committed
   `slice4pcHybridProof` term, the real Bitwuzla `unsat` result + wall time
   for `generated/closure_kings_eq_occ.smt2`, and the real committed
   `.lrat` certificate's byte size); and
2. the already-committed P08/P11 reports (`reports/baselines_4pc.json`,
   `reports/cegar_4pc.json`) and the IR hash lock (`cpp/generated/checkers_ir.sha256`),
   read here rather than re-derived, so this script never re-computes a
   number another pebble's pipeline already owns.

Never invents a number: every field below is either copied verbatim from
one of those committed artifacts or arithmetic over them (stated as such).
Run from `lean/` by `Slice4pc.lean`'s `#eval` (mirrors `Codegen.lean`'s
`regenerate` shelling out to `sha256sum`); also runnable standalone from the
repo root for `scripts/gate.sh --check p12` re-verification.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    lean_facts = json.loads((ROOT / "lean" / "CheckersProofs" / "generated" / "lean_facts.json").read_text())
    baselines = json.loads((ROOT / "reports" / "baselines_4pc.json").read_text())
    cegar = json.loads((ROOT / "reports" / "cegar_4pc.json").read_text())
    ir_sha256 = (ROOT / "cpp" / "generated" / "checkers_ir.sha256").read_text().strip().split()[0]

    lean_proof_size = (
        lean_facts["fortress_ast_size"] + lean_facts["policy_ast_size"] + lean_facts["tablebase_size"]
    )
    baseline_state_count = baselines["explicit"]["all_draws"]["state_count"]
    pareto = cegar["pareto_frontier"]

    report = {
        "bitwuzla_unsat": lean_facts["bitwuzla_unsat"],
        "bitwuzla_obligation": lean_facts["obligation_name"],
        "bitwuzla_seconds": round(lean_facts["bitwuzla_millis"] / 1000.0, 3),
        "lrat_bytes": lean_facts["lrat_bytes"],
        "proof_size": lean_proof_size,
        "lean_witness": {
            "description": (
                "Slice4pc.lean's committed hybrid-proof: a genuine, "
                "non-vacuous pure-BitboardExpr fortress (slice4pcFortress = "
                "activeFortress \u2228 wonFortress) covering the double-corner "
                "2_kings_v_1_king endgame family, with an empty tablebase "
                "(tablebase := fun _ => false, all drawing structure lives in "
                "the closed BitboardExpr/PolicyExpr pair) -- Initiation/"
                "Safety/BlackClosure/WhiteClosure all hold with zero sorry, "
                "#print axioms clean of sorryAx."
            ),
            "fortress_ast_size": lean_facts["fortress_ast_size"],
            "policy_ast_size": lean_facts["policy_ast_size"],
            "tablebase_size": lean_facts["tablebase_size"],
            "proof_size": lean_proof_size,
        },
        "p11_pareto_frontier_reference": {
            "description": (
                "reports/cegar_4pc.json's real, computationally-certified (zero "
                "unresolved exits) Pareto frontier over the full 14,722,182-state "
                "4-piece slice -- cited here for comparison, not replayed inside "
                "the Lean kernel by this pebble (that full replay is future work)."
            ),
            "pareto_frontier_proof_sizes": [p["proof_size"] for p in pareto],
            "states_checked": cegar["states_checked"],
        },
        "baselines_4pc_comparison": {
            "explicit_tablebase_state_count": baseline_state_count,
            "lean_witness_proof_size_vs_explicit_baseline": lean_proof_size / baseline_state_count,
            "p11_smallest_pareto_proof_size_vs_explicit_baseline": min(
                p["proof_size"] for p in pareto
            ) / baseline_state_count,
        },
        "ir_sha256": ir_sha256,
    }
    out_path = ROOT / "reports" / "cert_4pc.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"write_cert_4pc: bitwuzla_unsat={report['bitwuzla_unsat']} "
          f"proof_size={lean_proof_size} lrat_bytes={report['lrat_bytes']} wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
