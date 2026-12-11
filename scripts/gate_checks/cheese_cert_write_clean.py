"""`--check cheese-cert-write-clean` acceptance oracle (chk-2cc).

Dynamically dispatched by `scripts/gate.sh` (it is not a built-in target):
proves `reports/cert_4pc.json` and `reports/full_4pc_lean_cert.json` are
honestly attributed and cross-locked, using only the `ctx` primitives
`gate.sh` hands every dispatched module (`scripts/gate_checks/CLAUDE.md`) --
never a second, independently-drifting re-implementation of
`require_json_keys`/`current_ir_sha256`/`run_against_fixture` themselves.

Two properties, surfaced as `cert_attribution_honest` and
`cross_report_hashes_locked`:

1. `cert_attribution_honest`: neither report contains a dimensionally
   invalid byte-to-node/byte-to-state ratio key (bytes divided by a raw
   node/gate/state count), a reference to the deleted 235,399 B
   `PieceHypergraphAZ` checkpoint, or Slice4pc's own 6,321 B LRAT
   certificate folded into the `4pc_all_draws` (12.8M-state) or
   `4pc_single_root_10` per-slice byte totals. Both reports must instead
   carry a top-level `slice4pc_lrat_bytes` naming that LRAT on its own.
2. `cross_report_hashes_locked`: both reports' `ir_sha256` and
   `cegar_report_sha256` are recomputed fresh from the real on-disk
   `cpp/generated/checkers_ir.cuh` and `reports/cegar_4pc.json` bytes (never
   read back out of the file they are supposed to lock) and agree with each
   other.

Each property is additionally proven to actually reject cheese: a fixture
report reintroducing the banned ratio keys/stale model string/misattributed
LRAT, and a fixture report pinning a stale hash, are run through the same
`attribution_problems`/`hash_problems` functions the real-root check uses and
must come back non-empty -- a judge that always answers "honest"/"locked"
would pass this file unmodified.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

RATIO_KEY_RE = re.compile(r"proof_size_vs_\w+_baseline$")
STALE_MODEL_RE = re.compile(r"235,?399\s*B")

SLICE_NAMES = ("4pc_all_draws", "4pc_single_root_10")
CERT_RELPATH = "reports/cert_4pc.json"
FULL_RELPATH = "reports/full_4pc_lean_cert.json"
CEGAR_RELPATH = "reports/cegar_4pc.json"
TRAIN_RELPATH = "reports/train_4pc.json"


def _load_json(root: Path, rel: str) -> dict | None:
    p = root / rel
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _find_ratio_keys(obj: object, path: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{path}.{k}" if path else k
            if RATIO_KEY_RE.search(k):
                found.append(here)
            found.extend(_find_ratio_keys(v, here))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_find_ratio_keys(v, f"{path}[{i}]"))
    return found


def attribution_problems(root: Path) -> list[str]:
    """Dimensionally-invalid ratios, stale deleted-model references, and
    Slice4pc LRAT misattribution -- recomputed fresh against whatever
    `root` holds, never a cached verdict."""
    problems: list[str] = []
    cert = _load_json(root, CERT_RELPATH)
    full = _load_json(root, FULL_RELPATH)
    if cert is None:
        problems.append(f"missing or invalid {CERT_RELPATH}")
    if full is None:
        problems.append(f"missing or invalid {FULL_RELPATH}")
    if cert is None or full is None:
        return problems

    for label, data in ((CERT_RELPATH, cert), (FULL_RELPATH, full)):
        ratio_keys = _find_ratio_keys(data)
        if ratio_keys:
            problems.append(f"{label}: dimensionally invalid byte-to-node/state ratio keys: {ratio_keys}")

        if STALE_MODEL_RE.search(json.dumps(data)):
            problems.append(f"{label}: cites the deleted 235,399 B model")

        slices = data.get("slices")
        slices = slices if isinstance(slices, dict) else {}
        for slice_name in SLICE_NAMES:
            s = slices.get(slice_name)
            if not isinstance(s, dict):
                continue
            if "lrat_bytes" in s or "hybrid_proof_plus_lrat_bytes" in s:
                problems.append(
                    f"{label}: slices.{slice_name} attributes Slice4pc's LRAT bytes to the "
                    f"{slice_name} proof (Slice4pc's own LRAT must never inflate another slice's byte count)"
                )
        if "slice4pc_lrat_bytes" not in data:
            problems.append(f"{label}: missing top-level slice4pc_lrat_bytes (Slice4pc's own, separately-attributed LRAT size)")

    train = _load_json(root, TRAIN_RELPATH)
    nn = full.get("nn_symbolic_extraction")
    nn = nn if isinstance(nn, dict) else {}
    source_model = nn.get("source_model")
    if train is not None and isinstance(source_model, str):
        expected_bytes = train.get("checkpoint_bytes")
        if not isinstance(expected_bytes, int) or f"{expected_bytes:,} B" not in source_model:
            problems.append(
                f"{FULL_RELPATH}: nn_symbolic_extraction.source_model={source_model!r} does not cite "
                f"the real on-disk {TRAIN_RELPATH} checkpoint_bytes={expected_bytes!r}"
            )

    return problems


def hash_problems(root: Path, ir_sha: str | None) -> list[str]:
    """`ir_sha256`/`cegar_report_sha256` must be recomputed from disk and
    agree across both reports -- never trusted from a field inside the
    file they lock."""
    problems: list[str] = []
    cert = _load_json(root, CERT_RELPATH)
    full = _load_json(root, FULL_RELPATH)
    if cert is None or full is None:
        return [f"missing or invalid {CERT_RELPATH} or {FULL_RELPATH}"]
    if not ir_sha:
        problems.append("cpp/generated/checkers_ir.cuh + .sha256 not verified (P05)")
        return problems
    cegar_path = root / CEGAR_RELPATH
    if not cegar_path.exists():
        problems.append(f"missing {CEGAR_RELPATH}")
        return problems
    real_cegar_sha = hashlib.sha256(cegar_path.read_bytes()).hexdigest()
    for label, data in ((CERT_RELPATH, cert), (FULL_RELPATH, full)):
        if data.get("ir_sha256") != ir_sha:
            problems.append(f"{label}: ir_sha256={data.get('ir_sha256')!r} != on-disk {ir_sha!r}")
        if data.get("cegar_report_sha256") != real_cegar_sha:
            problems.append(
                f"{label}: cegar_report_sha256={data.get('cegar_report_sha256')!r} != on-disk sha256 of "
                f"{CEGAR_RELPATH} ({real_cegar_sha!r})"
            )
    return problems


def _register(ctx, name: str, problems: list[str], ok_detail: str) -> bool:
    if problems:
        ctx.fail(name, "; ".join(problems))
        return False
    ctx.pass_(name, ok_detail)
    return True


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _build_bad_attribution_fixture(tmp: Path) -> None:
    _write_json(tmp / "reports" / "cert_4pc.json", {
        "bitwuzla_unsat": True,
        "lrat_bytes": 6321,
        "slice4pc_lrat_bytes": 6321,
        "slices": {
            "4pc_all_draws": {"lrat_bytes": 6321, "hybrid_proof_plus_lrat_bytes": 276719},
            "4pc_single_root_10": {},
        },
        "baselines_4pc_comparison": {
            "lean_witness_proof_size_vs_explicit_baseline": 0.08003353831541403,
        },
    })
    _write_json(tmp / "reports" / "full_4pc_lean_cert.json", {
        "slices": {"4pc_all_draws": {}, "4pc_single_root_10": {}},
        "slice4pc_lrat_bytes": 6321,
        "nn_symbolic_extraction": {
            "source_model": "PieceHypergraphAZ (235,399 B, val_wld_accuracy=0.980903, L0=32)",
        },
    })
    _write_json(tmp / "reports" / "train_4pc.json", {"checkpoint_bytes": 176819})


def _build_bad_hash_fixture(ctx, tmp: Path) -> None:
    (tmp / "cpp").mkdir(parents=True, exist_ok=True)
    (tmp / "cpp" / "generated").symlink_to(ctx.root / "cpp" / "generated", target_is_directory=True)
    real_cegar = (ctx.root / "reports" / "cegar_4pc.json").read_text(encoding="utf-8")
    (tmp / "reports").mkdir(parents=True, exist_ok=True)
    (tmp / "reports" / "cegar_4pc.json").write_text(real_cegar, encoding="utf-8")
    ir_sha = ctx.current_ir_sha256(tmp)
    stale = "0" * 64
    _write_json(tmp / "reports" / "cert_4pc.json", {"ir_sha256": ir_sha, "cegar_report_sha256": stale})
    _write_json(tmp / "reports" / "full_4pc_lean_cert.json", {"ir_sha256": ir_sha, "cegar_report_sha256": stale})


def run(ctx) -> None:
    root = ctx.root

    cert_attribution_honest = _register(
        ctx, "cheese_cert_attribution_honest", attribution_problems(root),
        "no byte-to-node/state ratios, no stale deleted-model string, Slice4pc LRAT not attributed to either slice",
    )
    ctx.surfaced["cert_attribution_honest"] = cert_attribution_honest

    ir_sha = ctx.current_ir_sha256()
    cross_report_hashes_locked = _register(
        ctx, "cheese_cross_report_hashes_locked", hash_problems(root, ir_sha),
        "ir_sha256 and cegar_report_sha256 recomputed from on-disk cpp/generated + reports/cegar_4pc.json, agree across both reports",
    )
    ctx.surfaced["cross_report_hashes_locked"] = cross_report_hashes_locked

    # Prove the judge rejects cheese -- never passes any input unconditionally.
    ctx.run_against_fixture(
        "cheese_cert_attribution_bad",
        _build_bad_attribution_fixture,
        lambda tmp: _register(ctx, "cheese_cert_attribution_fixture", attribution_problems(tmp), "n/a (fixture must be rejected)"),
    )
    attribution_fixture_rejected = bool(
        ctx.checks.get("gate_selfcheck_cheese_cert_attribution_bad", {}).get("ok")
    )

    ctx.run_against_fixture(
        "cheese_cross_report_hash_bad",
        lambda tmp: _build_bad_hash_fixture(ctx, tmp),
        lambda tmp: _register(ctx, "cheese_cross_report_hash_fixture", hash_problems(tmp, ctx.current_ir_sha256(tmp)), "n/a (fixture must be rejected)"),
    )
    hash_fixture_rejected = bool(
        ctx.checks.get("gate_selfcheck_cheese_cross_report_hash_bad", {}).get("ok")
    )

    selfcheck_ok = attribution_fixture_rejected and hash_fixture_rejected
    ctx.surfaced["cheese_fixtures_rejected"] = selfcheck_ok
    if selfcheck_ok:
        ctx.pass_("cheese_cert_write_clean_selfcheck", "cheesed attribution and hash fixtures correctly rejected")
    else:
        ctx.fail(
            "cheese_cert_write_clean_selfcheck",
            f"attribution_fixture_rejected={attribution_fixture_rejected} hash_fixture_rejected={hash_fixture_rejected}",
        )
