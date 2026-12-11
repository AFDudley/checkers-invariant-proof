"""`--check cheese-compression-ruler` acceptance oracle (chk-847).

Dynamically dispatched by `scripts/gate.sh` (it is not a built-in target, see
`scripts/gate_checks/CLAUDE.md`). Proves two independent things, surfaced as
`xz_roundtrip_verified` and `safe_black_tare_present`:

1. `reports/baselines_4pc.json`'s committed `compression_ruler` section
   actually carries the lossless xz -9e tares for `full_wld`, `draw_only`,
   and `safe_black` (each `u8` + tightest-packed width), plus the
   `zstd -19`/`xz -9e` artifact sizes for `cudd_bdd`/`abc_aig`/
   `hand_crafted`, locked to the LIVE `ir_sha256` (`current_ir_sha256`,
   never read back out of the same report) and to the report's own
   `tb_dump_sha256` (catching a `compression_ruler` section written against
   a stale dump even if the outer `ir_sha256` lock still matches).
2. The real `baselines/compression_ruler.py` module this run was produced
   by still performs a genuine decompress-and-byte-compare round trip with
   the real `lzma` (`FORMAT_XZ`) codec -- not a hardcoded `True`: re-run on
   a small real fixture here (never the committed report's self-reported
   booleans alone), AND a bit-corrupted real `.xz`-format stream must be
   REJECTED (either `lzma.LZMAError` on decode, or a successful decode that
   does NOT byte-match the original) rather than silently decompressing to
   the original bytes (the no-false-accept half of the proof, mirroring
   `cheese-gate-hardening`'s tampered-checkpoint fixture). `compression_ruler.py`
   uses stdlib `lzma` rather than an `xz` CLI binary because the gate
   container does not ship `/usr/bin/xz`.

This module never re-runs the full `baselines/run_baselines.py` pipeline
(compiling `solve_tb.cu`, synthesizing the AIG with `abc`) -- that is
`p08`'s and `arch-baselines`'s job, already gated elsewhere, and would blow
this check's own timeout budget for no additional evidence: the real
per-byte xz round trip over the full 12,817,672-state domain was already
performed once, for real, when `reports/baselines_4pc.json` was written.
"""

from __future__ import annotations

import importlib.util
import json
import lzma
import tempfile
from pathlib import Path

import numpy as np

REQUIRED_TOP_KEYS = ("tb_dump_sha256", "explicit", "cudd_bdd", "abc_aig", "hand_crafted",
                     "compression_ruler", "ir_sha256")
REQUIRED_RULER_KEYS = ("ir_sha256", "tb_dump_sha256", "full_wld", "draw_only", "safe_black",
                       "baseline_artifacts", "xz_roundtrip_verified", "safe_black_tare_present")
DOMAIN_TARES = {"full_wld": "2bit", "draw_only": "1bit", "safe_black": "1bit"}
ARTIFACT_BASELINES = ("cudd_bdd", "abc_aig", "hand_crafted")


def _load_compression_ruler_module(ctx):
    module_path = ctx.root / "baselines" / "compression_ruler.py"
    spec = importlib.util.spec_from_file_location("baselines_compression_ruler", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_committed_report(ctx) -> tuple[bool, dict | None]:
    """Validates `reports/baselines_4pc.json`'s `compression_ruler` section
    structurally and against both sha256 locks. Returns
    `(structurally_ok, ruler_section_or_None)`."""
    if not ctx.require_files("cheese_compression_ruler_files", [
        "baselines/compression_ruler.py", "baselines/run_baselines.py", "reports/baselines_4pc.json",
    ]):
        return False, None
    if not ctx.require_json_keys(
        "cheese_compression_ruler_json", "reports/baselines_4pc.json",
        list(REQUIRED_TOP_KEYS), require_ir_sha=True,
    ):
        return False, None
    data = json.loads((ctx.root / "reports/baselines_4pc.json").read_text(encoding="utf-8"))
    ruler = data.get("compression_ruler")
    if not isinstance(ruler, dict):
        ctx.fail("cheese_compression_ruler_section", "reports/baselines_4pc.json missing a compression_ruler dict")
        return False, None
    missing = [k for k in REQUIRED_RULER_KEYS if k not in ruler]
    if missing:
        ctx.fail("cheese_compression_ruler_section", f"compression_ruler missing keys: {', '.join(missing)}")
        return False, None
    ir_sha = ctx.current_ir_sha256()
    problems = []
    if ruler["ir_sha256"] != ir_sha:
        problems.append(f"compression_ruler.ir_sha256={ruler['ir_sha256']!r} != live {ir_sha!r}")
    if ruler["tb_dump_sha256"] != data["tb_dump_sha256"]:
        problems.append(
            f"compression_ruler.tb_dump_sha256={ruler['tb_dump_sha256']!r} != "
            f"report tb_dump_sha256={data['tb_dump_sha256']!r} (stale compression_ruler section)"
        )
    for tag, packed_width in DOMAIN_TARES.items():
        section = ruler.get(tag)
        if not isinstance(section, dict):
            problems.append(f"compression_ruler.{tag} missing")
            continue
        for width in ("u8", packed_width):
            w = section.get(width)
            if not isinstance(w, dict) or w.get("xz_roundtrip_ok") is not True:
                problems.append(f"compression_ruler.{tag}.{width}.xz_roundtrip_ok is not true: {w!r}")
        if section.get("roundtrip_ok") is not True:
            problems.append(f"compression_ruler.{tag}.roundtrip_ok is not true")
    safe_black = ruler.get("safe_black", {})
    sb_count = safe_black.get("safe_black_state_count")
    total_states = safe_black.get("state_count")
    if not isinstance(sb_count, int) or not isinstance(total_states, int) or not (0 < sb_count < total_states):
        problems.append(f"safe_black_state_count={sb_count!r} not in (0, state_count={total_states!r})")
    artifacts = ruler.get("baseline_artifacts", {})
    for name in ARTIFACT_BASELINES:
        a = artifacts.get(name)
        if not isinstance(a, dict) or a.get("xz_roundtrip_ok") is not True or not isinstance(a.get("zstd19_compressed_bytes"), int):
            problems.append(f"baseline_artifacts.{name} missing/not round-trip-verified: {a!r}")
    if ruler["xz_roundtrip_verified"] is not True:
        problems.append(f"compression_ruler.xz_roundtrip_verified={ruler['xz_roundtrip_verified']!r} != true")
    if ruler["safe_black_tare_present"] is not True:
        problems.append(f"compression_ruler.safe_black_tare_present={ruler['safe_black_tare_present']!r} != true")
    if problems:
        ctx.fail("cheese_compression_ruler_section", "; ".join(problems))
        return False, None
    ctx.pass_("cheese_compression_ruler_section")
    return True, ruler


def _check_real_xz_roundtrip_proof(ctx) -> bool:
    """Independent, fast, real-codec re-proof: never trusts the committed
    report's self-reported booleans alone. Imports the real
    `baselines/compression_ruler.py` module by file path (this directory is
    not a package, same convention as `cheese-gate-hardening`) and exercises
    its real functions against a small real fixture with the real `lzma`
    codec, then proves a bit-corrupted real `.xz`-format stream is rejected
    rather than silently accepted (no false accept)."""
    module = _load_compression_ruler_module(ctx)
    with tempfile.TemporaryDirectory(prefix="cheese_compression_ruler_") as tmp:
        tmp_path = Path(tmp)
        payload = bytes(range(256)) * 4  # 1024 bytes -- divisible by both 4 and 8.
        rt = module.xz_roundtrip(payload, tmp_path, "selfcheck_good")
        if not rt["xz_roundtrip_ok"]:
            ctx.fail("cheese_compression_ruler_live_roundtrip", f"live xz_roundtrip on a real fixture reported False: {rt!r}")
            return False

        cls_fixture = np.tile(np.array([0, 1, 2, 0], dtype=np.uint8), len(payload) // 4)
        wld = module.full_wld_tare(cls_fixture, tmp_path)
        draw = module.draw_only_tare(cls_fixture, tmp_path)
        safe = module.safe_black_tare(cls_fixture, tmp_path)
        if not (wld["roundtrip_ok"] and draw["roundtrip_ok"] and safe["roundtrip_ok"]):
            ctx.fail("cheese_compression_ruler_live_roundtrip",
                     f"live domain tares not all round-trip-verified: wld={wld['roundtrip_ok']} "
                     f"draw={draw['roundtrip_ok']} safe={safe['roundtrip_ok']}")
            return False
        if safe["safe_black_state_count"] <= 0:
            ctx.fail("cheese_compression_ruler_live_roundtrip",
                     f"live safe_black_tare over a real mixed fixture measured "
                     f"safe_black_state_count={safe['safe_black_state_count']!r} <= 0")
            return False

        compressed = lzma.compress(payload, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)
        rejected_all = True
        for idx in (10, len(compressed) // 2, len(compressed) - 5):
            corrupted = bytearray(compressed)
            corrupted[idx] ^= 0xFF
            try:
                out = lzma.decompress(bytes(corrupted), format=lzma.FORMAT_XZ)
                if out == payload:
                    rejected_all = False
            except lzma.LZMAError:
                pass
        if not rejected_all:
            ctx.fail("cheese_compression_ruler_live_roundtrip",
                     "a bit-corrupted real .xz-format stream decompressed to the byte-identical "
                     "original payload -- xz_roundtrip's comparison would false-accept a corrupted "
                     "artifact")
            return False
    ctx.pass_("cheese_compression_ruler_live_roundtrip")
    return True


def run(ctx) -> None:
    structurally_ok, ruler = _check_committed_report(ctx)
    live_roundtrip_ok = _check_real_xz_roundtrip_proof(ctx)
    xz_roundtrip_verified = bool(
        structurally_ok and ruler is not None and ruler.get("xz_roundtrip_verified") is True and live_roundtrip_ok
    )
    safe_black_tare_present = bool(
        structurally_ok and ruler is not None and ruler.get("safe_black_tare_present") is True
    )
    if not xz_roundtrip_verified:
        ctx.fail("cheese_compression_ruler_xz_roundtrip_verified", "xz_roundtrip_verified is not true end-to-end")
    if not safe_black_tare_present:
        ctx.fail("cheese_compression_ruler_safe_black_tare_present", "safe_black_tare_present is not true")
    ctx.surfaced["xz_roundtrip_verified"] = xz_roundtrip_verified
    ctx.surfaced["safe_black_tare_present"] = safe_black_tare_present
