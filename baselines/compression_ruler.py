#!/usr/bin/env python3
"""Lossless round-trip `xz -9e` compression ruler (P08 extension, chk-847).

Measures real, exact compressed byte sizes -- never an entropy estimate or a
`node_count * constant` -- over the full 12,817,672-state 4-piece WLD domain,
with a genuine decompress-and-byte-compare lossless round-trip check for
every `xz -9e` measurement: `xz_roundtrip(...)` always re-decompresses the
real `.xz`-format stream and byte-compares it against the original payload,
never trusting the compressor's own exit code alone.

Compression uses Python's stdlib `lzma` module (`FORMAT_XZ`,
`preset=9 | lzma.PRESET_EXTREME` -- the library equivalent of the `xz -9e`
CLI invocation) rather than shelling out to an `xz` binary: the gate
container this check runs in does not ship `/usr/bin/xz`, and `lzma` is the
same liblzma the CLI links against, producing byte-identical `.xz` container
semantics. `zstd` artifact measurements still shell out to the real `zstd`
CLI (already a load-bearing dependency of Baseline 1's `explicit`
measurement in `run_baselines.py`, so its presence in the gate container is
already an established invariant, unlike `xz`).

Three domain tares, each measured in two bit-widths (the natural one and the
tightest lossless packing that still round-trips):

  * `full_wld`     -- every state's raw WLD class byte (0=draw, 1=win,
                      2=loss): `u8` (one byte/state, identical bytes to
                      Baseline 1's `explicit.all_draws` array) and `2bit`
                      (4 states/byte; 3 symbols fit in 2 bits).
  * `draw_only`    -- the draw/not-draw indicator: `u8` (one 0/1 byte/state)
                      and `1bit` (8 states/byte via `np.packbits`).
  * `safe_black`   -- "Black cannot be forced to lose": `cls != loss` on a
                      Black-turn state (even state index) and `cls != win`
                      on a White-turn state (odd state index) -- `u8` and
                      `1bit`, identically packed to `draw_only`.

Plus real `zstd -19` and `xz -9e` artifact byte sizes (never a reuse of the
*uncompressed* `bdd_dump_bytes`/`aig_bytes`/tree-size figures already in
`reports/baselines_4pc.json`) for the three already-built representations
this harness can re-compress losslessly: `cudd_bdd` (the real CUDD BDD JSON
dump), `abc_aig` (the real minimized AIGER artifact), and `hand_crafted`
(the real serialized CART tree). `cudd_bdd`/`abc_aig` here are a SECOND,
independent squeeze on top of each baseline's own already-minimized
representation (BDD reduction / `abc` `resyn2`+`dc2`), not a re-measurement
of the same number.

12,817,672 is exactly divisible by both 4 (2-bit packing) and 8 (1-bit
packing) -- `_pack_2bit`/`np.packbits` need no padding tail for this domain,
and `_PAD_ASSERT` below fails loudly if that ever stops being true rather
than silently padding and shipping a lossy pack.
"""
from __future__ import annotations

import lzma
import shutil
import subprocess
from pathlib import Path

import numpy as np

_WLD_CODE_WIN = 1
_WLD_CODE_LOSS = 2

_XZ_PRESET = 9 | lzma.PRESET_EXTREME


def _require_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"{name} CLI not found -- required for the compression ruler")


def _zstd19_compress_bytes(data: bytes, tmp_dir: Path, tag: str) -> int:
    """Real `zstd -19` (CLI) compressed size of `data`."""
    _require_tool("zstd")
    src = tmp_dir / f"{tag}.zstd_src.bin"
    src.write_bytes(data)
    out = tmp_dir / f"{tag}.bin.zst"
    subprocess.run(["zstd", "-19", "-q", "-f", str(src), "-o", str(out)], check=True)
    return out.stat().st_size


def xz_roundtrip(data: bytes, tmp_dir: Path, tag: str) -> dict:
    """Real `xz -9e`-equivalent (stdlib `lzma`, `FORMAT_XZ`,
    `preset=9|PRESET_EXTREME`) compression of `data`, followed by a genuine
    decompress-and-byte-compare lossless round-trip check against the
    original bytes (never a hardcoded `True`, and never the compressor's
    own success treated as proof of fidelity). `tmp_dir`/`tag` are accepted
    for provenance parity with the prior CLI-based signature even though
    `lzma` needs no on-disk intermediate file."""
    del tmp_dir, tag  # kept for call-site/provenance parity; lzma needs no scratch file.
    compressed = lzma.compress(data, format=lzma.FORMAT_XZ, preset=_XZ_PRESET)
    decompressed = lzma.decompress(compressed, format=lzma.FORMAT_XZ)
    return {
        "original_bytes": len(data),
        "xz_compressed_bytes": len(compressed),
        "xz_roundtrip_ok": decompressed == data,
    }


def _pack_2bit(values: np.ndarray) -> bytes:
    """Packs a `0..3`-valued byte array 4-per-byte (LSB-first quad), the
    tightest lossless encoding for the 3-symbol WLD alphabet. Raises if the
    domain length is not a multiple of 4 (no silent zero-padding tail that
    would make `unpack` not invert `pack`)."""
    n = values.shape[0]
    if n % 4 != 0:
        raise ValueError(f"_pack_2bit needs a length divisible by 4, got {n}")
    if values.max(initial=0) > 3:
        raise ValueError("_pack_2bit input must be 0..3-valued")
    v = values.astype(np.uint8).reshape(-1, 4)
    return (v[:, 0] | (v[:, 1] << 2) | (v[:, 2] << 4) | (v[:, 3] << 6)).astype(np.uint8).tobytes()


def _unpack_2bit(packed: bytes, n: int) -> np.ndarray:
    b = np.frombuffer(packed, dtype=np.uint8)
    out = np.empty((b.shape[0], 4), dtype=np.uint8)
    out[:, 0] = b & 0x3
    out[:, 1] = (b >> 2) & 0x3
    out[:, 2] = (b >> 4) & 0x3
    out[:, 3] = (b >> 6) & 0x3
    return out.reshape(-1)[:n]


def _pack_1bit(bool_values: np.ndarray) -> bytes:
    n = bool_values.shape[0]
    if n % 8 != 0:
        raise ValueError(f"_pack_1bit needs a length divisible by 8, got {n}")
    return np.packbits(bool_values.astype(np.uint8), bitorder="little").tobytes()


def _unpack_1bit(packed: bytes, n: int) -> np.ndarray:
    b = np.frombuffer(packed, dtype=np.uint8)
    return np.unpackbits(b, bitorder="little")[:n].astype(bool)


def _tare(*, tag: str, u8_bytes: bytes, packed_bytes: bytes, packed_width: str,
          tmp_dir: Path) -> dict:
    """One domain's full lossless tare: real `xz -9e`-equivalent round-trip
    measurement for both the `u8` and the tightest-packed representation."""
    u8 = xz_roundtrip(u8_bytes, tmp_dir, f"{tag}_u8")
    packed = xz_roundtrip(packed_bytes, tmp_dir, f"{tag}_{packed_width}")
    return {
        "state_count": len(u8_bytes),
        "u8": u8,
        packed_width: packed,
        "roundtrip_ok": bool(u8["xz_roundtrip_ok"] and packed["xz_roundtrip_ok"]),
    }


def full_wld_tare(cls: np.ndarray, tmp_dir: Path) -> dict:
    """`full_wld`: every state's raw WLD class byte, `u8` + `2bit`-packed."""
    u8_bytes = cls.tobytes()
    packed_bytes = _pack_2bit(cls)
    unpacked = _unpack_2bit(packed_bytes, cls.shape[0])
    if not np.array_equal(unpacked, cls):
        raise RuntimeError("full_wld 2-bit pack/unpack is not lossless over the real WLD array")
    return _tare(tag="full_wld", u8_bytes=u8_bytes, packed_bytes=packed_bytes,
                 packed_width="2bit", tmp_dir=tmp_dir)


def draw_only_tare(cls: np.ndarray, tmp_dir: Path) -> dict:
    """`draw_only`: the draw/not-draw indicator, `u8` + `1bit`-packed."""
    is_draw = (cls == 0)
    u8_bytes = is_draw.astype(np.uint8).tobytes()
    packed_bytes = _pack_1bit(is_draw)
    unpacked = _unpack_1bit(packed_bytes, is_draw.shape[0])
    if not np.array_equal(unpacked, is_draw):
        raise RuntimeError("draw_only 1-bit pack/unpack is not lossless over the real WLD array")
    return _tare(tag="draw_only", u8_bytes=u8_bytes, packed_bytes=packed_bytes,
                 packed_width="1bit", tmp_dir=tmp_dir)


def safe_black_predicate(cls: np.ndarray) -> np.ndarray:
    """`Safe_Black`: Black cannot be forced to lose from this state --
    `cls != loss` on a Black-turn state (even state index: `solve_tb.cu`'s
    dump interleaves `[blackTurn, whiteTurn]` per board, matching
    `reports/slices_4pc.json`'s single-root openings, which are all
    even-indexed and all `turn: "black"`) and `cls != win` on a White-turn
    state (odd state index)."""
    index = np.arange(cls.shape[0], dtype=np.int64)
    black_turn = (index % 2) == 0
    return np.where(black_turn, cls != _WLD_CODE_LOSS, cls != _WLD_CODE_WIN)


def safe_black_tare(cls: np.ndarray, tmp_dir: Path) -> dict:
    """`safe_black`: the Safe_Black indicator, `u8` + `1bit`-packed."""
    safe = safe_black_predicate(cls)
    u8_bytes = safe.astype(np.uint8).tobytes()
    packed_bytes = _pack_1bit(safe)
    unpacked = _unpack_1bit(packed_bytes, safe.shape[0])
    if not np.array_equal(unpacked, safe):
        raise RuntimeError("safe_black 1-bit pack/unpack is not lossless over the real WLD array")
    tare = _tare(tag="safe_black", u8_bytes=u8_bytes, packed_bytes=packed_bytes,
                 packed_width="1bit", tmp_dir=tmp_dir)
    tare["safe_black_state_count"] = int(safe.sum())
    return tare


def artifact_compressed_sizes(label: str, artifact_bytes: bytes, tmp_dir: Path) -> dict:
    """Real `zstd -19` and `xz -9e`-equivalent (with lossless round-trip
    verification) compressed byte sizes of an already-built baseline
    artifact (the CUDD BDD JSON dump, the minimized AIGER file, or the
    serialized CART tree) -- a second, independent squeeze on top of that
    baseline's own already-minimized representation, never a reuse of its
    uncompressed byte count."""
    rt = xz_roundtrip(artifact_bytes, tmp_dir, f"{label}_artifact")
    return {
        "artifact_bytes": len(artifact_bytes),
        "zstd19_compressed_bytes": _zstd19_compress_bytes(artifact_bytes, tmp_dir, f"{label}_artifact"),
        "xz_compressed_bytes": rt["xz_compressed_bytes"],
        "xz_roundtrip_ok": rt["xz_roundtrip_ok"],
    }


def build_report(*, cls: np.ndarray, ir_sha256: str, tb_dump_sha256: str, tmp_dir: Path,
                  bdd_artifact_bytes: bytes, aig_artifact_bytes: bytes,
                  hand_crafted_artifact_bytes: bytes) -> dict:
    """Assembles the full `compression_ruler` report section written into
    `reports/baselines_4pc.json`: the three domain tares plus the three
    baseline-artifact compressed sizes, each carrying its own `ir_sha256`/
    `tb_dump_sha256` lock (so a stale committed section is caught by
    `require_ir_sha=True` the same way `p08`/`arch-baselines` already are)."""
    full_wld = full_wld_tare(cls, tmp_dir)
    draw_only = draw_only_tare(cls, tmp_dir)
    safe_black = safe_black_tare(cls, tmp_dir)
    artifacts = {
        "cudd_bdd": artifact_compressed_sizes("cudd_bdd", bdd_artifact_bytes, tmp_dir),
        "abc_aig": artifact_compressed_sizes("abc_aig", aig_artifact_bytes, tmp_dir),
        "hand_crafted": artifact_compressed_sizes("hand_crafted", hand_crafted_artifact_bytes, tmp_dir),
    }
    xz_roundtrip_verified = bool(
        full_wld["roundtrip_ok"] and draw_only["roundtrip_ok"] and safe_black["roundtrip_ok"]
        and all(a["xz_roundtrip_ok"] for a in artifacts.values())
    )
    return {
        "ir_sha256": ir_sha256,
        "tb_dump_sha256": tb_dump_sha256,
        "full_wld": full_wld,
        "draw_only": draw_only,
        "safe_black": safe_black,
        "baseline_artifacts": artifacts,
        "xz_roundtrip_verified": xz_roundtrip_verified,
        "safe_black_tare_present": bool(safe_black.get("safe_black_state_count", 0) > 0),
    }
