"""Integration test: the real CLI entrypoint writes a real benchmark-report.

No mocked internals -- `build_report` and `main` run the real baseline
modules end to end against a real (small, in-memory) `SliceManifest`, the
same code path `scripts/gate.sh --check p19a` grades the committed
`reports/baselines_8pc.json` against.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

sys.path.insert(0, str(REPO_ROOT))

from baselines.run_baselines import build_report
from baselines.slices import MaterialSlice, SliceManifest


def _tiny_manifest() -> SliceManifest:
    return SliceManifest(
        piece_count=8,
        slices=(
            MaterialSlice(white_men=4, white_kings=0, black_men=4, black_kings=0),
            MaterialSlice(white_men=1, white_kings=0, black_men=7, black_kings=0),
        ),
        source="test fixture",
    )


class BuildReportTest(unittest.TestCase):
    def test_report_carries_every_mandatory_baseline_key(self) -> None:
        report = build_report(_tiny_manifest(), board_squares=8)
        for key in ("explicit", "cudd_bdd", "abc_aig", "hand_crafted"):
            self.assertIn(key, report)

    def test_report_is_json_serializable(self) -> None:
        report = build_report(_tiny_manifest(), board_squares=8)
        json.dumps(report)  # raises on anything non-JSON (e.g. a dataclass leak)

    def test_per_slice_results_cover_every_input_slice(self) -> None:
        manifest = _tiny_manifest()
        report = build_report(manifest, board_squares=8)
        self.assertEqual(len(report["explicit"]["slices"]), len(manifest.slices))
        self.assertEqual(len(report["cudd_bdd"]["slices"]), len(manifest.slices))
        self.assertEqual(len(report["abc_aig"]["slices"]), len(manifest.slices))

    def test_provenance_never_claims_an_unexecuted_remote_run(self) -> None:
        report = build_report(_tiny_manifest(), board_squares=8)
        self.assertFalse(report["provenance"]["remote_dispatch_attempted"])


class MainCliTest(unittest.TestCase):
    def test_main_writes_a_gate_passing_report_for_the_canonical_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "baselines_8pc.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "baselines" / "run_baselines.py"),
                    "--slices-report",
                    str(Path(tmp) / "does-not-exist.json"),
                    "--out",
                    str(out_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(out_path.read_text(encoding="utf-8"))
            for key in ("explicit", "cudd_bdd", "abc_aig", "hand_crafted"):
                self.assertIn(key, data)


if __name__ == "__main__":
    unittest.main()
