"""Tests for baselines/slices.py's canonical 8-piece manifest."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from baselines.slices import MaterialSlice, canonical_8pc_slices, load_manifest


class CanonicalSlicesTest(unittest.TestCase):
    def test_every_slice_sums_to_eight(self) -> None:
        manifest = canonical_8pc_slices()
        for s in manifest.slices:
            self.assertEqual(
                s.white_men + s.white_kings + s.black_men + s.black_kings, 8
            )

    def test_slice_count_matches_independent_combinatorial_formula(self) -> None:
        # Independent oracle: for white_total w in 1..7, there are (w+1)
        # white men/king splits and (9-w) black splits -- arithmetic, not a
        # value pinned by running canonical_8pc_slices itself.
        expected = sum((w + 1) * (9 - w) for w in range(1, 8))
        manifest = canonical_8pc_slices()
        self.assertEqual(len(manifest.slices), expected)

    def test_no_side_is_empty(self) -> None:
        for s in canonical_8pc_slices().slices:
            self.assertGreater(s.white_total, 0)
            self.assertGreater(s.black_total, 0)

    def test_rejects_wrong_total(self) -> None:
        with self.assertRaises(ValueError):
            MaterialSlice(white_men=1, white_kings=0, black_men=1, black_kings=0)

    def test_rejects_empty_side(self) -> None:
        with self.assertRaises(ValueError):
            MaterialSlice(white_men=0, white_kings=0, black_men=4, black_kings=4)

    def test_rejects_negative_count(self) -> None:
        with self.assertRaises(ValueError):
            MaterialSlice(white_men=-1, white_kings=1, black_men=4, black_kings=4)

    def test_load_manifest_round_trips_p17s_schema(self) -> None:
        payload = {
            "piece_count": 8,
            "material_slices": [
                {"white_men": 2, "white_kings": 1, "black_men": 3, "black_kings": 2}
            ],
            "ir_sha256": "deadbeef",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slices_8pc.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            manifest = load_manifest(path)
        self.assertEqual(len(manifest.slices), 1)
        self.assertEqual(manifest.slices[0].white_men, 2)
        self.assertEqual(manifest.source, str(path))


if __name__ == "__main__":
    unittest.main()
