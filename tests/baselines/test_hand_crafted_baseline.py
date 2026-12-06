"""Tests for baselines/hand_crafted_baseline.py's from-scratch CART.

The label is `sign(material_diff) > 0`, a function of one of the four input
features by construction (see the module docstring) -- a correct CART must
reach 100% training accuracy with a single split, an independently
decidable fact checked here, not merely observed and pinned.
"""

from __future__ import annotations

import unittest

from baselines.hand_crafted_baseline import _gini, fit, label, run_hand_crafted
from baselines.slices import MaterialSlice, canonical_8pc_slices


class HandCraftedBaselineTest(unittest.TestCase):
    def test_label_matches_material_diff_sign_by_arithmetic(self) -> None:
        s = MaterialSlice(white_men=5, white_kings=0, black_men=1, black_kings=2)
        # white material = 5, black material = 1 + 2*2 = 5 -> tie -> 0
        self.assertEqual(label(s), 0)
        s2 = MaterialSlice(white_men=6, white_kings=0, black_men=2, black_kings=0)
        self.assertEqual(label(s2), 1)  # 6 > 2

    def test_gini_of_a_pure_set_is_zero(self) -> None:
        self.assertEqual(_gini([1, 1, 1, 1]), 0.0)
        self.assertEqual(_gini([0, 0]), 0.0)

    def test_gini_of_an_even_split_is_one_half(self) -> None:
        self.assertAlmostEqual(_gini([0, 1, 0, 1]), 0.5)

    def test_tree_reaches_perfect_training_accuracy_on_a_linearly_separable_label(
        self,
    ) -> None:
        xs = [(float(v), 0.0, 0.0, 0.0) for v in range(-5, 6)]
        ys = [1 if v > 0 else 0 for v in range(-5, 6)]
        tree = fit(xs, ys)
        predictions = [tree.predict_one(x) for x in xs]
        self.assertEqual(predictions, ys)

    def test_run_hand_crafted_on_the_canonical_manifest_is_perfectly_separable(
        self,
    ) -> None:
        manifest = canonical_8pc_slices()
        result = run_hand_crafted(manifest)
        self.assertEqual(result.train_examples, len(manifest.slices))
        self.assertEqual(result.train_accuracy, 1.0)
        self.assertGreaterEqual(result.tree_node_count, 1)

    def test_single_class_dataset_yields_a_one_node_leaf(self) -> None:
        tree = fit([(1.0,), (2.0,)], [1, 1])
        self.assertTrue(tree.is_leaf())
        self.assertEqual(tree.node_count(), 1)


if __name__ == "__main__":
    unittest.main()
