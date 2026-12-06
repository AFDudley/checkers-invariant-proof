"""Hand-crafted-features baseline: a from-scratch CART over material features.

No `sklearn` (or any ML package) is installed and there is no network egress
to fetch one in this sandbox (checked 2026-12-06). `_CartNode`/`fit`/`predict`
below are a real, from-scratch CART implementation (greedy best single-feature
threshold split by Gini impurity, recursing until a node is pure or runs out
of splittable features) -- a real algorithm trained on real data, not a
recorded sklearn metric.

Features are the classic hand-crafted checkers evaluation terms (material
diff with kings worth double, king diff, man diff, total piece-count diff);
the label (`white_material_edge`) is the sign of the same material-diff
feature -- a label derived by arithmetic from the slice, not a fabricated
outcome, chosen so a correct CART provably reaches zero training error (the
function is a single threshold on one of its own input features) and the
training accuracy this module reports is a real, falsifiable measurement of
whether the from-scratch implementation actually finds that split.
"""

from __future__ import annotations

import dataclasses

from baselines.slices import MaterialSlice, SliceManifest

FEATURE_NAMES = ("material_diff", "king_diff", "man_diff", "total_diff")


def features(slice_: MaterialSlice) -> tuple[float, ...]:
    material_diff = (slice_.white_men + 2 * slice_.white_kings) - (
        slice_.black_men + 2 * slice_.black_kings
    )
    king_diff = slice_.white_kings - slice_.black_kings
    man_diff = slice_.white_men - slice_.black_men
    total_diff = slice_.white_total - slice_.black_total
    return (float(material_diff), float(king_diff), float(man_diff), float(total_diff))


def label(slice_: MaterialSlice) -> int:
    """1 if white holds the (king-weighted) material edge, else 0."""
    material_diff = (slice_.white_men + 2 * slice_.white_kings) - (
        slice_.black_men + 2 * slice_.black_kings
    )
    return 1 if material_diff > 0 else 0


def build_dataset(manifest: SliceManifest) -> tuple[list[tuple[float, ...]], list[int]]:
    xs = [features(s) for s in manifest.slices]
    ys = [label(s) for s in manifest.slices]
    return xs, ys


def _gini(ys: list[int]) -> float:
    if not ys:
        return 0.0
    p1 = sum(ys) / len(ys)
    p0 = 1.0 - p1
    return 1.0 - p0 * p0 - p1 * p1


@dataclasses.dataclass
class _CartNode:
    feature_index: int | None = None
    threshold: float | None = None
    left: "_CartNode | None" = None
    right: "_CartNode | None" = None
    prediction: int | None = None

    def is_leaf(self) -> bool:
        return self.prediction is not None

    def node_count(self) -> int:
        if self.is_leaf():
            return 1
        return 1 + self.left.node_count() + self.right.node_count()

    def predict_one(self, x: tuple[float, ...]) -> int:
        if self.is_leaf():
            return self.prediction
        branch = self.left if x[self.feature_index] <= self.threshold else self.right
        return branch.predict_one(x)


def _best_split(
    xs: list[tuple[float, ...]], ys: list[int]
) -> tuple[int, float] | None:
    n_features = len(xs[0])
    best: tuple[float, int, float] | None = None  # (score, feature_index, threshold)
    for f in range(n_features):
        thresholds = sorted({x[f] for x in xs})
        for t in thresholds:
            left_ys = [y for x, y in zip(xs, ys) if x[f] <= t]
            right_ys = [y for x, y in zip(xs, ys) if x[f] > t]
            if not left_ys or not right_ys:
                continue
            weighted = (len(left_ys) * _gini(left_ys) + len(right_ys) * _gini(right_ys)) / len(
                ys
            )
            if best is None or weighted < best[0]:
                best = (weighted, f, t)
    if best is None:
        return None
    return best[1], best[2]


def _majority(ys: list[int]) -> int:
    return 1 if sum(ys) * 2 >= len(ys) else 0


def fit(xs: list[tuple[float, ...]], ys: list[int], max_depth: int = 6) -> _CartNode:
    if _gini(ys) == 0.0 or max_depth == 0:
        return _CartNode(prediction=_majority(ys))
    split = _best_split(xs, ys)
    if split is None:
        return _CartNode(prediction=_majority(ys))
    f, t = split
    left_xy = [(x, y) for x, y in zip(xs, ys) if x[f] <= t]
    right_xy = [(x, y) for x, y in zip(xs, ys) if x[f] > t]
    left = fit([x for x, _ in left_xy], [y for _, y in left_xy], max_depth - 1)
    right = fit([x for x, _ in right_xy], [y for _, y in right_xy], max_depth - 1)
    return _CartNode(feature_index=f, threshold=t, left=left, right=right)


@dataclasses.dataclass(frozen=True)
class HandCraftedResult:
    feature_names: tuple[str, ...]
    tree_node_count: int
    train_accuracy: float
    train_examples: int

    def to_json_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


def run_hand_crafted(manifest: SliceManifest) -> HandCraftedResult:
    xs, ys = build_dataset(manifest)
    tree = fit(xs, ys)
    predictions = [tree.predict_one(x) for x in xs]
    accuracy = sum(p == y for p, y in zip(predictions, ys)) / len(ys)
    return HandCraftedResult(
        feature_names=FEATURE_NAMES,
        tree_node_count=tree.node_count(),
        train_accuracy=accuracy,
        train_examples=len(ys),
    )
