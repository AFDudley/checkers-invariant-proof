"""Pure-Python canonical counting ROBDD -- the CUDD-BDD baseline's engine.

CUDD itself (and any Python binding to it) is unavailable in this sandbox:
no network egress, no package index, no `dd`/`pyeda` wheel on disk (checked
2026-12-06). This module is a from-scratch Reduced Ordered BDD builder for
exact-count ("threshold") boolean functions, standing in for CUDD's "build a
BDD, reduce it, report its node count" step. It is a real algorithm run on
real input, not a recording of a number CUDD would have printed.

Construction: for a fixed variable order, the unique reduced node at
variable index `i` of an exact-count function is characterized completely
by how many more 1s are still needed among the remaining variables -- this
is the standard "symmetric function" BDD construction, and memoizing nodes
by `(prefix, i, remaining)` is exactly ROBDD reduction (isomorphic
subgraphs collapse to one shared node; a node whose two children are
already identical collapses to that child, per `_Node | TERMINAL`). Two
exact-count sub-functions over disjoint variable blocks (white-occupancy
bits, then black-occupancy bits) compose by attaching the first function's
unique "all satisfied, continue" leaf to the second function's root --
`build_material_slice_bdd` wires that attachment explicitly instead of a
generic, markedly more expensive BDD `apply(AND, ...)`.
"""

from __future__ import annotations

import dataclasses

TERMINAL_0 = "F"
TERMINAL_1 = "T"


@dataclasses.dataclass(frozen=True)
class _Node:
    var: str
    low: "Wire"
    high: "Wire"


Wire = _Node | str  # a node id, or one of the two terminals


@dataclasses.dataclass(frozen=True)
class Bdd:
    """A rooted ROBDD: `root` plus every reachable node, keyed by identity."""

    root: Wire
    nodes: tuple[_Node, ...]

    def node_count(self) -> int:
        return len(self.nodes)

    def evaluate(self, assignment: dict[str, bool]) -> bool:
        """Walk from `root` to a terminal under a full variable assignment."""
        wire = self.root
        while isinstance(wire, _Node):
            wire = wire.high if assignment[wire.var] else wire.low
        return wire == TERMINAL_1


def _threshold_chain(
    prefix: str,
    n: int,
    k: int,
    success: Wire,
    cache: dict[tuple[str, int, int], Wire],
    nodes: list[_Node],
) -> Wire:
    """Build exactly-k-of-n over `{prefix}0..{prefix}{n-1}`, then `success`.

    `rec(i, r)` is the unique node for "r more 1s needed among variables
    i..n-1"; memoizing by `(prefix, i, r)` is the ROBDD reduction rule for
    this function family (two equal sub-functions are the same node).
    """

    def rec(i: int, r: int) -> Wire:
        if i == n:
            return success if r == 0 else TERMINAL_0
        if r < 0 or r > n - i:
            return TERMINAL_0
        key = (prefix, i, r)
        if key in cache:
            return cache[key]
        low = rec(i + 1, r)
        high = rec(i + 1, r - 1) if r > 0 else TERMINAL_0
        wire: Wire = low if low is high or low == high else _Node(f"{prefix}{i}", low, high)
        if isinstance(wire, _Node):
            nodes.append(wire)
        cache[key] = wire
        return wire

    return rec(0, k)


def build_material_slice_bdd(
    white_total: int, black_total: int, board_squares: int = 32
) -> Bdd:
    """Exact ROBDD for "exactly `white_total` whites and `black_total`
    blacks among `board_squares` disjoint occupancy bits each" (g0 input).
    """
    cache: dict[tuple[str, int, int], Wire] = {}
    nodes: list[_Node] = []
    black_entry = _threshold_chain(
        "b", board_squares, black_total, TERMINAL_1, cache, nodes
    )
    root = _threshold_chain("w", board_squares, white_total, black_entry, cache, nodes)
    return Bdd(root=root, nodes=tuple(nodes))
