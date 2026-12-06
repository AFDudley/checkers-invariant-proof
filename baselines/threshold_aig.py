"""Pure-Python structurally-hashed AIG -- the Berkeley-ABC baseline's engine.

`abc` is not installed and there is no network egress to fetch it in this
sandbox (checked 2026-12-06). This module builds a real And-Inverter Graph
(AND gates plus free inversion on edges) for the same exact-count predicate
`threshold_bdd` encodes, via a structurally different algorithm -- a
ripple-carry popcount-then-compare arithmetic circuit, not a copy of the
BDD's counting automaton -- and deduplicates gates by structural hashing
(`_Aig.and_gate`'s cache), which is literally ABC's `strash` pass. Full
`resyn2`/`dc2` logic rewriting is ABC-binary-specific and out of reach here;
`node_count` after strash is the honest, reduced metric this module can
produce without that binary, and never counts an input leaf as a gate.
"""

from __future__ import annotations

import dataclasses

# A wire is (node_index, inverted). Node index 0 is the fixed constant-0
# leaf, so (0, False) is constant 0 and (0, True) is constant 1 -- no
# separate constant node needed. A negative index is an input leaf
# (allocated by `alloc_inputs`, never an AND gate); a positive index is an
# AND gate's 1-based position in `_Aig.gate_inputs`. The two namespaces
# never collide, so `node_count` (len(gate_inputs)) never double-counts an
# input as a gate.
Wire = tuple[int, bool]
CONST0: Wire = (0, False)
CONST1: Wire = (0, True)


@dataclasses.dataclass
class _Aig:
    """An AND-Inverter Graph under construction, with structural hashing."""

    gate_inputs: list[tuple[Wire, Wire]] = dataclasses.field(default_factory=list)
    _strash: dict[tuple[Wire, Wire], int] = dataclasses.field(default_factory=dict)
    _next_leaf: int = 0

    def alloc_leaf(self) -> Wire:
        self._next_leaf -= 1
        return (self._next_leaf, False)

    def and_gate(self, a: Wire, b: Wire) -> Wire:
        if a == CONST0 or b == CONST0:
            return CONST0
        if a == CONST1:
            return b
        if b == CONST1:
            return a
        if a == b:
            return a
        key = (a, b) if a <= b else (b, a)
        cached = self._strash.get(key)
        if cached is not None:
            return (cached, False)
        self.gate_inputs.append(key)
        idx = len(self.gate_inputs)
        self._strash[key] = idx
        return (idx, False)

    def not_wire(self, a: Wire) -> Wire:
        return (a[0], not a[1])

    def or_gate(self, a: Wire, b: Wire) -> Wire:
        return self.not_wire(self.and_gate(self.not_wire(a), self.not_wire(b)))

    def xor_gate(self, a: Wire, b: Wire) -> Wire:
        return self.or_gate(
            self.and_gate(a, self.not_wire(b)), self.and_gate(self.not_wire(a), b)
        )

    def node_count(self) -> int:
        return len(self.gate_inputs)

    def simulate(self, leaf_values: dict[int, bool]) -> dict[int, bool]:
        """Evaluate every gate's raw (uninverted) output bit from the leaves.

        `leaf_values` maps each negative leaf index to its input bit; node 0
        is always `False`. Gates are evaluated in creation order, so every
        gate's inputs (lower-indexed gates or leaves) are already resolved.
        """
        values: dict[int, bool] = {0: False, **leaf_values}
        for idx, (a, b) in enumerate(self.gate_inputs, start=1):
            av = values[a[0]] != a[1]
            bv = values[b[0]] != b[1]
            values[idx] = av and bv
        return values

    def read(self, values: dict[int, bool], wire: Wire) -> bool:
        return values[wire[0]] != wire[1]


@dataclasses.dataclass(frozen=True)
class InputBus:
    """`n` fresh AIG leaf wires, each its own negative node index."""

    wires: tuple[Wire, ...]


def alloc_inputs(aig: _Aig, n: int) -> InputBus:
    return InputBus(wires=tuple(aig.alloc_leaf() for _ in range(n)))


def full_adder(aig: _Aig, a: Wire, b: Wire, cin: Wire) -> tuple[Wire, Wire]:
    """Return (sum, carry) for one bit position -- 3 structurally-hashed XORs/ANDs."""
    a_xor_b = aig.xor_gate(a, b)
    s = aig.xor_gate(a_xor_b, cin)
    carry = aig.or_gate(aig.and_gate(a, b), aig.and_gate(a_xor_b, cin))
    return s, carry


def ripple_popcount(aig: _Aig, bits: InputBus, width: int) -> list[Wire]:
    """Accumulate `bits` one at a time into a `width`-bit running total.

    A real ripple-carry adder tree (not a lookup), `width` wide enough to
    hold `len(bits.wires)` (`width = ceil(log2(n + 1))` for `n` input bits).
    """
    acc = [CONST0] * width
    for bit in bits.wires:
        carry = bit
        for i in range(width):
            s, carry = full_adder(aig, acc[i], CONST0, carry)
            acc[i] = s
    return acc


def equals_constant(aig: _Aig, bits: list[Wire], k: int) -> Wire:
    """AND of per-bit XNOR against `k`'s binary expansion -- bitwise equality."""
    out = CONST1
    for i, bit in enumerate(bits):
        target = CONST1 if (k >> i) & 1 else CONST0
        xnor = aig.not_wire(aig.xor_gate(bit, target))
        out = aig.and_gate(out, xnor)
    return out


def _popcount_width(n: int) -> int:
    width = 1
    while (1 << width) <= n:
        width += 1
    return width


@dataclasses.dataclass(frozen=True)
class AigCircuit:
    aig: _Aig
    output: Wire
    white_bus: InputBus
    black_bus: InputBus

    def node_count(self) -> int:
        return self.aig.node_count()

    def evaluate(self, white_bits: list[bool], black_bits: list[bool]) -> bool:
        leaf_values: dict[int, bool] = {}
        for wire, val in zip(self.white_bus.wires, white_bits):
            leaf_values[wire[0]] = val
        for wire, val in zip(self.black_bus.wires, black_bits):
            leaf_values[wire[0]] = val
        values = self.aig.simulate(leaf_values)
        return self.aig.read(values, self.output)


def build_material_slice_aig(
    white_total: int, black_total: int, board_squares: int = 32
) -> AigCircuit:
    """Arithmetic (adder + compare) AIG for the same predicate `threshold_bdd`
    encodes as a counting automaton -- independent construction, same g0
    input shape, so the two baselines' node counts are comparable but not
    the same number by any shared code path.
    """
    aig = _Aig()
    width = _popcount_width(board_squares)
    white_bus = alloc_inputs(aig, board_squares)
    black_bus = alloc_inputs(aig, board_squares)
    white_sum = ripple_popcount(aig, white_bus, width)
    black_sum = ripple_popcount(aig, black_bus, width)
    white_eq = equals_constant(aig, white_sum, white_total)
    black_eq = equals_constant(aig, black_sum, black_total)
    output = aig.and_gate(white_eq, black_eq)
    return AigCircuit(aig=aig, output=output, white_bus=white_bus, black_bus=black_bus)
