"""Plan which input window each tile reads and which cut positions it keeps.

Height and width are independent, so a tile is one row plan crossed with one column plan.
All intervals are half-open and expressed in full-frame coordinates of the tensor they
describe. The planner works in two directions:

backward  from the kept cut positions to the input positions they depend on;
forward   from the chosen input window through every replicated operator, recomputing its
          local output size, padding and origin, and tracking which local values are
          identical to the full-frame values.

The forward trace never trusts the backward result. A plan is accepted only if every kept
position lies in the part proven identical.
"""

from __future__ import annotations

import itertools
from bisect import bisect_left
from dataclasses import dataclass
from math import gcd, lcm, prod

from ai_edge_litert import schema_py_generated as schema

from .graph import ConversionError, Graph, Region, ids

GRIDS = (2, 3, 4)
AXES = {1: "height", 2: "width"}
PARTITIONS = ("equal", "balanced")
LAYOUTS = ("auto", "plain", "packed")
PACKED_DEPTH = 8  # from this depth on, Vela treats a pass-through operator as deep enough


@dataclass(frozen=True, order=True)
class Span:
    lo: int
    hi: int

    @property
    def size(self) -> int:
        return self.hi - self.lo

    def __contains__(self, other: Span) -> bool:
        return self.lo <= other.lo and other.hi <= self.hi

    def __str__(self) -> str:
        return f"[{self.lo},{self.hi})"


@dataclass(frozen=True)
class Window:
    """One axis of a convolution or pooling window. `kernel` includes dilation."""

    kernel: int
    stride: int
    same: bool

    def output_length(self, n: int) -> int:
        return -(-n // self.stride) if self.same else (n - self.kernel) // self.stride + 1

    def pad_before(self, n: int) -> int:
        if not self.same:
            return 0
        return max(0, (self.output_length(n) - 1) * self.stride + self.kernel - n) // 2

    def reads(self, out: Span, n: int) -> Span:
        """Input positions behind an output span, clipped to the frame of length n."""
        lo = out.lo * self.stride - self.pad_before(n)
        hi = (out.hi - 1) * self.stride - self.pad_before(n) + self.kernel
        return Span(max(0, lo), min(n, hi))


@dataclass(frozen=True)
class Local:
    """A patch-local activation: where it starts, how long it is, and what is exact."""

    origin: int
    length: int
    exact: Span


@dataclass(frozen=True)
class AxisTile:
    keep: Span  # cut positions this tile contributes
    need: Span  # smallest input span they depend on
    read: Span  # input span actually sliced, aligned to the padding phase
    local: dict[int, Local]  # every replicated activation, by original tensor index
    crop: Span  # `keep` relative to the local cut tensor


@dataclass(frozen=True)
class Plan:
    cut: int
    grid: int
    partition: str
    layout: str
    stride: tuple[int, int]
    field: tuple[int, int]
    rows: tuple[AxisTile, ...]
    cols: tuple[AxisTile, ...]
    input_size: tuple[int, int]

    @property
    def tiles(self):
        return list(itertools.product(range(self.grid), repeat=2))

    @property
    def largest_read(self) -> tuple[int, int]:
        return max(t.read.size for t in self.rows), max(t.read.size for t in self.cols)

    @property
    def input_overhead(self) -> float:
        """Input pixels read by all tiles divided by pixels in the frame."""
        return sum(t.read.size for t in self.rows) * sum(t.read.size for t in self.cols) / prod(self.input_size)


def operator_window(graph: Graph, index: int, axis: int) -> Window | None:
    """The spatial window of an operator along one axis; None means position-wise."""
    name, op = graph.op_name(index), graph.ops[index]
    options, side = op.builtinOptions, "H" if axis == 1 else "W"
    if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        taps = graph.shape(ids(op.inputs)[1])[axis]
        kernel = (taps - 1) * getattr(options, f"dilation{side}Factor") + 1
    elif name == "MAX_POOL_2D":
        kernel = options.filterHeight if axis == 1 else options.filterWidth
    else:
        return None
    return Window(kernel, getattr(options, f"stride{side}"), options.padding == schema.Padding.SAME)


def packed_width_step(graph: Graph, region: Region) -> int | None:
    """Pixel step on which tiles can be sliced from an 8-deep view of the input.

    The packed layout views 1xHxWxC as 1xHx(W*C/8)x8 for the input QUANTIZE. It needs a
    shallow input read only by QUANTIZE and a row length divisible by 8. Otherwise None.
    """
    _, _, width, channels = graph.shape(region.source)
    readers = {graph.op_name(index) for index in graph.consumers[region.source]}
    if readers != {"QUANTIZE"} or channels >= PACKED_DEPTH or width * channels % PACKED_DEPTH:
        return None
    return PACKED_DEPTH // gcd(channels, PACKED_DEPTH)


class Axis:
    """The tiled region seen along one spatial axis."""

    def __init__(self, graph: Graph, region: Region, axis: int, step: int = 1):
        self.region, self.name = region, AXES[axis]
        self.steps = []  # (operator label, activation inputs, output, window)
        for index in region.ops:
            output = ids(graph.ops[index].outputs)[0]
            window = operator_window(graph, index, axis)
            self.steps.append((graph.label(index), graph.activation_inputs(index), output, window))
        tensors = {region.source} | {step[2] for step in self.steps}
        self.length = {t: graph.shape(t)[axis] for t in tensors}
        self.stride, self.field = self._stride_and_field()
        self.period = lcm(self.stride, step)

    def _stride_and_field(self) -> tuple[int, int]:
        """Total stride and the longest-path receptive field from the input to the cut."""
        stride, field = {self.region.source: 1}, {self.region.source: 1}
        for label, inputs, output, window in self.steps:
            if len({stride[t] for t in inputs}) != 1:
                raise ConversionError(f"{label} merges branches with different strides along {self.name}")
            step, reach = stride[inputs[0]], max(field[t] for t in inputs)
            stride[output] = step * (window.stride if window else 1)
            field[output] = reach + ((window.kernel - 1) * step if window else 0)
            if window and window.output_length(self.length[inputs[0]]) != self.length[output]:
                raise ConversionError(f"{label}: the stored output {self.name} contradicts its options")
        return stride[self.region.cut], field[self.region.cut]

    def required_input(self, keep: Span) -> Span:
        """Backward pass: merge the needs of all branches at every shared ancestor."""
        need = {self.region.cut: keep}
        for _, inputs, output, window in reversed(self.steps):
            for t in inputs:
                span = window.reads(need[output], self.length[t]) if window else need[output]
                old = need.get(t, span)
                need[t] = Span(min(old.lo, span.lo), max(old.hi, span.hi))
        return need[self.region.source]

    def aligned(self, need: Span) -> Span:
        """Grow a span until every replicated operator pads exactly like the original.

        SAME padding depends only on the input length modulo the stride. Starting on a
        multiple of the total stride S, and ending at a position congruent to the frame
        length modulo S, preserves that remainder at every layer. The packed layout uses a
        multiple of S so that slices also fall on whole 8-value groups.
        """
        n, p = self.length[self.region.source], self.period
        return Span(need.lo // p * p, n - (n - need.hi) // p * p)

    def trace(self, read: Span) -> dict[int, Local]:
        """Forward pass: derive local sizes, origins and the exact part of every tensor."""
        local = {self.region.source: Local(read.lo, read.size, read)}
        for label, inputs, output, window in self.steps:
            parts = [local[t] for t in inputs]
            if len({(p.origin, p.length) for p in parts}) != 1:
                raise ConversionError(f"{label}: tile branches cover different {self.name} positions")
            x = parts[0]
            exact = Span(max(p.exact.lo for p in parts), min(p.exact.hi for p in parts))
            if window is None:
                local[output] = Local(x.origin, x.length, exact)
                continue
            n, m = self.length[inputs[0]], self.length[output]
            pad = window.pad_before(n)
            shift = x.origin + pad - window.pad_before(x.length)
            length = window.output_length(x.length)
            if shift % window.stride or length < 1:
                raise ConversionError(f"{label}: tile {read} is out of phase along {self.name}")
            origin = shift // window.stride
            # An output is exact if each in-frame value it reads is exact. Reads beyond a true
            # frame edge are padding in both graphs; reads beyond an inner edge are not.
            lo = 0 if exact.lo == 0 else -(-(exact.lo + pad) // window.stride)
            hi = m if exact.hi == n else (exact.hi + pad - window.kernel) // window.stride + 1
            local[output] = Local(origin, length, Span(max(lo, origin), min(hi, origin + length)))
        return local

    def tile(self, keep: Span) -> AxisTile:
        need = self.required_input(keep)
        read = self.aligned(need)
        local = self.trace(read)
        result = local[self.region.cut]
        if keep not in result.exact:
            raise ConversionError(f"no exact tile for {self.name} positions {keep} (exact part {result.exact})")
        crop = Span(keep.lo - result.origin, keep.hi - result.origin)
        return AxisTile(keep, need, read, local, crop)

    def boundaries(self, grid: int, partition: str) -> list[int]:
        length = self.length[self.region.cut]
        if length < grid:
            raise ConversionError(f"the cut has {self.name} {length}, too small for {grid} tiles")
        if partition == "equal":
            return [i * length // grid for i in range(grid + 1)]
        return self._balanced(length, grid)

    def _balanced(self, length: int, grid: int) -> list[int]:
        """Boundaries with the smallest possible largest window, then the smallest total read.

        Edge tiles have only one halo, so they can keep more positions than inner tiles. The
        start of a window depends only on the tile's first position and its end only on the
        last, so the best boundaries under a size limit follow from a dynamic programme.
        """
        spans = [self.aligned(self.required_input(Span(i, i + 1))) for i in range(length)]

        def size(lo: int, hi: int) -> int:
            return spans[hi - 1].hi - spans[lo].lo

        def within(limit: int) -> list[int] | None:
            best = {0: (0, 0, [0])}  # position: total read, unevenness, boundaries so far
            for _ in range(grid):
                step = {}
                for lo, (total, uneven, path) in best.items():
                    for hi in range(lo + 1, length + 1):
                        if size(lo, hi) > limit:
                            break
                        cost = (total + size(lo, hi), uneven + (hi - lo) ** 2, [*path, hi])
                        if hi not in step or cost < step[hi]:
                            step[hi] = cost
                best = step
            return best[length][2] if length in best else None

        limits = sorted({size(lo, hi) for lo in range(length) for hi in range(lo + 1, length + 1)})
        return within(limits[bisect_left(limits, True, key=lambda limit: within(limit) is not None)])


def plan_tiles(
    graph: Graph, region: Region, grid: int, partition: str = "equal", layout: str = "auto"
) -> Plan:
    """Plan a grid x grid tiling whose kept outputs cover the cut exactly once."""
    for value, choices, what in ((grid, GRIDS, "grid"), (partition, PARTITIONS, "partition"), (layout, LAYOUTS, "layout")):
        if value not in choices:
            raise ConversionError(f"{what} {value} is not supported; choose one of {', '.join(map(str, choices))}")
    step = packed_width_step(graph, region)
    if layout == "packed" and step is None:
        raise ConversionError(
            "the packed layout needs an input of fewer than 8 channels that is read only by "
            "QUANTIZE and whose width x channels is a multiple of 8; use --layout plain"
        )
    layout = "plain" if layout == "plain" or step is None else "packed"
    axes = [Axis(graph, region, axis, step if (AXES[axis], layout) == ("width", "packed") else 1) for axis in AXES]
    tiles = []
    for axis in axes:
        edges = axis.boundaries(grid, partition)
        tiles.append(tuple(axis.tile(Span(lo, hi)) for lo, hi in itertools.pairwise(edges)))
    frame = tuple(axis.length[region.source] for axis in axes)
    if all(t.read.size == n for part, n in zip(tiles, frame) for t in part):
        raise ConversionError(
            f"every tile of a {grid}x{grid} grid would read the whole input "
            f"(receptive field {axes[0].field}x{axes[1].field}); choose an earlier cut"
        )
    return Plan(
        cut=region.cut,
        grid=grid,
        partition=partition,
        layout=layout,
        stride=(axes[0].stride, axes[1].stride),
        field=(axes[0].field, axes[1].field),
        rows=tiles[0],
        cols=tiles[1],
        input_size=frame,
    )
