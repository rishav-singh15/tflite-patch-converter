"""Emit one patched TFLite graph from a tile plan.

    model input -> slice -> replicated prefix -> crop -.
    model input -> slice -> replicated prefix -> crop --+-> rows -> cut tensor -> original suffix
    ...                                                -'

Original tensors keep their indices, so the public interface, the signatures and the suffix
are untouched. Replicated operators point at the original weight and bias tensors; only
activations are new. The prefix activations that no operator uses any more stay in the
tensor list as unreferenced entries.

The packed layout changes only how the input QUANTIZE sees its data. The image 1xHxWxC is
viewed as 1xHx(W*C/8)x8, each tile is sliced and quantized in that view, and a second
RESHAPE returns the tile to 1xhxwxC. RESHAPE keeps row-major order and QUANTIZE works value
by value, so the result is identical. Under Vela it matters a lot: a sliced 3-channel tile
is stored with its channels padded to 16, while the packed tile is stored at its own size.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
from ai_edge_litert import schema_py_generated as schema

from .geometry import PACKED_DEPTH, Plan, Span, plan_tiles
from .graph import Graph, Region, ids, to_bytes

_OP, _OPTIONS = schema.BuiltinOperator, schema.BuiltinOptions


@dataclass(frozen=True)
class Conversion:
    data: bytes
    region: Region
    plan: Plan


def add_padding(full, shape, y: int, x: int) -> tuple[int, int, int, int]:
    """Keep each real value on the same side of LiteRT 2.5's 16-element ADD tail.

    The optimized kernel rounds the last N % 16 values differently, both for
    two inputs of equal shape and for an input plus one scalar constant. If no tail pixel reaches this tile, make its length a multiple
    of 16. Otherwise preserve the distance from the last pixel and the original
    remainder. When the tail spans rows, preserve the full row pitch too.
    """
    _, height, width, channels = full
    _, h, w, _ = shape
    tail = height * width * channels % 16
    bottom, right = height - y - h, width - x - w
    if (bottom * width + right) * channels >= tail:
        tail = bottom = right = 0
    if not tail and h * w * channels % 16 == 0:
        return 0, 0, 0, 0
    min_h = h + bottom
    min_w = max(w + right, min(width, (tail + channels - 1) // channels))
    # The full shape is always a solution for a tail tile. Only residues matter.
    _, rows, cols = min(
        (a * b, a, b)
        for a in range(min_h, min_h + 16)
        for b in range(min_w, min_w + 16)
        if (not tail or b <= width) and a * b * channels % 16 == tail
    )
    return rows - min_h, bottom, cols - w - right, right


class Patcher:
    def __init__(self, graph: Graph, region: Region, plan: Plan):
        self.graph, self.region, self.plan = graph, region, plan
        self.model = copy.deepcopy(graph.model)
        self.tensors = self.model.subgraphs[0].tensors
        self.operators: list[schema.OperatorT] = []
        self._constants: dict[tuple[int, ...], int] = {}

    # Building blocks -----------------------------------------------------------------

    def _opcode(self, builtin: int, version: int) -> int:
        codes = self.model.operatorCodes
        for index, code in enumerate(codes):
            if max(code.builtinCode, code.deprecatedBuiltinCode) == builtin and code.version == version:
                return index
        code = schema.OperatorCodeT()
        code.builtinCode, code.deprecatedBuiltinCode, code.version = builtin, min(builtin, 127), version
        codes.append(code)
        return len(codes) - 1

    def _activation(self, like: int, shape, name: str) -> int:
        """A new activation with the type and quantization of an original tensor."""
        tensor = copy.copy(self.tensors[like])
        tensor.name, tensor.shape = name.encode(), np.array(shape, np.int32)
        tensor.shapeSignature, tensor.buffer = None, 0
        self.tensors.append(tensor)
        return len(self.tensors) - 1

    def _constant(self, values) -> int:
        values = tuple(int(v) for v in values)
        if values not in self._constants:
            buffer = schema.BufferT()
            buffer.data = np.frombuffer(np.array(values, "<i4").tobytes(), np.uint8)
            self.model.buffers.append(buffer)
            tensor = schema.TensorT()
            tensor.name = f"patch_const_{'_'.join(map(str, values))}".encode()
            tensor.type, tensor.shape = schema.TensorType.INT32, np.array([len(values)], np.int32)
            tensor.buffer, tensor.hasRank = len(self.model.buffers) - 1, True
            self.tensors.append(tensor)
            self._constants[values] = len(self.tensors) - 1
        return self._constants[values]

    def _operator(self, builtin: int, version: int, inputs, output: int, kind: int, options) -> None:
        op = schema.OperatorT()
        op.opcodeIndex = self._opcode(builtin, version)
        op.inputs, op.outputs = np.array(inputs, np.int32), np.array([output], np.int32)
        op.builtinOptionsType, op.builtinOptions = kind, options
        self.operators.append(op)

    def _version(self, t: int) -> int:
        """SLICE and CONCATENATION need operator version 2 for INT8 and version 1 for UINT8."""
        return 2 if self.tensors[t].type == schema.TensorType.INT8 else 1

    def slice(self, source: int, rows, cols, name: str) -> int:
        """Copy a height/width window. A window that covers the whole tensor adds nothing."""
        _, height, width, channels = ids(self.tensors[source].shape)
        if (rows.lo, cols.lo, rows.hi, cols.hi) == (0, 0, height, width):
            return source
        shape = (1, rows.size, cols.size, channels)
        output = self._activation(source, shape, name)
        begin, size = self._constant((0, rows.lo, cols.lo, 0)), self._constant(shape)
        self._operator(_OP.SLICE, self._version(source), (source, begin, size), output,
                       _OPTIONS.SliceOptions, schema.SliceOptionsT())
        return output

    def concat(self, sources: list[int], axis: int, name: str, output: int | None = None) -> int:
        shape = ids(self.tensors[sources[0]].shape)
        shape[axis] = sum(ids(self.tensors[t].shape)[axis] for t in sources)
        if output is None:
            output = self._activation(sources[0], shape, name)
        options = schema.ConcatenationOptionsT()
        options.axis = axis
        self._operator(_OP.CONCATENATION, self._version(output), sources, output,
                       _OPTIONS.ConcatenationOptions, options)
        return output

    def reshape(self, source: int, shape, name: str) -> int:
        output = self._activation(source, shape, name)
        options = schema.ReshapeOptionsT()
        options.newShape = np.array(shape, np.int32)
        self._operator(_OP.RESHAPE, 1, (source, self._constant(shape)), output,
                       _OPTIONS.ReshapeOptions, options)
        return output

    def _is_scalar(self, t: int) -> bool:
        return t < len(self.graph.tensors) and self.graph.is_constant(t) and math.prod(self.graph.shape(t)) == 1

    def _pad_add(self, op, old, shape, top, bottom, left, right, name):
        """Extend the ADD inputs at their own zero points, then discard every extra position."""
        _, h, w, channels = shape
        padded = (1, h + top + bottom, w + left + right, channels)
        pads = self._constant((0, 0, top, bottom, left, right, 0, 0))
        self.tensors[pads].shape = np.array([4, 2], np.int32)
        for i, t in enumerate(op.inputs):
            if self._is_scalar(t):
                continue
            dest = self._activation(t, padded, f"{name}/t{old}_pad{i}")
            self._operator(_OP.PAD, 2, (t, pads), dest, _OPTIONS.PadOptions, schema.PadOptionsT())
            op.inputs[i] = dest
        output = self._activation(old, padded, f"{name}/t{old}_sum")
        op.outputs = np.array([output], np.int32)
        self.operators.append(op)
        return self.slice(output, Span(top, top + h), Span(left, left + w), f"{name}/t{old}")

    # The patched graph ---------------------------------------------------------------

    def tile(self, image: int, r: int, c: int) -> int:
        """Replicate the region for one tile and return its cropped cut activation."""
        row, col = self.plan.rows[r], self.plan.cols[c]
        name, source, packed = f"tile_r{r}c{c}", self.region.source, self.plan.layout == "packed"
        columns = col.read
        if packed:
            channels = self.graph.shape(source)[3]
            columns = Span(columns.lo * channels // PACKED_DEPTH, columns.hi * channels // PACKED_DEPTH)
        local = {source: self.slice(image, row.read, columns, f"{name}/input")}
        for index in self.region.ops:
            op = copy.copy(self.graph.ops[index])
            old = ids(op.outputs)[0]
            shape = (1, row.local[old].length, col.local[old].length, self.graph.shape(old)[3])
            inputs = ids(op.inputs)
            op.inputs = np.array([local.get(t, t) for t in inputs], np.int32)
            if self.graph.op_name(index) == "ADD" and all(self.graph.shape(t) == self.graph.shape(old) or self._is_scalar(t) for t in inputs):
                pads = add_padding(self.graph.shape(old), shape, row.local[old].origin, col.local[old].origin)
                if any(pads):
                    local[old] = self._pad_add(op, old, shape, *pads, name)
                    continue
            view = packed and source in inputs
            if view:
                output = self._activation(old, (1, row.read.size, columns.size, PACKED_DEPTH), f"{name}/t{old}_packed")
            else:
                output = self._activation(old, shape, f"{name}/t{old}")
            op.outputs = np.array([output], np.int32)
            self.operators.append(op)
            local[old] = self.reshape(output, shape, f"{name}/t{old}") if view else output
        return self.slice(local[self.region.cut], row.crop, col.crop, f"{name}/keep")

    def build(self) -> bytes:
        grid, cut, image = range(self.plan.grid), self.region.cut, self.region.source
        if self.plan.layout == "packed":
            _, height, width, channels = self.graph.shape(image)
            image = self.reshape(image, (1, height, width * channels // PACKED_DEPTH, PACKED_DEPTH), "input_packed")
        rows = [self.concat([self.tile(image, r, c) for c in grid], 2, f"row_{r}") for r in grid]
        self.concat(rows, 1, "", output=cut)
        replaced = set(self.region.ops)
        suffix = [op for index, op in enumerate(self.graph.ops) if index not in replaced]
        self.model.subgraphs[0].operators = self.operators + suffix
        return to_bytes(self.model)


def convert(
    graph: Graph, cut: int, grid: int, partition: str = "equal", layout: str = "auto"
) -> Conversion:
    """Patch everything before `cut` on a grid x grid tiling. The input graph is not modified."""
    region = graph.region(cut)
    plan = plan_tiles(graph, region, grid, partition, layout)
    return Conversion(Patcher(graph, region, plan).build(), region, plan)
