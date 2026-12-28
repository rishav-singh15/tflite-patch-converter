"""Read a TFLite FlatBuffer, decide which tensors are legal cuts, and save models.

Every fact comes from the serialized graph. An interpreter can add delegate nodes and
resize tensors, so it is never consulted here.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema

TILEABLE = ("QUANTIZE", "CONV_2D", "DEPTHWISE_CONV_2D", "ADD", "CONCATENATION", "MAX_POOL_2D")

# Operators whose options the planner reads. An Add without options is valid and means no activation.
_OPTIONS = {
    "CONV_2D": schema.Conv2DOptionsT,
    "DEPTHWISE_CONV_2D": schema.DepthwiseConv2DOptionsT,
    "CONCATENATION": schema.ConcatenationOptionsT,
    "MAX_POOL_2D": schema.Pool2DOptionsT,
}
_SETTINGS = ("strideH", "strideW", "dilationHFactor", "dilationWFactor", "filterHeight", "filterWidth")

_ACTIVATIONS = schema.ActivationFunctionType
_CLAMPS = (_ACTIVATIONS.NONE, _ACTIVATIONS.RELU, _ACTIVATIONS.RELU_N1_TO_1, _ACTIVATIONS.RELU6)
_INT8, _UINT8 = schema.TensorType.INT8, schema.TensorType.UINT8


def _names(enum) -> dict[int, str]:
    return {value: key for key, value in vars(enum).items() if not key.startswith("_")}


OPERATOR_NAMES = _names(schema.BuiltinOperator)
TYPE_NAMES = _names(schema.TensorType)


class ConversionError(Exception):
    """A refused request. The message gives the cause and, where known, an alternative."""


def ids(vector) -> list[int]:
    """Tensor or operator indices as plain ints; the schema stores empty vectors as None."""
    return [] if vector is None else [int(i) for i in vector]


@dataclass(frozen=True)
class Region:
    """The operators to replicate per tile: every ancestor of the cut, in execution order."""

    cut: int
    source: int
    ops: tuple[int, ...]


class Graph:
    """Indexed view of a single-subgraph model."""

    def __init__(self, model: schema.ModelT):
        if len(model.subgraphs or []) != 1:
            raise ConversionError(
                f"the model has {len(model.subgraphs or [])} subgraphs; only single-subgraph "
                "models (no control flow) are supported"
            )
        self.model = model
        self.subgraph = model.subgraphs[0]
        self.ops = list(self.subgraph.operators or [])
        # Offsets above 1 point behind the FlatBuffer, a layout used for files over 2 GB.
        if any(b.offset > 1 for b in model.buffers) or any(op.largeCustomOptionsOffset > 1 for op in self.ops):
            raise ConversionError("the model stores data behind the FlatBuffer, which is not supported")
        self.tensors = list(self.subgraph.tensors or [])
        self.inputs = tuple(ids(self.subgraph.inputs))
        self.outputs = tuple(ids(self.subgraph.outputs))
        self._check_references()
        self.producer: dict[int, int] = {}
        self.consumers: dict[int, list[int]] = defaultdict(list)
        for index in range(len(self.ops)):
            for t in ids(self.ops[index].inputs):
                if t >= 0:
                    self.consumers[t].append(index)
            for t in ids(self.ops[index].outputs):
                if t in self.producer:
                    raise ConversionError(f"tensor {t} is written by two operators")
                if t >= 0:
                    self.producer[t] = index
        for t, readers in self.consumers.items():
            if self.producer.get(t, -1) >= readers[0]:
                raise ConversionError(f"{self.label(readers[0])} runs before tensor {t} is produced")

    def _check_references(self) -> None:
        """Refuse an index that points nowhere, so that no later lookup can fail on a damaged file."""

        def check(owner: str, kind: str, indices, count: int, lowest: int = 0) -> None:
            for index in indices:
                if not lowest <= index < count:
                    raise ConversionError(f"the TFLite file is damaged: {owner} refers to {kind} {index}")

        check("the interface", "tensor", (*self.inputs, *self.outputs), len(self.tensors))
        for signature in self.model.signatureDefs or []:
            check("signature", "subgraph", [signature.subgraphIndex], 1)
            for item in (signature.inputs or []) + (signature.outputs or []):
                check("signature", "tensor", [item.tensorIndex], len(self.tensors))
        for index, op in enumerate(self.ops):
            check(f"operator {index}", "operator code", [op.opcodeIndex], len(self.model.operatorCodes or []))
            # A missing optional input (e.g. a bias) is -1. Never treat it as a Python array index.
            check(f"operator {index}", "tensor", ids(op.inputs), len(self.tensors), lowest=-1)
            check(f"operator {index}", "tensor", ids(op.outputs), len(self.tensors))
            check(f"operator {index}", "intermediate tensor", ids(op.intermediates), len(self.tensors), lowest=-1)
        for index, tensor in enumerate(self.tensors):
            check(f"tensor {index}", "buffer", [tensor.buffer], len(self.model.buffers))

    @classmethod
    def from_bytes(cls, data: bytes) -> Graph:
        if data[4:8] != b"TFL3":
            raise ConversionError("not a TFLite model: the TFL3 file identifier is missing")
        try:
            model = schema.ModelT.InitFromPackedBuf(data, 0)
            return cls(model)
        except ConversionError:
            raise
        except Exception as error:  # the generated reader raises many types on corrupt data
            raise ConversionError(
                f"the TFLite file is damaged or truncated ({type(error).__name__} while reading it)"
            ) from error

    @classmethod
    def load(cls, path: str | Path) -> Graph:
        try:
            data = Path(path).read_bytes()
        except OSError as error:
            raise ConversionError(f"cannot read {path}: {error.strerror}") from error
        return cls.from_bytes(data)

    # Description helpers -------------------------------------------------------------

    def op_name(self, index: int) -> str:
        code = self.model.operatorCodes[self.ops[index].opcodeIndex]
        # Same rule as the runtime: old files only set the deprecated 8-bit field.
        builtin = max(code.builtinCode, code.deprecatedBuiltinCode)
        if builtin == schema.BuiltinOperator.CUSTOM:
            return (code.customCode or b"CUSTOM").decode(errors="replace")
        return OPERATOR_NAMES.get(builtin, f"BUILTIN_{builtin}")

    def label(self, index: int) -> str:
        return f"op {index} {self.op_name(index)}"

    def shape(self, t: int) -> tuple[int, ...]:
        return tuple(ids(self.tensors[t].shape))

    def type_name(self, t: int) -> str:
        return TYPE_NAMES.get(self.tensors[t].type, "unknown")

    def tensor_name(self, t: int) -> str:
        return (self.tensors[t].name or b"").decode(errors="replace")

    def is_constant(self, t: int) -> bool:
        if t in self.producer or t in self.inputs or self.tensors[t].isVariable:
            return False
        buffer = self.model.buffers[self.tensors[t].buffer]
        return bool(buffer.size or (buffer.data is not None and len(buffer.data)))

    def activation_inputs(self, index: int) -> list[int]:
        """Data inputs of an operator, without constants and absent optional inputs."""
        return [t for t in ids(self.ops[index].inputs) if t >= 0 and not self.is_constant(t)]

    # Cut analysis --------------------------------------------------------------------

    @cached_property
    def _public(self) -> set[int]:
        signatures = self.model.signatureDefs or []
        return set(self.outputs) | {o.tensorIndex for s in signatures for o in s.outputs or []}

    @cached_property
    def _op_problems(self) -> list[str | None]:
        return [self._op_problem(index) for index in range(len(self.ops))]

    def _tensor_problem(self, t: int) -> str | None:
        tensor, shape = self.tensors[t], self.shape(t)
        if tensor.type != _INT8 and not (tensor.type == _UINT8 and t in self.inputs):
            return (
                f"tensor {t} is {self.type_name(t)}; tiled activations must be INT8 "
                "(the model input may also be UINT8 followed by QUANTIZE)"
            )
        if len(shape) != 4 or shape[0] != 1 or min(shape) < 1:
            return f"tensor {t} has shape {list(shape)}; a static 1xHxWxC activation is required"
        if any(size < 0 for size in ids(tensor.shapeSignature)[1:]):
            return f"tensor {t} has a dynamic height, width or channel count"
        q = tensor.quantization
        scale = [] if q is None or q.scale is None else list(q.scale)
        if len(scale) != 1 or not 0 < scale[0] < float("inf") or len(ids(q.zeroPoint)) != 1:
            return f"tensor {t} has no single scale and zero point"
        limits = np.iinfo(np.uint8 if tensor.type == _UINT8 else np.int8)
        if not limits.min <= int(q.zeroPoint[0]) <= limits.max:
            return f"tensor {t} has an out-of-range zero point for {self.type_name(t)}"
        return None

    def _op_problem(self, index: int) -> str | None:
        """Why this operator cannot be replicated per tile, or None if it can."""
        name, op, label = self.op_name(index), self.ops[index], self.label(index)
        code = self.model.operatorCodes[op.opcodeIndex]
        if max(code.builtinCode, code.deprecatedBuiltinCode) == schema.BuiltinOperator.CUSTOM:
            return f"{label} (custom) is not supported inside the tiled region"
        if name not in TILEABLE:
            return f"{label} is not supported inside the tiled region"
        inputs, outputs, sources = ids(op.inputs), ids(op.outputs), self.activation_inputs(index)
        if len(outputs) != 1 or not sources:
            return f"{label} must have one output and at least one activation input"
        counts = {"ADD": (2,), "QUANTIZE": (1,), "MAX_POOL_2D": (1,),
                  "CONV_2D": (2, 3), "DEPTHWISE_CONV_2D": (2, 3)}
        if name in counts and len(inputs) not in counts[name]:
            return f"{label} has an invalid input count ({len(inputs)})"
        if any(t < 0 for t in (inputs[:2] if name.endswith("CONV_2D") else inputs)):
            return f"{label} is missing a required input"
        for t in (*sources, outputs[0]):
            if problem := self._tensor_problem(t):
                return f"{label}: {problem}"
        options, spatial = op.builtinOptions, self.shape(outputs[0])[1:3]
        if name in _OPTIONS and not isinstance(options, _OPTIONS[name]):
            return f"{label} has no valid options"
        if getattr(options, "padding", 0) not in (schema.Padding.SAME, schema.Padding.VALID):
            return f"{label} has an invalid padding mode"
        if any(getattr(options, setting, 1) < 1 for setting in _SETTINGS):
            return f"{label} has a stride, dilation or window below 1"
        if getattr(options, "fusedActivationFunction", _ACTIVATIONS.NONE) not in _CLAMPS:
            return f"{label} has an unsupported fused activation"

        if name == "QUANTIZE" and sources[0] not in self.inputs:
            return f"{label} is not at the model input, the only place QUANTIZE is supported"
        if name != "QUANTIZE" and any(self.tensors[t].type != _INT8 for t in sources):
            return f"{label} reads the UINT8 input directly; a QUANTIZE to INT8 must come first"
        if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            if sources != inputs[:1]:
                return f"{label} has filter or bias values that are not constant"
            taps = self.shape(inputs[1]) if len(inputs) > 1 and inputs[1] >= 0 else ()
            if len(taps) != 4 or min(taps) < 1:
                return f"{label} has no 4-D filter"
        elif name == "ADD":
            for t in inputs:
                size = ((1, 1, 1, 1) + self.shape(t))[-4:][1:3]
                if self.is_constant(t) and size != (1, 1):
                    return f"{label} adds a constant that varies over height or width"
                if not self.is_constant(t) and size != spatial:
                    return f"{label} broadcasts an activation along height or width"
        elif name == "CONCATENATION":
            if options.axis not in (-1, 3):
                return f"{label} joins along axis {options.axis}; only channel concatenation can be tiled"
            if len(sources) != len(inputs):
                return f"{label} joins a constant with full height and width"
        return None

    def _ancestors(self, cut: int) -> tuple[int, ...]:
        found, pending = set(), [self.producer[cut]]
        while pending:
            index = pending.pop()
            if index not in found:
                found.add(index)
                pending += [self.producer[t] for t in ids(self.ops[index].inputs) if t in self.producer]
        return tuple(sorted(found))

    def cut_problems(self, cut: int) -> list[str]:
        """Every reason the tensor is not a legal cut. An empty list means it is legal."""
        if any(self.op_name(index) == "ethos-u" for index in range(len(self.ops))):
            return ["this file was already compiled by Vela; convert the original model instead"]
        if not 0 <= cut < len(self.tensors):
            return [f"tensor {cut} does not exist; the model has tensors 0 to {len(self.tensors) - 1}"]
        if cut in self.inputs:
            return [f"tensor {cut} is a model input, so there is nothing before it to tile"]
        if cut not in self.producer:
            kind = "a constant" if self.is_constant(cut) else "not produced by any operator"
            return [f"tensor {cut} is {kind}, not an activation"]

        region = self._ancestors(cut)
        problems = [p for index in region if (p := self._op_problems[index])]
        if problems:
            return problems
        read = {t for index in region for t in self.activation_inputs(index)}
        sources = sorted(t for t in read if t not in self.producer)
        if len(sources) != 1 or sources[0] not in self.inputs:
            return [f"the operators before tensor {cut} read tensors {sources}; exactly one model input is supported"]

        # The cut must be the only value that leaves the region. Anything else that is read
        # later, or is public, means a residual, concat or input skip has been split.
        for t in sorted(read - {cut}):
            outside = [index for index in self.consumers[t] if index not in region]
            if outside or t in self._public:
                reader = f"read by {self.label(outside[0])}" if outside else "a public output"
                problems.append(
                    f"tensor {t} also crosses the cut ({reader}), so a branch would be split"
                )
        return problems

    @cached_property
    def legal_cuts(self) -> tuple[int, ...]:
        """All legal cut tensors in execution order."""
        return tuple(t for t in sorted(self.producer, key=self.producer.get) if not self.cut_problems(t))

    def region(self, cut: int) -> Region:
        """The replicated region for a cut, or a ConversionError explaining the refusal."""
        if problems := self.cut_problems(cut):
            lines = [f"tensor {cut} is not a legal cut", *problems]
            if any("not supported inside" in problem for problem in problems):
                lines.append(f"supported operators: {', '.join(TILEABLE)}")
            position = self.producer.get(cut)
            if position is not None and self.legal_cuts:
                before = [t for t in self.legal_cuts if self.producer[t] < position]
                after = [t for t in self.legal_cuts if self.producer[t] > position]
                near = [f"{t[0]} {where}" for t, where in ((before[-1:], "before"), (after[:1], "after")) if t]
                lines.append(f"nearest legal cuts: {', '.join(near)}")
            raise ConversionError("\n  ".join(lines))
        ops = self._ancestors(cut)
        source = next(t for t in self.activation_inputs(ops[0]) if t in self.inputs)
        return Region(cut, source, ops)


class _AlignedBuffer(schema.BufferT):
    """A buffer packed on the 16-byte boundary that the TFLite schema asks for.

    The generated Python packer ignores `force_align: 16` and aligns byte data to 4.
    """

    def Pack(self, builder):  # noqa: N802 - overrides the generated method
        if self.data is None or not len(self.data):
            return super().Pack(builder)
        payload = np.asarray(self.data, np.uint8).tobytes()
        builder.Prep(16, len(payload))
        vector = builder.CreateByteVector(payload)
        schema.BufferStart(builder)
        schema.BufferAddData(builder, vector)
        schema.BufferAddOffset(builder, self.offset)
        schema.BufferAddSize(builder, self.size)
        return schema.BufferEnd(builder)


def to_bytes(model: schema.ModelT) -> bytes:
    """Serialize a model. The result depends only on the model's contents."""
    model = copy.copy(model)
    model.buffers = [_AlignedBuffer(b.data, b.offset, b.size) for b in model.buffers]
    builder = flatbuffers.Builder(1 << 20)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    return bytes(builder.Output())
