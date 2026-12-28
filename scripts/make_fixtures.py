"""Build small int8 TFLite models from scratch, without TensorFlow.

The models are written operator by operator through the TFLite schema, so what a test needs
(a pool with negative inputs, an odd stride, a skip edge) is certain to be in the file.
Weights are seeded random values with per-channel scales. After each operator the partial
model is run on random data to choose the output scale and zero point, as post-training
quantization does, so every activation has its own parameters and uses most of its range.

    python scripts/make_fixtures.py --out build/fixtures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter, OpResolverType

from tflite_patch.graph import to_bytes

_OP, _OPT, _TYPE = schema.BuiltinOperator, schema.BuiltinOptions, schema.TensorType
_ACT = schema.ActivationFunctionType
_SPREAD = 3.0  # typical real value of an activation, so that RELU6 and RELU_N1_TO_1 both bite


class ModelBuilder:
    """Appends operators to one subgraph. Tensors are referred to by index."""

    def __init__(self, shape, dtype: str = "INT8", scale: float = 0.05, zero: int = 3, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.model, self.graph = schema.ModelT(), schema.SubGraphT()
        self.model.version, self.model.description = 3, b"tflite-patch fixture"
        self.model.subgraphs, self.model.operatorCodes = [self.graph], []
        self.model.buffers = [schema.BufferT()]
        self.graph.tensors, self.graph.operators, self.graph.name = [], [], b"main"
        self.graph.inputs = [self.tensor("input", shape, dtype, scale, zero)]
        self.input = self.graph.inputs[0]
        self._level: dict[int, float] = {}  # measured root mean square per activation

    # Tensors -------------------------------------------------------------------------

    def tensor(self, name, shape, dtype, scale=None, zero=0, data=None, axis=0) -> int:
        tensor = schema.TensorT()
        tensor.name, tensor.type, tensor.hasRank = str(name).encode(), getattr(_TYPE, dtype), True
        tensor.shape = np.array(shape, np.int32)
        if scale is not None:
            q = schema.QuantizationParametersT()
            q.scale = np.atleast_1d(np.asarray(scale, np.float32))
            q.zeroPoint = np.broadcast_to(np.asarray(zero, np.int64), q.scale.shape).copy()
            q.quantizedDimension = axis
            tensor.quantization = q
        if data is not None:
            buffer = schema.BufferT()
            buffer.data = np.frombuffer(np.ascontiguousarray(data).tobytes(), np.uint8)
            self.model.buffers.append(buffer)
            tensor.buffer = len(self.model.buffers) - 1
        self.graph.tensors.append(tensor)
        return len(self.graph.tensors) - 1

    def shape(self, t) -> tuple[int, ...]:
        return tuple(int(n) for n in self.graph.tensors[t].shape)

    def quant(self, t) -> tuple[float, int]:
        q = self.graph.tensors[t].quantization
        return float(q.scale[0]), int(q.zeroPoint[0])

    def measure(self, t) -> np.ndarray:
        """Real values of an activation for one random input."""
        self.graph.outputs = np.array([t], np.int32)
        interpreter = Interpreter(model_content=to_bytes(self.model), num_threads=1,
                                  experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        interpreter.allocate_tensors()
        rng = np.random.default_rng(1)
        for detail in interpreter.get_input_details():
            limits = np.iinfo(detail["dtype"])
            interpreter.set_tensor(detail["index"], rng.integers(limits.min, limits.max + 1, detail["shape"], detail["dtype"]))
        interpreter.invoke()
        scale, zero = self.quant(t)
        return (interpreter.get_tensor(interpreter.get_output_details()[0]["index"]).astype(np.float64) - zero) * scale

    def level(self, t) -> float:
        if t not in self._level:
            self._level[t] = max(float(np.sqrt(np.mean(self.measure(t) ** 2))), 1e-3)
        return self._level[t]

    def calibrated(self, t, quant=None) -> int:
        """Give a new activation its final scale and zero point."""
        q = self.graph.tensors[t].quantization
        if quant is None:
            values = self.measure(t)
            scale = max(np.ptp(values), 0.05) / 200
            quant = scale, int(np.clip(round(self.rng.integers(-126, -96) - values.min() / scale), -128, 127))
        q.scale, q.zeroPoint = np.array([quant[0]], np.float32), np.array([quant[1]], np.int64)
        return t

    def operator(self, code: int, version: int, inputs, output: int, kind: str | None, **options) -> int:
        known = [(c.builtinCode, c.version) for c in self.model.operatorCodes]
        if (code, version) not in known:
            entry = schema.OperatorCodeT()
            entry.builtinCode, entry.deprecatedBuiltinCode, entry.version = code, min(code, 127), version
            self.model.operatorCodes.append(entry)
            known.append((code, version))
        op = schema.OperatorT()
        op.opcodeIndex = known.index((code, version))
        op.inputs, op.outputs = np.array(inputs, np.int32), np.array([output], np.int32)
        if kind:
            op.builtinOptionsType = getattr(_OPT, kind)
            op.builtinOptions = getattr(schema, f"{kind}T")()
            for key, value in options.items():
                assert hasattr(op.builtinOptions, key), key
                setattr(op.builtinOptions, key, value)
        self.graph.operators.append(op)
        return output

    # Operators -----------------------------------------------------------------------

    @staticmethod
    def _length(n, k, s, same) -> int:
        return -(-n // s) if same else (n - k) // s + 1

    def _filter(self, x, channels, weight_shape, axis, offset):
        """Random per-channel filter and bias. `offset` shifts the output by that many spreads."""
        weights = self.rng.integers(-127, 128, weight_shape, np.int8)
        gain = _SPREAD / (self.level(x) * np.sqrt(np.prod(weight_shape) / channels) * 73)
        weight_scale = (gain * self.rng.uniform(0.7, 1.4, channels)).astype(np.float32)
        bias_scale = np.float32(self.quant(x)[0]) * weight_scale
        bias = np.round(self.rng.normal(offset, 0.3, channels) * _SPREAD / bias_scale).astype(np.int32)
        n = len(self.graph.operators)
        return [x, self.tensor(f"filter_{n}", weight_shape, "INT8", weight_scale, 0, weights, axis),
                self.tensor(f"bias_{n}", [channels], "INT32", bias_scale, 0, bias)]

    def conv(self, x, channels, kernel=3, stride=1, same=True, dilation=1, act="NONE", offset=0.0, quant=None) -> int:
        (kh, kw), (sh, sw), (dh, dw) = (np.broadcast_to(v, 2).tolist() for v in (kernel, stride, dilation))
        _, h, w, c = self.shape(x)
        inputs = self._filter(x, channels, (channels, kh, kw, c), 0, offset)
        size = (1, self._length(h, (kh - 1) * dh + 1, sh, same), self._length(w, (kw - 1) * dw + 1, sw, same), channels)
        y = self.tensor(f"conv_{len(self.graph.operators)}", size, "INT8", 0.5, 0)
        self.operator(_OP.CONV_2D, 3, inputs, y, "Conv2DOptions", padding=0 if same else 1, strideH=sh, strideW=sw,
                      dilationHFactor=dh, dilationWFactor=dw, fusedActivationFunction=getattr(_ACT, act))
        return self.calibrated(y, quant)

    def depthwise(self, x, kernel=3, stride=1, same=True, dilation=1, act="NONE", multiplier=1, quant=None) -> int:
        (kh, kw), (dh, dw) = (np.broadcast_to(v, 2).tolist() for v in (kernel, dilation))
        _, h, w, c = self.shape(x)
        channels = c * multiplier
        inputs = self._filter(x, channels, (1, kh, kw, channels), 3, 0.0)
        size = (1, self._length(h, (kh - 1) * dh + 1, stride, same), self._length(w, (kw - 1) * dw + 1, stride, same), channels)
        y = self.tensor(f"depthwise_{len(self.graph.operators)}", size, "INT8", 0.5, 0)
        self.operator(_OP.DEPTHWISE_CONV_2D, 3, inputs, y, "DepthwiseConv2DOptions", padding=0 if same else 1,
                      strideH=stride, strideW=stride, depthMultiplier=multiplier, dilationHFactor=dh,
                      dilationWFactor=dw, fusedActivationFunction=getattr(_ACT, act))
        return self.calibrated(y, quant)

    def pool(self, x, kernel=2, stride=2, same=False, act="NONE") -> int:
        (kh, kw), (sh, sw) = (np.broadcast_to(v, 2).tolist() for v in (kernel, stride))
        _, h, w, c = self.shape(x)
        size = (1, self._length(h, kh, sh, same), self._length(w, kw, sw, same), c)
        y = self.tensor(f"pool_{len(self.graph.operators)}", size, "INT8", *self.quant(x))
        return self.operator(_OP.MAX_POOL_2D, 2, [x], y, "Pool2DOptions", padding=0 if same else 1, strideH=sh, strideW=sw,
                             filterHeight=kh, filterWidth=kw, fusedActivationFunction=getattr(_ACT, act))

    def add(self, a, b, act="NONE") -> int:
        y = self.tensor(f"add_{len(self.graph.operators)}", self.shape(a), "INT8", 0.5, 0)
        self.operator(_OP.ADD, 2, [a, b], y, "AddOptions", fusedActivationFunction=getattr(_ACT, act), potScaleInt16=False)
        return self.calibrated(y)

    def concat(self, parts, axis=3) -> int:
        size = list(self.shape(parts[0]))
        size[axis] = sum(self.shape(t)[axis] for t in parts)
        y = self.tensor(f"concat_{len(self.graph.operators)}", size, "INT8", *self.quant(parts[0]))
        return self.operator(_OP.CONCATENATION, 2, parts, y, "ConcatenationOptions", axis=axis)

    def quantize(self, x, scale=None, zero=None) -> int:
        old_scale, old_zero = self.quant(x)
        shift = 128 if self.graph.tensors[x].type == _TYPE.UINT8 else 0
        y = self.tensor(f"quantize_{len(self.graph.operators)}", self.shape(x), "INT8",
                        scale or old_scale, old_zero - shift if zero is None else zero)
        return self.operator(_OP.QUANTIZE, 1, [x], y, "QuantizeOptions")

    def dequantize(self, x) -> int:
        y = self.tensor(f"dequantize_{len(self.graph.operators)}", self.shape(x), "FLOAT32")
        return self.operator(_OP.DEQUANTIZE, 2, [x], y, None)

    def resize(self, x, factor=2) -> int:
        _, h, w, c = self.shape(x)
        size = self.tensor(f"size_{len(self.graph.operators)}", [2], "INT32", data=np.array([h * factor, w * factor], np.int32))
        y = self.tensor(f"resize_{len(self.graph.operators)}", (1, h * factor, w * factor, c), "INT8", *self.quant(x))
        return self.operator(_OP.RESIZE_BILINEAR, 3, [x, size], y, "ResizeBilinearOptions", halfPixelCenters=True)

    def finish(self, outputs, signature=None) -> bytes:
        """`signature` maps public names to tensors; its order may differ from the output order."""
        self.graph.inputs, self.graph.outputs = np.array(self.graph.inputs, np.int32), np.array(outputs, np.int32)
        if signature:
            def entry(name, t):
                item = schema.TensorMapT()
                item.name, item.tensorIndex = name.encode(), int(t)
                return item
            definition = schema.SignatureDefT()
            definition.signatureKey, definition.subgraphIndex = b"serving_default", 0
            definition.inputs = [entry("image", self.input)]
            definition.outputs = [entry(name, t) for name, t in signature.items()]
            self.model.signatureDefs = [definition]
        return to_bytes(self.model)


# Named fixtures ------------------------------------------------------------------------


def pool_model() -> tuple[bytes, dict]:
    """Direct int8 input; SAME and VALID pools inside the prefix; the first pool sees only negatives."""
    m = ModelBuilder((1, 61, 47, 3), scale=0.04, zero=11, seed=1)
    a = m.conv(m.input, 8, 3, offset=-6.0)  # the bias pushes every real value below zero
    b = m.pool(a, 3, 2, same=True)
    c = m.depthwise(b, 3, act="RELU_N1_TO_1")
    d = m.pool(c, (2, 3), 1, same=False, act="RELU")
    e = m.conv(d, 12, 3, act="RELU6")
    f = m.conv(e, 5, 1)
    return m.finish([f]), {"negative": a, "same_pool": b, "after_pool": c, "valid_pool": d, "cut": e, "output": f}


def branch_model() -> tuple[bytes, dict]:
    """uint8 input with QUANTIZE; residual Add inside a two-branch concat; two float heads."""
    m = ModelBuilder((1, 64, 56, 3), "UINT8", 1 / 255, 0, seed=2)
    q = m.quantize(m.input)
    a = m.conv(q, 8, 3, 2, act="RELU6")
    fork = m.conv(a, 8, 1, act="RELU")
    x = m.depthwise(fork, 3)
    x = m.conv(x, 8, 1)
    residual = m.add(fork, x, act="RELU6")
    left = m.conv(residual, 6, 3)
    right = m.conv(m.pool(a, 3, 1, same=True), 10, 1, quant=m.quant(left))
    joined = m.concat([left, right])
    cut = m.depthwise(joined, 3, 2, act="RELU6")
    head = m.conv(cut, 6, 3)
    coarse = m.conv(m.pool(head, 2, 2), 4, 1)
    fine_out, coarse_out = m.dequantize(head), m.dequantize(coarse)
    names = {"after_stem": a, "fork": fork, "in_residual": x, "residual": residual, "left": left,
             "joined": joined, "cut": cut, "head": head, "fine": fine_out, "coarse": coarse_out}
    return m.finish([coarse_out, fine_out], {"fine": fine_out, "coarse": coarse_out}), names


def odd_model() -> tuple[bytes, dict]:
    """Odd rectangular frame, stride 3, dilation, VALID and even kernels, int8 output."""
    m = ModelBuilder((1, 101, 83, 2), scale=0.03, zero=-7, seed=3)
    a = m.conv(m.input, 6, 5, 3, act="RELU")
    b = m.conv(a, 6, 3, dilation=2)
    c = m.depthwise(b, 2, 1, same=False, multiplier=2)
    d = m.pool(c, 2, 2, same=True)
    e = m.conv(d, 4, 3, same=False)
    return m.finish([e]), {"stride3": a, "dilated": b, "cut": c, "pooled": d, "output": e}


def resize_model() -> tuple[bytes, dict]:
    """ResizeBilinear between two legal positions: fine after the cut, refused before it."""
    m = ModelBuilder((1, 40, 48, 3), scale=0.05, zero=2, seed=4)
    a = m.conv(m.input, 6, 3, 2, act="RELU6")
    b = m.conv(a, 6, 3)
    c = m.resize(b)
    d = m.conv(c, 4, 3)
    return m.finish([d]), {"before": a, "cut": b, "resized": c, "after": d}


def interleaved_model() -> tuple[bytes, dict]:
    """A second input whose operator is stored between the operators of the tiled region."""
    m = ModelBuilder((1, 32, 36, 3), scale=0.05, zero=1, seed=5)
    other = m.tensor("other", (1, 16, 18, 4), "INT8", 0.05, -3)
    m.graph.inputs.append(other)
    a = m.conv(m.input, 6, 3, 2)
    unrelated = m.conv(other, 6, 1)
    cut = m.conv(a, 6, 3)
    y = m.conv(m.add(cut, unrelated), 3, 1)
    return m.finish([y]), {"first": a, "unrelated": unrelated, "cut": cut, "output": y}


def input_skip_model() -> tuple[bytes, dict]:
    """The model input is also added after the network, so no inner tensor is a legal cut."""
    m = ModelBuilder((1, 24, 24, 4), scale=0.05, zero=1, seed=6)
    a = m.conv(m.input, 4, 3)
    b = m.conv(a, 4, 3)
    return m.finish([m.add(m.input, b)]), {"first": a, "second": b}


FIXTURES = {
    "pool": pool_model,
    "branch": branch_model,
    "odd": odd_model,
    "resize": resize_model,
    "interleaved": interleaved_model,
    "input_skip": input_skip_model,
}


def random_model(seed: int) -> bytes:
    """A random but valid int8 network: chains, residuals and concats of windowed operators."""
    rng = np.random.default_rng(seed)
    pick = lambda *values: values[int(rng.integers(len(values)))]  # noqa: E731
    height, width = (int(n) for n in rng.integers(30, 97, 2))
    uint8 = bool(rng.integers(2))
    m = ModelBuilder((1, height, width, pick(1, 2, 3, 3, 4)), "UINT8" if uint8 else "INT8",
                     0.02, pick(0, 9, 128) if uint8 else pick(-128, -5, 40), seed)
    x = m.quantize(m.input) if uint8 or rng.integers(3) == 0 else m.input

    def act():
        return pick("NONE", "NONE", "RELU", "RELU6", "RELU_N1_TO_1")

    def window(x, stride=True, same=None):
        """One windowed operator that leaves at least 8 rows and columns."""
        room = min(m.shape(x)[1:3])
        s = pick(1, 1, 2, 3) if stride and room >= 24 else 1
        k = pick(1, 2, 3, 3, 4, 5)
        d = pick(1, 1, 2) if s == 1 and k > 1 else 1
        same = bool(rng.integers(2)) if same is None else same
        same = same or room < 20
        kind = pick("conv", "conv", "depthwise", "pool")
        if kind == "pool":
            return m.pool(x, k, s, same, act())
        if kind == "depthwise":
            return m.depthwise(x, k, s, same, d, act())
        return m.conv(x, pick(3, 5, 8), k, s, same, d, act())

    for _ in range(int(rng.integers(2, 6))):
        block = pick("window", "window", "residual", "concat")
        if block == "window":
            x = window(x)
        elif block == "residual":
            y = m.conv(window(x, False, True), m.shape(x)[3], pick(1, 3), act=act())
            x = m.add(x, y, act()) if rng.integers(2) else m.add(y, x, act())
        else:
            parts = []
            for _ in range(int(rng.integers(2, 4))):
                branch = window(x, False, True) if rng.integers(2) else x
                parts.append(m.conv(branch, pick(2, 4, 7), pick(1, 3), quant=m.quant(parts[0]) if parts else None))
            x = m.concat(parts)
    y = m.conv(x, 4, 3)
    return m.finish([m.dequantize(y) if rng.integers(2) else y])


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the named fixture models.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, build in FIXTURES.items():
        data, tensors = build()
        (args.out / f"{name}.tflite").write_bytes(data)
        print(f"{name}.tflite  {len(data)} bytes  {tensors}")


if __name__ == "__main__":
    main()
