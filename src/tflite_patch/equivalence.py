"""Check that a patched model equals its original: structure, interface and values.

The structural check reads both files from disk and does not use anything the converter
remembers. The value check runs both files in LiteRT on the same arrays and compares bytes.
There is no tolerance anywhere: one different element fails the variant. The structure is
always checked first, because LiteRT can abort the whole process on a damaged file.
"""

from __future__ import annotations

import hashlib
import itertools
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

from .geometry import AXES, GRIDS, Axis, Span
from .graph import ConversionError, Graph, ids

PLUMBING = {"SLICE", "CONCATENATION", "RESHAPE", "PAD"}
KERNELS = {
    "builtin": OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    "reference": OpResolverType.BUILTIN_REF,
    "xnnpack": OpResolverType.BUILTIN,  # what LiteRT uses by default; public outputs only
}


class Mismatch(Exception):
    """The patched model differs from the original."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Mismatch(message)


def _same(a, b) -> bool:
    """Deep equality of schema objects, arrays and scalars. Arrays are compared by their bits."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return a is not None and b is not None and np.shape(a) == np.shape(b) and np.asarray(a).tobytes() == np.asarray(b).tobytes()
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(map(_same, a, b))
    if hasattr(a, "__dict__"):
        return type(a) is type(b) and all(_same(v, getattr(b, k)) for k, v in vars(a).items())
    return a == b


# Structure -----------------------------------------------------------------------------


def seams(patched: Graph, cut: int) -> tuple[list[int], list[int]]:
    """Row and column boundaries of the tiles at the cut, read back from the join operators."""

    def parts(t: int, axis: int) -> list[int]:
        index = patched.producer.get(t)
        joined = index is not None and patched.op_name(index) == "CONCATENATION"
        if not joined or getattr(patched.ops[index].builtinOptions, "axis", None) != axis:
            raise Mismatch(f"tensor {t} is not joined along {AXES[axis]}; is this a patched model with this cut?")
        inputs = ids(patched.ops[index].inputs)
        _require(len(inputs) in GRIDS and len(set(inputs)) == len(inputs) and min(inputs) >= 0,
                 f"tensor {t} must join 2, 3 or 4 distinct parts")
        _require(all(len(patched.shape(i)) == 4 for i in inputs), f"tensor {t} is joined from parts that are not 4-D")
        return inputs

    rows = parts(cut, 1)
    layouts = [[patched.shape(t)[2] for t in parts(row, 2)] for row in rows]
    _require(all(sizes == layouts[0] for sizes in layouts), "tile rows have different column boundaries")
    heights = [patched.shape(row)[1] for row in rows]
    _require(len(rows) == len(layouts[0]) and min(heights + layouts[0]) > 0
             and patched.shape(cut)[1:3] == (sum(heights), sum(layouts[0])), "invalid grid or join dimensions")
    return [0, *itertools.accumulate(heights)], [0, *itertools.accumulate(layouts[0])]


def compare_structure(original: Graph, patched: Graph, cut: int) -> dict:
    """Prove that the patch only replicated the region and left everything else alone."""
    region = original.region(cut)
    a, b = original.model, patched.model
    for field in ("version", "description", "metadata", "metadataBuffer", "signatureDefs"):
        _require(_same(getattr(a, field), getattr(b, field)), f"model field {field} changed")
    _require(original.subgraph.name == patched.subgraph.name, "subgraph name changed")
    _require(original.inputs == patched.inputs, "public inputs changed")
    _require(original.outputs == patched.outputs, "public outputs changed")
    for what, old, new in (
        ("tensor", original.tensors, patched.tensors),
        ("buffer", a.buffers, b.buffers),
        ("operator code", a.operatorCodes, b.operatorCodes),
    ):
        for index, item in enumerate(old):
            _require(index < len(new) and _same(item, new[index]), f"{what} {index} changed")

    kept = [op for index, op in enumerate(original.ops) if index not in region.ops]
    split = len(patched.ops) - len(kept)
    _require(split > 0, "the patched model has too few operators")
    for old, new in zip(kept, patched.ops[split:], strict=True):
        _require(_same(old, new), "the operators after the cut changed")

    def signature(graph: Graph, index: int):
        """What must survive replication: operator, options, constants, output quantization."""
        op = graph.ops[index]
        constants = tuple(t if t < 0 or graph.is_constant(t) else None for t in ids(op.inputs))
        out, options = graph.tensors[ids(op.outputs)[0]], op.builtinOptions
        q = out.quantization
        fields = tuple(sorted((k, str(v)) for k, v in vars(options).items())) if options else ()
        scale = q and (np.asarray(q.scale).tobytes(), tuple(ids(q.zeroPoint)), q.quantizedDimension)
        return op.opcodeIndex, fields, constants, out.type, scale

    rows, cols = seams(patched, cut)
    tiles = (len(rows) - 1) * (len(cols) - 1)
    wanted = Counter(signature(original, index) for index in region.ops)
    found, plumbing = Counter(), Counter()
    for index in range(split):
        _require(len(ids(patched.ops[index].outputs)) == 1, f"{patched.label(index)} does not have exactly one output")
        code = b.operatorCodes[patched.ops[index].opcodeIndex]
        _require(not code.customCode, f"unexpected custom operator at {patched.label(index)}")
        key = signature(patched, index)
        if key in wanted:
            found[key] += 1
            continue
        name, op = patched.op_name(index), patched.ops[index]
        _require(name in PLUMBING, f"{patched.label(index)} is neither an exact copy of an original "
                                   "operator nor a slice, join or reshape")
        inputs = ids(op.inputs)
        _require(bool(inputs) and min(inputs) >= 0, f"invalid inputs of {patched.label(index)}")
        if name != "CONCATENATION":
            _require(len(inputs) == (3 if name == "SLICE" else 2) and patched.activation_inputs(index) == inputs[:1],
                     f"invalid arguments to {patched.label(index)}")
        else:
            _require(getattr(op.builtinOptions, "fusedActivationFunction", None) == 0,
                     f"{patched.label(index)} is not a copy-only join")
        out = patched.tensors[ids(op.outputs)[0]]
        for t in patched.activation_inputs(index):
            source = patched.tensors[t]
            _require(
                source.type == out.type and _same(source.quantization, out.quantization),
                f"{patched.label(index)} changes the type or quantization of its data",
            )
        plumbing[name] += 1
    _require(found == Counter({key: n * tiles for key, n in wanted.items()}),
             "the replicated operators differ from the original region")
    stale = {ids(original.ops[i].outputs)[0] for i in region.ops} - {cut}
    _require(not stale & (set(patched.producer) | set(patched.consumers)), "a replaced activation is still used")

    # Counts alone cannot detect a rewired residual branch or reuse of the
    # same tile twice. Follow ordered edges back from each kept rectangle.
    used = set()
    for row in ids(patched.ops[patched.producer[cut]].inputs):
        for leaf in ids(patched.ops[patched.producer[row]].inputs):
            pending, mapping = [(cut, leaf)], {}
            while pending:
                old, new = pending.pop()
                while new in patched.producer and patched.op_name(patched.producer[new]) in ("SLICE", "RESHAPE", "PAD"):
                    new = ids(patched.ops[patched.producer[new]].inputs)[0]
                if old not in original.producer:
                    _require(old == new, f"wrong tile source or constant for tensor {old}")
                    continue
                if old in mapping:
                    _require(mapping[old] == new, f"tile branch for tensor {old} was rewired")
                    continue
                i, j = original.producer[old], patched.producer.get(new)
                _require(j is not None and j < split and j not in used and signature(original, i) == signature(patched, j),
                         f"incorrect tile wiring at original tensor {old}")
                _require(_same(original.tensors[old].quantization, patched.tensors[new].quantization),
                         f"quantization of copied tensor {old} changed")
                used.add(j)
                mapping[old] = new
                pending.extend(zip(ids(original.ops[i].inputs), ids(patched.ops[j].inputs), strict=True))

    shared = {t for index in region.ops for t in ids(original.ops[index].inputs) if t >= 0 and original.is_constant(t)}
    for t in shared:
        inside = sum(ids(original.ops[index].inputs).count(t) for index in region.ops)
        _require(len(patched.consumers[t]) == len(original.consumers[t]) + (tiles - 1) * inside,
                 f"constant tensor {t} is not reused once per tile")
    return {
        "tiles": tiles,
        "row_boundaries": rows,
        "column_boundaries": cols,
        "replicated_operators": len(region.ops) * tiles,
        "added_operators": dict(sorted(plumbing.items())),
        "suffix_operators": len(kept),
        "shared_constant_tensors": len(shared),
        "shared_constant_bytes": sum(len(a.buffers[original.tensors[t].buffer].data) for t in shared),
        "added_constant_bytes": sum(buffer.data.nbytes for buffer in b.buffers[len(a.buffers):] if buffer.data is not None),
    }


# Interface -----------------------------------------------------------------------------


def load_interpreter(path: str | Path, kernels: str) -> Interpreter:
    """A single-threaded LiteRT interpreter with one of the kernel sets above."""
    try:
        interpreter = Interpreter(
            model_path=str(path),
            num_threads=1,
            experimental_op_resolver_type=KERNELS[kernels],
            experimental_preserve_all_tensors=kernels != "xnnpack",
        )
        interpreter.allocate_tensors()
    except (ValueError, RuntimeError) as error:
        raise Mismatch(f"LiteRT cannot load {Path(path).name}: {str(error).splitlines()[0]}") from error
    return interpreter


def load_both(original: str | Path, patched: str | Path, kernels: str) -> list[Interpreter]:
    """Both files in LiteRT. An original that does not load is an unusable input, not a difference."""
    try:
        first = load_interpreter(original, kernels)
    except Mismatch as error:
        raise ConversionError(str(error)) from error
    return [first, load_interpreter(patched, kernels)]


def compare_interface(original: str | Path, patched: str | Path) -> dict:
    """Compare what an application sees after loading each file, in API order."""
    a, b = load_both(original, patched, "builtin")
    for side in ("get_input_details", "get_output_details"):
        before, after = getattr(a, side)(), getattr(b, side)()
        _require(len(before) == len(after), f"{side}: the number of tensors changed")
        for x, y in zip(before, after):
            for key in ("name", "index", "dtype", "shape", "shape_signature"):
                _require(np.array_equal(x[key], y[key]), f"{x['name']}: {key} changed")
            for key, value in x["quantization_parameters"].items():
                _require(np.array_equal(value, y["quantization_parameters"][key]), f"{x['name']}: {key} changed")
    _require(a.get_signature_list() == b.get_signature_list(), "the signature list changed")

    # The converter's own tensors must be stored with the shape that LiteRT infers. Tensors of the
    # original only have to come out as before, because the original may store outdated shapes:
    # TensorFlow writes batch 1 behind SPACE_TO_BATCH_ND where the runtime computes 4.
    first_new, stored = len(Graph.load(original).tensors), Graph.load(patched)
    before = {detail["index"]: tuple(detail["shape"]) for detail in a.get_tensor_details()}
    for detail in b.get_tensor_details():
        t, shape = detail["index"], tuple(detail["shape"])
        if t >= first_new and t in stored.producer:
            _require(shape == stored.shape(t), f"LiteRT infers a different shape for tensor {t} than the file stores")
        elif t in stored.producer:
            _require(shape == before.get(t), f"LiteRT infers a different shape for tensor {t} than in the original")
    return {"inputs": len(a.get_input_details()), "outputs": len(a.get_output_details()),
            "signatures": sorted(a.get_signature_list())}


# Values --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Probe:
    stage: str  # "cut", "int8 head" or "output"
    tensor: int


def probes(graph: Graph, cut: int) -> list[Probe]:
    """The cut, the integer tensor behind every dequantized output, and every public output."""
    heads = [
        ids(graph.ops[graph.producer[t]].inputs)[0]
        for t in graph.outputs
        if t in graph.producer and graph.op_name(graph.producer[t]) == "DEQUANTIZE"
    ]
    return [Probe("cut", cut), *(Probe("int8 head", t) for t in heads), *(Probe("output", t) for t in graph.outputs)]


def compare_arrays(expected: np.ndarray, actual: np.ndarray) -> dict:
    """Count differing elements. Floats are compared by their bits, integers also by error."""
    if expected.dtype != actual.dtype or expected.shape != actual.shape:
        raise Mismatch(f"{expected.dtype}{expected.shape} became {actual.dtype}{actual.shape}")
    bits = np.dtype(f"u{expected.dtype.itemsize}")
    wrong = np.ascontiguousarray(expected).view(bits) != np.ascontiguousarray(actual).view(bits)
    result = {"mismatches": int(np.count_nonzero(wrong)), "max_error": 0, "first": None,
              "equal": expected.tobytes() == actual.tobytes()}
    if result["mismatches"]:
        wide = np.float64 if expected.dtype.kind == "f" else np.int64
        result["max_error"] = np.abs(expected.astype(wide) - actual.astype(wide)).max().item()
        where = tuple(int(i) for i in np.argwhere(wrong)[0])
        result["first"] = {"at": where, "original": expected[where].item(), "patched": actual[where].item()}
    return result


class Pair:
    """Both models loaded side by side in separate interpreters."""

    def __init__(self, original: str | Path, patched: str | Path, cut: int, kernels: str = "builtin"):
        self.files = [Path(original).read_bytes(), Path(patched).read_bytes()]
        _require(self.files[0] != self.files[1], "both paths contain the same model")
        self.graph, self.patched = map(Graph.from_bytes, self.files)
        self.region = self.graph.region(cut)
        self.rows, self.cols = seams(self.patched, cut)
        self.structure = compare_structure(self.graph, self.patched, cut)
        self.interpreters = load_both(original, patched, kernels)
        self.probes = [p for p in probes(self.graph, cut) if kernels != "xnnpack" or p.stage == "output"]

    def compare(self, image: np.ndarray) -> list[dict]:
        """Run both models on one input and compare every probe."""
        rng = np.random.default_rng(0)
        for t in self.graph.inputs:
            value = image
            if t != self.region.source:  # inputs that only feed the suffix
                shape = self.graph.shape(t)
                dtype = np.dtype(self.graph.type_name(t).lower())
                value = rng.normal(size=shape).astype(dtype) if dtype.kind == "f" else rng.integers(0, 100, shape, dtype)
            for interpreter in self.interpreters:
                interpreter.set_tensor(t, value)
        for interpreter in self.interpreters:
            interpreter.invoke()
        results = []
        for probe in self.probes:
            result = compare_arrays(*(i.get_tensor(probe.tensor) for i in self.interpreters))
            if probe.stage == "cut" and result["first"]:
                _, y, x, _ = result["first"]["at"]
                result["first"]["nearest_seam"] = {
                    "row": min(self.rows, key=lambda b: abs(b - y)),
                    "column": min(self.cols, key=lambda b: abs(b - x)),
                }
            results.append({"stage": probe.stage, "tensor": probe.tensor, **result})
        return results

    def inputs(self) -> Iterator[tuple[str, str, np.ndarray]]:
        """(name, how it was made, array) for the general and the seam-focused inputs."""
        t, tensor = self.region.source, self.graph.tensors[self.region.source]
        dtype = np.dtype(self.graph.type_name(t).lower())
        points = ids(tensor.quantization.zeroPoint) if tensor.quantization else []
        zero = points[0] if points else 0
        yield from general_inputs(self.graph.shape(t), dtype)
        yield from seam_inputs(self.graph.shape(t), dtype, zero, *self._edges())

    def _edges(self):
        """Per axis: input positions on both sides of every seam, and the farthest pixels each tile needs."""
        beside, farthest = [], []
        for axis, edges in zip(AXES, (self.rows, self.cols)):
            line = Axis(self.graph, self.region, axis)
            size = line.length[self.region.source]
            inner = [edge * line.stride for edge in edges[1:-1]]
            beside.append(sorted({min(max(p + d, 0), size - 1) for p in inner for d in (-1, 0)}))
            needs = [line.required_input(Span(lo, hi)) for lo, hi in itertools.pairwise(edges)]
            farthest.append(sorted({p for n in needs for p in (n.lo, n.hi - 1)}))
        return beside, farthest


def general_inputs(shape, dtype) -> Iterator[tuple[str, str, np.ndarray]]:
    """The 17 inputs used in Week 1, expressed for any 8-bit input type."""
    low = int(np.iinfo(dtype).min)
    _, height, width, channels = shape
    y, x = np.indices((height, width))

    def image(plane) -> np.ndarray:
        return np.broadcast_to((plane + low)[None, :, :, None], shape).astype(dtype)

    for level in (0, 127, 128, 255):
        yield f"constant_{level}", f"every value {level + low}", image(np.full((height, width), level))
    yield "checkerboard", "((x + y) % 2) * 255", image((x + y) % 2 * 255)
    yield "horizontal_ramp", "x * 255 // (W - 1)", image(x * 255 // max(width - 1, 1))
    yield "vertical_ramp", "y * 255 // (H - 1)", image(y * 255 // max(height - 1, 1))
    rng = np.random.default_rng(42)
    for i in range(10):
        yield f"random_{i}", f"default_rng(42), draw {i}", rng.integers(low, low + 256, shape, dtype)


def seam_inputs(shape, dtype, zero: int, beside, farthest) -> Iterator[tuple[str, str, np.ndarray]]:
    """Patterns that change sharply exactly where a wrong halo, crop or padding would show."""
    low, high = int(np.iinfo(dtype).min), int(np.iinfo(dtype).max)
    _, height, width, channels = shape
    border = [[0, size // 2, size - 1] for size in (height, width)]

    def points(ys, xs, background: int, value: int, one_channel: bool = False) -> np.ndarray:
        out = np.full(shape, background, dtype)
        for n, (y, x) in enumerate(itertools.product(ys, xs)):
            out[0, y, x, n % channels if one_channel else slice(None)] = value
        return out

    near = [sorted({*b, *e}) for b, e in zip(beside, border)]
    yield "seam_points_high", "max impulses beside every seam and on the border, real-zero background", points(*near, zero, high)
    yield "seam_points_low", "min impulses beside every seam and on the border, max background", points(*near, high, low)
    yield "seam_points_channel", "as seam_points_high, one channel per impulse", points(*near, zero, high, True)
    yield "halo_points_high", "max impulses on the farthest pixels each tile depends on", points(*farthest, zero, high)
    yield "halo_points_low", "min impulses on the farthest pixels each tile depends on, max background", points(*farthest, high, low)
    # Whole lines reach the output through more paths than single pixels do, which matters
    # when pooling or rounding would swallow an isolated change.
    rng = np.random.default_rng(43)
    rows, columns = np.isin(np.arange(height), farthest[0]), np.isin(np.arange(width), farthest[1])
    halo = np.broadcast_to((rows[:, None] | columns[None, :])[None, :, :, None], shape)
    yield "halo_lines_high", "max lines through the farthest pixels, real-zero background", np.where(halo, high, zero).astype(dtype)
    noise = rng.choice(np.array([low, high], dtype), shape)
    yield "halo_lines_noise", "min/max noise on the same lines, default_rng(43) draw 0", np.where(halo, noise, zero).astype(dtype)
    for axis, name in ((1, "rows"), (2, "columns")):
        index = np.arange(shape[axis])
        stripes = np.where(index % 2, high, low)
        lines = np.where(np.isin(index, beside[axis - 1]), stripes, zero)
        view = [1, 1, 1, 1]
        view[axis] = -1
        for kind, recipe, values in (
            ("seam", f"max/min lines on both sides of every seam along {AXES[axis]}", lines),
            ("stripes", f"alternating one-pixel max/min {name}", stripes),
        ):
            yield f"{kind}_{name}", recipe, np.broadcast_to(values.reshape(view), shape).astype(dtype)
    faint = np.clip(zero + rng.integers(-2, 3, shape), low, high)
    yield "near_zero_noise", "within 2 steps of real zero, default_rng(43) draw 1", faint.astype(dtype)
    yield "extreme_noise", "only min and max, default_rng(43) draw 2", rng.choice(np.array([low, high], dtype), shape)


def run_inputs(pair: Pair, inputs) -> Iterator[dict]:
    """One summary row per input. `details` keeps the per-tensor results for diagnostics."""
    for name, recipe, image in inputs:
        details = pair.compare(image)
        row = {"input": name, "recipe": recipe, "input_sha256": hashlib.sha256(image.tobytes()).hexdigest()}
        for stage in ("cut", "int8 head", "output"):
            part = [d for d in details if d["stage"] == stage]
            key = stage.replace(" ", "_")
            row[f"{key}_tensors"] = " ".join(str(d["tensor"]) for d in part)
            row[f"{key}_mismatches"] = sum(d["mismatches"] for d in part)
            row[f"{key}_max_error"] = max((d["max_error"] for d in part), default=0)
        row["pass"] = all(d["equal"] and not d["mismatches"] for d in details)
        yield {**row, "details": details, "image": image}


def verify(original: str | Path, patched: str | Path, cut: int) -> dict:
    """Every check for one pair of files. Raises Mismatch on the first structural difference."""
    pair = Pair(original, patched, cut)
    interface = compare_interface(original, patched)
    rows = list(run_inputs(pair, pair.inputs()))
    return {"structure": pair.structure, "interface": interface, "rows": rows}


__all__ = ["KERNELS", "Mismatch", "Pair", "compare_arrays", "compare_interface", "compare_structure", "general_inputs",
           "load_interpreter", "probes", "run_inputs", "seam_inputs", "seams", "verify"]
