"""Run original and patched models in LiteRT and compare bytes, including broken converters."""

import copy
import dataclasses
import itertools
import os

import numpy as np
import pytest
from ai_edge_litert.interpreter import Interpreter
from make_fixtures import _OP, ModelBuilder, random_model

from tflite_patch import convert
from tflite_patch.__main__ import main
from tflite_patch.equivalence import (
    KERNELS,
    Mismatch,
    Pair,
    compare_arrays,
    compare_interface,
    compare_structure,
    run_inputs,
    seam_inputs,
    verify,
)
from tflite_patch.geometry import Axis, Span, plan_tiles
from tflite_patch.graph import ConversionError, Graph, ids, to_bytes
from tflite_patch.rewrite import Patcher

# Every named fixture with each cut worth testing.
CASES = [("pool", c) for c in ("same_pool", "after_pool", "valid_pool", "cut", "output")]
CASES += [("branch", c) for c in ("after_stem", "joined", "cut", "head")]
CASES += [("odd", c) for c in ("stride3", "dilated", "cut", "pooled", "output")]
CASES += [("resize", "cut"), ("interleaved", "cut")]


def check(original, path, data, cut, kernels="builtin"):
    path.write_bytes(data)
    pair = Pair(original, path, cut, kernels)
    rows = list(run_inputs(pair, pair.inputs()))
    return pair, rows


@pytest.mark.parametrize("name, tensor", CASES)
def test_fixtures_are_bit_identical(models, tmp_path, name, tensor):
    graph, cut = Graph.load(models.path[name]), models.tensors[name][tensor]
    for grid, partition in itertools.product((2, 3, 4), ("equal", "balanced")):
        try:
            result = convert(graph, cut, grid, partition)
        except ConversionError as error:
            assert "would read the whole input" in str(error)
            continue
        path = tmp_path / f"{grid}{partition}.tflite"
        path.write_bytes(result.data)
        report = verify(models.path[name], path, cut)
        assert len(report["rows"]) == 30
        assert [r["input"] for r in report["rows"] if not r["pass"]] == []


@pytest.mark.parametrize("name", ["pool", "branch", "odd"])
@pytest.mark.parametrize("kernels", ["reference", "xnnpack"])
def test_other_kernel_sets_agree(models, tmp_path, name, kernels):
    graph, cut = Graph.load(models.path[name]), models.tensors[name]["cut"]
    pair, rows = check(models.path[name], tmp_path / "p.tflite", convert(graph, cut, 3).data, cut, kernels)
    assert len(rows) == 30 and all(row["pass"] for row in rows)
    delegated = [any(op["op_name"] == "DELEGATE" for op in i._get_ops_details()) for i in pair.interpreters]
    assert delegated == [kernels == "xnnpack"] * 2


def test_plain_and_packed_layouts_give_the_same_values(models, tmp_path):
    graph, cut = Graph.load(models.path["branch"]), models.tensors["branch"]["cut"]
    for layout in ("plain", "packed"):
        _, rows = check(models.path["branch"], tmp_path / f"{layout}.tflite",
                        convert(graph, cut, 4, layout=layout).data, cut)
        assert all(row["pass"] for row in rows)


def test_outdated_shapes_after_the_cut_are_accepted(models, tmp_path):
    """TensorFlow stores batch 1 behind SPACE_TO_BATCH_ND where the runtime computes 4.

    LiteRT corrects such a shape while loading, and operators after the cut are not ours to judge.
    A wrong shape on a tensor that the converter wrote is still an error.
    """
    cut, source, target = models.tensors["branch"]["cut"], tmp_path / "a.tflite", tmp_path / "b.tflite"
    model = copy.deepcopy(Graph.load(models.path["branch"]).model)
    pool = next(op for op in model.subgraphs[0].operators[::-1] if type(op.builtinOptions).__name__ == "Pool2DOptionsT")
    model.subgraphs[0].tensors[ids(pool.outputs)[0]].shape = np.array([1, 1, 1, 6], np.int32)
    source.write_bytes(to_bytes(model))
    target.write_bytes(convert(Graph.load(source), cut, 2).data)
    assert all(row["pass"] for row in verify(source, target, cut)["rows"])

    patched = Graph.load(target).model
    name = f"tile_r0c1/t{models.tensors['branch']['fork']}".encode()
    next(t for t in patched.subgraphs[0].tensors if t.name == name).shape = np.array([1, 1, 1, 8], np.int32)
    target.write_bytes(to_bytes(patched))
    with pytest.raises(Mismatch, match="infers a different shape"):
        compare_interface(source, target)


def test_pooling_runs_inside_the_tiles_on_all_negative_values(models, tmp_path):
    """Padding a tile with real zero would win every maximum at the frame edge."""
    graph, t = Graph.load(models.path["pool"]), models.tensors["pool"]
    result = convert(graph, t["cut"], 3)
    patched = Graph.from_bytes(result.data)
    pools = [i for i in range(len(patched.ops)) if patched.op_name(i) == "MAX_POOL_2D"]
    assert len(pools) == 2 * 9

    pair, rows = check(models.path["pool"], tmp_path / "p.tflite", result.data, t["cut"])
    assert all(row["pass"] for row in rows)
    zero = int(graph.tensors[t["same_pool"]].quantization.zeroPoint[0])
    image = np.random.default_rng(3).integers(-128, 128, graph.shape(graph.inputs[0]), np.int8)
    assert all(d["equal"] for d in pair.compare(image))
    pooled = pair.interpreters[0].get_tensor(t["same_pool"])
    border = np.concatenate([pooled[0, 0].ravel(), pooled[0, -1].ravel(), pooled[0, :, 0].ravel(), pooled[0, :, -1].ravel()])
    assert border.max() < zero  # so a padded zero would have changed every border value


def test_reference_add_does_not_depend_on_position():
    """Tiling is exact only if a kernel treats every position alike. One bare ADD, all operand pairs.

    The reference kernel passes. The optimized kernel is only reported, because the outcome
    belongs to the runtime: LiteRT 2.5.0 on x86-64 changes 515 of the 65,536 results by one
    step in long tensors, where it uses vector code, and none in 8-element tensors.
    """
    a, b = (g.ravel().astype(np.int8) for g in np.meshgrid(np.arange(-128, 128), np.arange(-128, 128), indexing="ij"))

    def run(length, kernels):
        m = ModelBuilder((1, 1, 1, length), scale=0.055, zero=-102)
        other = m.tensor("other", (1, 1, 1, length), "INT8", 0.03, -98)
        m.graph.inputs.append(other)
        y = m.tensor("sum", (1, 1, 1, length), "INT8", 0.07, -114)
        m.operator(_OP.ADD, 2, [m.input, other], y, "AddOptions", fusedActivationFunction=1, potScaleInt16=False)
        interpreter = Interpreter(model_content=m.finish([y]), num_threads=1, experimental_op_resolver_type=KERNELS[kernels])
        interpreter.allocate_tensors()
        (first, second), (out,) = interpreter.get_input_details(), interpreter.get_output_details()
        parts = []
        for start in range(0, len(a), length):
            interpreter.set_tensor(first["index"], a[start:start + length].reshape(1, 1, 1, -1))
            interpreter.set_tensor(second["index"], b[start:start + length].reshape(1, 1, 1, -1))
            interpreter.invoke()
            parts.append(interpreter.get_tensor(out["index"]).ravel())
        return np.concatenate(parts)

    expected = run(len(a), "reference")
    assert np.array_equal(expected, run(8, "reference"))
    long, short = (int(np.count_nonzero(run(n, "builtin") != expected)) for n in (len(a), 8))
    print(f"optimized ADD differs from the reference for {long} pairs in one long tensor and {short} in 8-element tensors")


RANDOM_GRAPHS = int(os.environ.get("TFLITE_PATCH_RANDOM_GRAPHS", 80))


def test_random_graphs_are_bit_identical(tmp_path):
    """Seeded random networks with odd sizes, strides, dilation, pools, residuals and concats.

    Both kernel sets must agree with their own baseline, including when optimized int8 ADD
    uses different rounding for the last few positions (see docs/design.md).
    """
    converted, seen, moved = 0, set(), []
    for seed in range(RANDOM_GRAPHS):
        source, target = tmp_path / "a.tflite", tmp_path / "b.tflite"
        source.write_bytes(random_model(seed))
        graph, rng = Graph.load(source), np.random.default_rng(10_000 + seed)
        cut = int(rng.choice([c for c in graph.legal_cuts if len(graph.region(c).ops) > 1]))
        try:
            result = convert(graph, cut, int(rng.integers(2, 5)), str(rng.choice(["equal", "balanced"])),
                             str(rng.choice(["auto", "plain"])))
        except ConversionError as error:
            assert "would read the whole input" in str(error), seed
            continue
        target.write_bytes(result.data)
        pair = Pair(source, target, cut, "reference")
        compare_structure(pair.graph, pair.patched, cut)
        compare_interface(source, target)
        limits = np.iinfo(graph.type_name(graph.inputs[0]).lower())
        shape = graph.shape(graph.inputs[0])
        images = (rng.integers(limits.min, limits.max + 1, shape, limits.dtype),
                  rng.choice(np.array([limits.min, limits.max], limits.dtype), shape))
        for image in images:
            bad = [d for d in pair.compare(image) if not d["equal"]]
            assert not bad, (seed, bad[0])
        converted += 1
        operators = {graph.op_name(i) for i in result.region.ops}
        seen |= operators
        optimized = Pair(source, target, cut, "builtin")
        if not all(d["equal"] for image in images for d in optimized.compare(image)):
            moved.append("ADD" in operators)
    assert converted >= 0.95 * RANDOM_GRAPHS
    assert seen == {"QUANTIZE", "CONV_2D", "DEPTHWISE_CONV_2D", "ADD", "CONCATENATION", "MAX_POOL_2D"}
    assert not moved, f"{len(moved)} optimized-kernel graph mismatches"
    print(f"{converted} of {RANDOM_GRAPHS} random graphs converted, all bit-identical")
    print(f"optimized kernels: {len(moved)} of them differ, {moved.count(False)} of those without an ADD before the cut")


# Broken on purpose ---------------------------------------------------------------------


def broken(models, name, change) -> tuple[bytes, int]:
    """Build a model from a damaged plan, skipping the planner's own exactness check."""
    graph, cut = Graph.load(models.path[name]), models.tensors[name]["cut"]
    region = graph.region(cut)
    plan = plan_tiles(graph, region, 3, layout="plain")
    axis = Axis(graph, region, 1)
    rows = list(plan.rows)
    rows[1] = change(axis, rows[1])
    return Patcher(graph, region, dataclasses.replace(plan, rows=tuple(rows))).build(), cut


def short_halo(axis, tile):
    """Read one aligned step too little at the top, with a correct crop for that window."""
    read = Span(tile.read.lo + axis.stride, tile.read.hi)
    local = axis.trace(read)
    shift = local[axis.region.cut].origin
    return dataclasses.replace(tile, read=read, local=local, crop=Span(tile.keep.lo - shift, tile.keep.hi - shift))


def shifted_crop(axis, tile):
    """Read the right window but keep the neighbouring row."""
    return dataclasses.replace(tile, crop=Span(tile.crop.lo - 1, tile.crop.hi - 1))


@pytest.mark.parametrize("name", ["branch", "pool", "odd"])
@pytest.mark.parametrize("change", [short_halo, shifted_crop])
def test_broken_converters_are_caught_at_the_cut(models, tmp_path, name, change):
    data, cut = broken(models, name, change)
    pair, rows = check(models.path[name], tmp_path / "broken.tflite", data, cut)
    failed = [row for row in rows if not row["pass"]]
    assert failed, "no input noticed the damage"
    first = next(d for d in failed[0]["details"] if d["stage"] == "cut")
    lo, hi = pair.rows[1], pair.rows[2]
    assert first["mismatches"] > 0 and first["max_error"] > 0
    assert lo <= first["first"]["at"][1] < hi  # reported inside the damaged tile
    assert first["first"]["nearest_seam"]["row"] in (lo, hi)


@pytest.mark.parametrize("name, hint", [("branch", True), ("pool", False)])
def test_a_difference_with_optimized_kernels_points_to_the_reference_kernels(models, tmp_path, capsys, name, hint):
    """An exact conversion can fail with the optimized kernels if there is an ADD before the cut."""
    data, cut = broken(models, name, short_halo)
    (tmp_path / "p.tflite").write_bytes(data)
    line = ["verify", "--original", str(models.path[name]), "--patched", str(tmp_path / "p.tflite"), "--cut", str(cut)]
    assert main(line) == 1
    assert ("repeat with --kernels reference" in capsys.readouterr().out) == hint
    assert main([*line, "--kernels", "reference"]) == 1
    assert "repeat with --kernels reference" not in capsys.readouterr().out


def test_one_changed_element_is_reported_with_its_position():
    a = np.zeros((1, 8, 8, 4), np.int8)
    b = a.copy()
    b[0, 5, 2, 3] = -128
    result = compare_arrays(a, b)
    assert not result["equal"] and result["mismatches"] == 1
    assert result["max_error"] == 128  # widened before subtracting
    assert result["first"] == {"at": (0, 5, 2, 3), "original": 0, "patched": -128}


def test_floats_are_compared_by_their_bits():
    a = np.array([0.0, np.nan, 1.0], np.float32)
    assert compare_arrays(a, a.copy())["equal"]
    assert compare_arrays(a, np.array([-0.0, np.nan, 1.0], np.float32))["mismatches"] == 1
    with pytest.raises(Mismatch):
        compare_arrays(a, a.astype(np.float64))


def test_a_model_is_never_compared_with_itself(models):
    with pytest.raises(Mismatch, match="both paths contain the same model"):
        Pair(models.path["pool"], models.path["pool"], models.tensors["pool"]["cut"])


def test_seam_inputs_follow_the_input_type():
    for dtype, zero in (("uint8", 0), ("int8", -5)):
        made = list(seam_inputs((1, 30, 20, 3), np.dtype(dtype), zero, [[9, 10], [4, 5]], [[0, 12], [3, 19]]))
        assert len(made) == 13
        assert all(image.dtype == dtype and image.shape == (1, 30, 20, 3) for _, _, image in made)
        points = dict((name, image) for name, _, image in made)["seam_points_high"]
        assert points[0, 10, 5, 0] == np.iinfo(dtype).max and points[0, 20, 8, 0] == zero
