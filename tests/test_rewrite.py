"""The emitted file: sharing, serialization and everything that must stay untouched."""

from collections import Counter

import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as schema

from tflite_patch import convert
from tflite_patch.equivalence import Mismatch, compare_structure, seams
from tflite_patch.graph import ConversionError, Graph, ids, to_bytes


def patched(models, name, grid=3, **options):
    graph = Graph.load(models.path[name])
    cut = models.tensors[name]["cut"]
    result = convert(graph, cut, grid, **options)
    return graph, Graph.from_bytes(result.data), cut, result


@pytest.mark.parametrize("name", ["pool", "branch", "odd", "resize", "interleaved"])
@pytest.mark.parametrize("grid", [2, 3, 4])
def test_only_the_region_is_replicated(models, name, grid):
    before, after, cut, result = patched(models, name, grid)
    facts = compare_structure(before, after, cut)
    assert facts["tiles"] == grid * grid
    assert facts["replicated_operators"] == grid * grid * len(result.region.ops)
    assert facts["suffix_operators"] == len(before.ops) - len(result.region.ops)
    new_codes = after.model.operatorCodes[len(before.model.operatorCodes):]
    names = {schema.BuiltinOperator.SLICE, schema.BuiltinOperator.CONCATENATION, schema.BuiltinOperator.RESHAPE}
    assert {code.builtinCode for code in new_codes} <= names


def test_weights_are_shared_not_copied(models):
    before, after, cut, _ = patched(models, "branch", 4)
    facts = compare_structure(before, after, cut)
    assert facts["shared_constant_tensors"] == 14  # filter and bias of seven convolutions
    assert facts["added_constant_bytes"] < 600  # only slice and reshape arguments
    for index in range(len(after.ops)):
        for t in ids(after.ops[index].inputs)[1:]:
            if after.op_name(index) in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                assert t < len(before.tensors)


def test_public_interface_order_and_signatures_survive(models):
    before, after, _, _ = patched(models, "branch")
    t = models.tensors["branch"]
    assert after.outputs == before.outputs == (t["coarse"], t["fine"])  # not sorted
    signature = after.model.signatureDefs[0]
    assert [(o.name, o.tensorIndex) for o in signature.outputs] == [(b"fine", t["fine"]), (b"coarse", t["coarse"])]


def test_resize_after_the_cut_is_preserved(models):
    before, after, _, _ = patched(models, "resize")
    count = Counter(after.op_name(index) for index in range(len(after.ops)))
    assert count["RESIZE_BILINEAR"] == 1


def test_interleaved_operator_appears_once(models):
    before, after, _, _ = patched(models, "interleaved", 4)
    t = models.tensors["interleaved"]["unrelated"]
    assert sum(t in ids(op.outputs) for op in after.ops) == 1


def test_buffers_are_aligned_as_the_schema_requires(models):
    _, _, _, result = patched(models, "pool")
    root = schema.Model.GetRootAsModel(result.data, 0)
    offsets = [b._tab.Vector(b._tab.Offset(4)) for i in range(root.BuffersLength()) if (b := root.Buffers(i)).DataLength()]
    assert offsets and all(offset % 16 == 0 for offset in offsets)


def test_conversion_is_deterministic_and_leaves_its_input_alone(models):
    graph, cut = Graph.load(models.path["branch"]), models.tensors["branch"]["cut"]
    before = to_bytes(graph.model)
    assert convert(graph, cut, 3).data == convert(graph, cut, 3).data
    assert to_bytes(graph.model) == before


def test_layouts(models):
    _, after, _, result = patched(models, "branch")
    assert result.plan.layout == "packed"  # 56 x 3 values per row divide by 8
    quantized = [after.shape(ids(op.outputs)[0]) for i, op in enumerate(after.ops) if after.op_name(i) == "QUANTIZE"]
    assert len(quantized) == 9 and all(shape[3] == 8 for shape in quantized)
    assert patched(models, "branch", layout="plain")[3].plan.layout == "plain"
    assert patched(models, "pool")[3].plan.layout == "plain"  # there is no QUANTIZE to repack
    with pytest.raises(ConversionError, match="packed layout needs"):
        patched(models, "pool", layout="packed")


def test_uneven_boundaries_are_read_back_from_the_file(models):
    _, after, cut, result = patched(models, "odd", 4)
    rows, cols = seams(after, cut)
    assert rows == [t.keep.lo for t in result.plan.rows] + [after.shape(cut)[1]]
    assert len({b - a for a, b in zip(cols, cols[1:])}) == 2  # 27 columns cannot split evenly


def test_refused_requests(models):
    graph, t = Graph.load(models.path["pool"]), models.tensors["pool"]
    for grid in (0, 1, 5):
        with pytest.raises(ConversionError, match=f"grid {grid} is not supported; choose one of 2, 3, 4"):
            convert(graph, t["cut"], grid)
    with pytest.raises(ConversionError, match="not a legal cut"):
        convert(graph, 9999, 2)


def test_a_tiling_that_saves_nothing_is_refused():
    from make_fixtures import ModelBuilder

    m = ModelBuilder((1, 16, 16, 2))
    x = m.input
    for _ in range(4):
        x = m.conv(x, 2, 5)
    with pytest.raises(ConversionError, match="every tile of a 2x2 grid would read the whole input"):
        convert(Graph.from_bytes(m.finish([m.conv(x, 2, 1)])), x, 2)


def test_structure_check_compares_floats_by_their_bits(models):
    """An odd value that was already in the original is not a change, and a flipped sign of zero is one."""
    graph, cut = Graph.load(models.path["branch"]), models.tensors["branch"]["cut"]
    head = graph.tensors[models.tensors["branch"]["head"]].quantization
    head.min, head.max = np.array([np.nan], np.float32), np.array([0.0], np.float32)
    after = Graph.from_bytes(convert(graph, cut, 2).data)
    compare_structure(graph, after, cut)
    after.tensors[models.tensors["branch"]["head"]].quantization.max = np.array([-0.0], np.float32)
    with pytest.raises(Mismatch, match="changed"):
        compare_structure(graph, after, cut)


def test_structure_check_notices_tampering(models):
    before, after, cut, _ = patched(models, "branch")

    def tampered(change):
        model = Graph.from_bytes(to_bytes(after.model)).model
        change(model, model.subgraphs[0])
        with pytest.raises(Mismatch) as error:
            compare_structure(before, Graph.from_bytes(to_bytes(model)), cut)
        return str(error.value)

    def weight(model, graph):
        index = graph.tensors[ids(before.ops[1].inputs)[1]].buffer
        data = model.buffers[index].data.copy()
        data[0] ^= 1
        model.buffers[index].data = data

    def outputs(model, graph):
        graph.outputs = graph.outputs[::-1].copy()

    def scale(model, graph):
        clone = next(t for t in graph.tensors if t.name.startswith(b"tile_r1c1/t") and t.quantization is not None)
        clone.quantization.scale = clone.quantization.scale * 2

    def padding(model, graph):
        clone = next(op for i, op in enumerate(graph.operators) if after.op_name(i) == "CONV_2D")
        clone.builtinOptions.padding = schema.Padding.VALID

    def rename(model, graph):
        graph.name = b"other"

    assert "buffer" in tampered(weight)
    assert "subgraph name" in tampered(rename)
    assert "public outputs" in tampered(outputs)
    assert "QUANTIZE is neither an exact copy" in tampered(scale)
    assert "CONV_2D is neither an exact copy" in tampered(padding)
