"""Cut analysis: what is accepted, what is refused, and whether the message helps."""

import copy

import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as schema
from make_fixtures import ModelBuilder

from tflite_patch import convert
from tflite_patch.graph import ConversionError, Graph, to_bytes


def refusal(graph: Graph, cut: int) -> str:
    with pytest.raises(ConversionError) as error:
        graph.region(cut)
    return str(error.value)


def test_legal_cuts_are_found_without_model_knowledge(models):
    expected = {
        "pool": ["negative", "same_pool", "after_pool", "valid_pool", "cut", "output"],
        "branch": ["after_stem", "joined", "cut", "head"],
        "odd": ["stride3", "dilated", "cut", "pooled", "output"],
        "resize": ["before", "cut"],
        "interleaved": ["first", "cut"],
    }
    for name, wanted in expected.items():
        legal = Graph.load(models.path[name]).legal_cuts
        for tensor in wanted:
            assert models.tensors[name][tensor] in legal, (name, tensor)


@pytest.mark.parametrize("inside", ["fork", "in_residual", "residual", "left"])
def test_cuts_inside_residual_and_concat_blocks_are_refused(models, inside):
    graph, t = Graph.load(models.path["branch"]), models.tensors["branch"]
    message = refusal(graph, t[inside])
    assert f"tensor {t['after_stem']} also crosses the cut" in message
    assert f"nearest legal cuts: {t['after_stem']} before, {t['joined']} after" in message


def test_resize_is_named_with_its_index(models):
    graph, t = Graph.load(models.path["resize"]), models.tensors["resize"]
    message = refusal(graph, t["resized"])
    assert "op 2 RESIZE_BILINEAR is not supported inside the tiled region" in message
    assert "supported operators: QUANTIZE, CONV_2D" in message
    assert f"nearest legal cuts: {t['cut']} before" in message
    graph.region(t["cut"])  # the same operator after the cut is no obstacle


def test_a_skip_from_the_model_input_is_a_split_branch(models):
    graph, t = Graph.load(models.path["input_skip"]), models.tensors["input_skip"]
    assert "tensor 0 also crosses the cut (read by op 2 ADD)" in refusal(graph, t["first"])
    assert "tensor 0 also crosses the cut" in refusal(graph, t["second"])


def test_interleaved_operators_are_not_part_of_the_region(models):
    graph, t = Graph.load(models.path["interleaved"]), models.tensors["interleaved"]
    region = graph.region(t["cut"])
    assert region.ops == (0, 2)
    assert graph.producer[t["unrelated"]] == 1
    assert "exactly one model input is supported" in refusal(graph, t["output"])


def test_values_that_are_not_activations(models):
    graph = Graph.load(models.path["pool"])
    constant = next(t for t in range(len(graph.tensors)) if graph.is_constant(t))
    assert "is a constant" in refusal(graph, constant)
    assert "is a model input" in refusal(graph, graph.inputs[0])
    assert "does not exist" in refusal(graph, 10_000)
    assert "does not exist" in refusal(graph, -1)


def edited(models, name, change) -> Graph:
    model = copy.deepcopy(Graph.load(models.path[name]).model)
    change(model, model.subgraphs[0])
    return Graph.from_bytes(to_bytes(model))


def test_unsupported_details_are_refused(models):
    t = models.tensors["branch"]
    join = Graph.load(models.path["branch"]).producer[t["joined"]]

    def tanh(model, graph):
        graph.operators[1].builtinOptions.fusedActivationFunction = schema.ActivationFunctionType.TANH

    def dynamic(model, graph):
        graph.tensors[t["after_stem"]].shapeSignature = np.array([-1, -1, 28, 8], np.int32)

    def spatial_concat(model, graph):
        graph.operators[join].builtinOptions.axis = 1

    def second_subgraph(model, graph):
        model.subgraphs.append(copy.deepcopy(graph))

    def data_behind_the_flatbuffer(model, graph):
        model.buffers[1].offset, model.buffers[1].size = 4096, 16

    assert "unsupported fused activation" in refusal(edited(models, "branch", tanh), t["after_stem"])
    assert "dynamic height, width or channel" in refusal(edited(models, "branch", dynamic), t["after_stem"])
    assert "joins along axis 1" in refusal(edited(models, "branch", spatial_concat), t["joined"])
    with pytest.raises(ConversionError, match="2 subgraphs"):
        edited(models, "branch", second_subgraph)
    with pytest.raises(ConversionError, match="behind the FlatBuffer"):
        edited(models, "branch", data_behind_the_flatbuffer)


def test_dynamic_batch_signature_is_accepted(models):
    """Converters mark the batch as -1 in the signature even though the stored shape is 1."""
    t = models.tensors["branch"]

    def batch(model, graph):
        for tensor in graph.tensors:
            if tensor.shape is not None and len(tensor.shape) == 4 and tensor.shape[0] == 1 and not tensor.buffer:
                tensor.shapeSignature = np.array([-1, *tensor.shape[1:]], np.int32)

    assert t["cut"] in edited(models, "branch", batch).legal_cuts


def test_adds_that_mix_positions_are_refused():
    m = ModelBuilder((1, 24, 24, 4))
    x = m.conv(m.input, 4, 3)
    channel = m.tensor("channel", (1, 1, 1, 4), "INT8", 0.1, 0, np.ones((1, 1, 1, 4), np.int8))
    fine = m.conv(m.add(x, channel), 4, 3)  # one constant per channel is the same at every position
    row = m.tensor("row", (1, 1, 24, 4), "INT8", 0.1, 0, np.ones((1, 1, 24, 4), np.int8))
    varying = m.add(fine, row)
    collapsed = m.pool(varying, 24, 1, same=False)
    broadcast = m.add(varying, collapsed)
    graph = Graph.from_bytes(m.finish([broadcast]))
    assert fine in graph.legal_cuts
    assert "adds a constant that varies over height or width" in refusal(graph, varying)
    assert "broadcasts an activation along height or width" in refusal(graph, broadcast)


def test_uint8_and_float_activations_are_refused(models):
    m = ModelBuilder((1, 16, 16, 3), "UINT8", zero=128)
    y = m.pool(m.input, 2, 2)
    assert "INT8" in refusal(Graph.from_bytes(m.finish([y])), y)
    graph, t = Graph.load(models.path["branch"]), models.tensors["branch"]
    assert "DEQUANTIZE is not supported" in refusal(graph, t["fine"])


@pytest.mark.parametrize("damage", ["empty", "text", "truncated", "header only"])
def test_malformed_files_fail_cleanly(models, tmp_path, damage):
    data = models.path["pool"].read_bytes()
    content = {"empty": b"", "text": b"this is not a model", "truncated": data[: len(data) // 2], "header only": data[:12]}
    path = tmp_path / "broken.tflite"
    path.write_bytes(content[damage])
    with pytest.raises(ConversionError, match="not a TFLite model|damaged or truncated"):
        Graph.load(path)
    with pytest.raises(ConversionError, match="cannot read"):
        Graph.load(tmp_path / "missing.tflite")


def test_references_that_point_nowhere_are_refused(models):
    def opcode(model, graph):
        graph.operators[1].opcodeIndex = 99

    def operand(model, graph):
        graph.operators[1].inputs = np.array([500, 2, 3], np.int32)

    def result(model, graph):
        graph.operators[1].outputs = np.array([500], np.int32)

    def public(model, graph):
        graph.outputs = np.array([500], np.int32)

    def buffer(model, graph):
        graph.tensors[2].buffer = 500

    for change, message in ((opcode, "operator 1 refers to operator code 99"), (operand, "operator 1 refers to tensor 500"),
                            (result, "operator 1 refers to tensor 500"), (public, "the interface refers to tensor 500"),
                            (buffer, "tensor 2 refers to buffer 500")):
        with pytest.raises(ConversionError, match=f"the TFLite file is damaged: {message}"):
            edited(models, "branch", change)


def test_operators_with_impossible_settings_are_refused(models):
    """Each of these used to end in a Python traceback or an abort instead of a refusal."""
    t = models.tensors["branch"]
    join = Graph.load(models.path["branch"]).producer[t["joined"]]

    def foreign_options(model, graph):
        graph.operators[1].builtinOptionsType, graph.operators[1].builtinOptions = schema.BuiltinOptions.SVDFOptions, schema.SVDFOptionsT()

    def no_options(model, graph):
        graph.operators[join].builtinOptionsType, graph.operators[join].builtinOptions = 0, None

    def zero_stride(model, graph):
        graph.operators[1].builtinOptions.strideH = 0

    def flat_filter(model, graph):
        graph.tensors[graph.operators[1].inputs[1]].shape = np.array([216], np.int32)

    def no_scale(model, graph):  # LiteRT aborts the process when it prepares such an Add
        graph.tensors[t["in_residual"]].quantization.scale = None

    for change, cut, message in ((foreign_options, "after_stem", "op 1 CONV_2D has no valid options"),
                                 (no_options, "joined", f"op {join} CONCATENATION has no valid options"),
                                 (zero_stride, "after_stem", "op 1 CONV_2D has a stride, dilation or window below 1"),
                                 (flat_filter, "after_stem", "op 1 CONV_2D has no 4-D filter"),
                                 (no_scale, "joined", f"tensor {t['in_residual']} has no single scale and zero point")):
        assert message in refusal(edited(models, "branch", change), t[cut])


def test_flipped_bits_never_cause_anything_but_a_refusal(models):
    """Damage the graph part of a file one bit at a time. The file may stay usable, but nothing may crash."""
    data, cut = models.path["branch"].read_bytes(), models.tensors["branch"]["cut"]
    root, payload = schema.Model.GetRootAsModel(data, 0), set()
    for buffer in (root.Buffers(i) for i in range(root.BuffersLength())):
        if buffer.DataLength():
            start = buffer._tab.Vector(buffer._tab.Offset(4))
            payload.update(range(start, start + buffer.DataLength()))
    places = [i for i in range(8, len(data)) if i not in payload]  # weights may hold any value
    rng, refused = np.random.default_rng(12), 0
    for _ in range(500):
        damaged = bytearray(data)
        damaged[int(rng.choice(places))] ^= 1 << int(rng.integers(8))
        try:
            graph = Graph.from_bytes(bytes(damaged))
            graph.legal_cuts  # noqa: B018 - what `inspect` evaluates
            convert(graph, cut, 2)
        except ConversionError:
            refused += 1
    assert 100 < refused < 450
