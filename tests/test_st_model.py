"""Facts about the ST person detector. Skipped unless its path is given.

    MODEL=.../st_yoloxn_d100_w025_coco_person_480x480x3_w8a8_ptq.tflite \
    INI=.../himax_vela.ini python -m pytest tests/test_st_model.py

Tensor numbers appear only here and in scripts/reproduce.py, never in the converter.
"""

import hashlib
import os
import shutil
from math import prod
from pathlib import Path

import pytest

from tflite_patch import ConversionError, Graph, convert, vela
from tflite_patch.equivalence import probes, verify
from tflite_patch.geometry import plan_tiles
from tflite_patch.graph import ids

MODEL, INI = os.environ.get("MODEL"), os.environ.get("INI")
MODEL_SHA256 = "6c2ccc8d146ac0849406ed8207e30a5e4cc80df2ffbfb15b7cc15ac9e9c5078d"
INI_SHA256 = "2b5eb919cdf2ebc021bdf9556e10b329c375765aeed00c09a97b84e4ed356e41"

pytestmark = pytest.mark.skipif(not MODEL, reason="set MODEL to the ST .tflite file")


@pytest.fixture(scope="module")
def graph() -> Graph:
    assert hashlib.sha256(Path(MODEL).read_bytes()).hexdigest() == MODEL_SHA256
    return Graph.load(MODEL)


def test_graph_facts(graph):
    assert (len(graph.ops), len(graph.tensors), len(graph.model.buffers)) == (232, 607, 610)
    assert graph.inputs == (0,) and graph.outputs == (576, 546, 606)
    assert [p.tensor for p in probes(graph, 396)] == [396, 575, 545, 605, 576, 546, 606]
    assert graph.legal_cuts == (375, 376, 377, 378, 379, 394, 395, 396, 397, 436, 437)


@pytest.mark.parametrize("cut, op, shape, stride, field", [
    (378, 3, (1, 120, 120, 16), 4, 11), (379, 4, (1, 120, 120, 32), 4, 11), (396, 21, (1, 60, 60, 32), 8, 43)])
def test_requested_cuts(graph, cut, op, shape, stride, field):
    region = graph.region(cut)
    assert (graph.producer[cut], graph.shape(cut), len(region.ops)) == (op, shape, op + 1)
    plan = plan_tiles(graph, region, 4)
    assert (plan.stride, plan.field) == ((stride, stride), (field, field))


@pytest.mark.parametrize("cut, crossing", [(380, 379), (384, 379), (388, 379), (392, 379), (398, 397)])
def test_split_blocks_are_refused(graph, cut, crossing):
    with pytest.raises(ConversionError, match=f"tensor {crossing} also crosses the cut"):
        graph.region(cut)


def test_resize_is_refused(graph):
    with pytest.raises(ConversionError, match="op 127 RESIZE_BILINEAR is not supported inside the tiled region"):
        graph.region(576)


@pytest.mark.parametrize("cut, grid, layout", [(378, 2, "plain"), (396, 3, "packed")])
def test_conversion_is_bit_identical(graph, tmp_path, cut, grid, layout):
    path = tmp_path / "patched.tflite"
    path.write_bytes(convert(graph, cut, grid, layout=layout).data)
    assert all(row["pass"] for row in verify(MODEL, path, cut)["rows"])


def test_every_tile_add_fills_whole_vector_blocks(graph):
    """LiteRT's optimized int8 ADD can treat the values after the last whole block differently.

    See docs/design.md. No variant in the benchmark has such a rest, so none can show the effect.
    """
    plans = [(cut, grid, "equal") for cut in (394, 395, 396, 397, 436, 437) for grid in (2, 3, 4)]
    for cut, grid, partition in [*plans, (396, 3, "balanced"), (396, 4, "balanced")]:
        patched = Graph.from_bytes(convert(graph, cut, grid, partition).data)
        adds = [ids(op.outputs)[0] for i, op in enumerate(patched.ops) if patched.op_name(i) == "ADD"]
        assert len(adds) > 21 and all(prod(patched.shape(t)) % 32 == 0 for t in adds), (cut, grid, partition)


@pytest.mark.skipif(not INI, reason="set INI to himax_vela.ini")
def test_recommended_variant_fits_the_budget(graph, tmp_path):
    assert hashlib.sha256(Path(INI).read_bytes()).hexdigest() == INI_SHA256
    shutil.copyfile(INI, tmp_path / "himax_vela.ini")
    shutil.copyfile(MODEL, tmp_path / "original.tflite")
    (tmp_path / "patched.tflite").write_bytes(convert(graph, 396, 3).data)
    before, after = (vela.compile_model(tmp_path, f"{name}.tflite", "himax_vela.ini", "Size", f"out/{name}")
                     for name in ("original", "patched"))
    assert before.sram_kib == 1350.0 and after.sram_kib <= 1100
    assert vela.same_cpu_operators(before, after) and before.cpu_compiled.total() == 3
