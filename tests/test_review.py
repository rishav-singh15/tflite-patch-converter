"""Failures reproduced during independent testing of the converter and benchmark."""

import csv

import numpy as np
import pytest
import reproduce
from ai_edge_litert import schema_py_generated as schema
from make_fixtures import _OP, ModelBuilder, random_model

from tflite_patch import ConversionError, Graph, convert, vela
from tflite_patch.__main__ import main
from tflite_patch.equivalence import Mismatch, Pair, compare_structure, seams
from tflite_patch.graph import to_bytes


@pytest.mark.parametrize("seed", [292, 435, 436, 471, 1060, 1157, 1567, 1629, 1860])
def test_optimized_add_preserves_full_frame_rounding(tmp_path, seed):
    original, patched = tmp_path / "a.tflite", tmp_path / "b.tflite"
    original.write_bytes(random_model(seed))
    g = Graph.load(original)
    rng = np.random.default_rng(10000 + seed)
    cut = int(rng.choice([t for t in g.legal_cuts if len(g.region(t).ops) > 1]))
    result = convert(g, cut, int(rng.integers(2, 5)), str(rng.choice(["equal", "balanced"])),
                     str(rng.choice(["auto", "plain"])))
    patched.write_bytes(result.data)
    limits = np.iinfo(g.type_name(g.inputs[0]).lower())
    shape = g.shape(g.inputs[0])
    images = (rng.integers(limits.min, limits.max + 1, shape, limits.dtype),
              rng.choice(np.array([limits.min, limits.max], limits.dtype), shape))
    for kernels in ("builtin", "reference"):
        pair = Pair(original, patched, cut, kernels)
        for image in images:
            assert all(d["equal"] for d in pair.compare(image))


@pytest.mark.parametrize("shape", [(), (1,), (1, 1, 1, 1), (1, 1, 1, 5)])
def test_optimized_add_of_a_constant_preserves_full_frame_rounding(tmp_path, shape):
    """A scalar constant is added over the whole flat tensor, so it needs the same guard as two equal shapes."""
    rng, padded = np.random.default_rng(824), 0
    for size, grid in ((33, 2), (39, 3), (47, 4), (54, 3)):
        m = ModelBuilder((1, size, size + 4, 5), scale=0.055, zero=-102)
        constant = m.tensor("constant", shape, "INT8", 0.03, -98, np.full(shape, -44, np.int8))
        total = m.tensor("sum", (1, size, size + 4, 5), "INT8", 0.07, -114)
        m.operator(_OP.ADD, 2, [m.input, constant], total, "AddOptions", fusedActivationFunction=0, potScaleInt16=False)
        cut = m.pool(total, 3, 1, True)
        original, patched = tmp_path / "a.tflite", tmp_path / "b.tflite"
        original.write_bytes(m.finish([m.conv(cut, 2, 1)]))
        patched.write_bytes(convert(Graph.load(original), cut, grid).data)
        after = Graph.load(patched)
        padded += sum(after.op_name(i) == "PAD" for i in range(len(after.ops)))
        images = (np.full((1, size, size + 4, 5), -127, np.int8), rng.integers(-128, 128, (1, size, size + 4, 5), np.int8))
        for kernels in ("builtin", "reference"):
            pair = Pair(original, patched, cut, kernels)
            assert all(d["equal"] for image in images for d in pair.compare(image)), (size, kernels)
    assert bool(padded) == (shape != (1, 1, 1, 5))


@pytest.mark.parametrize("problem", ["custom", "axis", "zero", "missing", "signature", "negative", "padding"])
def test_damaged_or_unsupported_prefix_is_refused(models, problem):
    g = Graph.load(models.path["branch"])
    t = models.tensors["branch"]
    add = g.ops[g.producer[t["residual"]]]
    with pytest.raises(ConversionError):
        if problem == "custom":
            c = g.model.operatorCodes[add.opcodeIndex]
            c.builtinCode = c.deprecatedBuiltinCode = schema.BuiltinOperator.CUSTOM
            c.customCode = b"ADD"
        elif problem == "axis":
            g.ops[g.producer[t["joined"]]].builtinOptions.axis = 7
        elif problem == "zero":
            g.tensors[t["fork"]].quantization.zeroPoint = np.array([199], np.int64)
        elif problem == "missing":
            add.inputs = np.append(add.inputs, add.inputs[0])
        elif problem == "signature":
            g.model.signatureDefs[0].outputs[0].tensorIndex = 9999
        elif problem == "negative":
            g.ops[-1].outputs = np.array([-1], np.int32)
        elif problem == "padding":
            g.ops[2].builtinOptions.padding = 3
        convert(Graph.from_bytes(to_bytes(g.model)), t["cut"], 2)


def test_empty_and_repeated_joins_are_refused(models):
    g = Graph.load(models.path["pool"])
    cut = models.tensors["pool"]["cut"]
    for count in (0, 1, 2):
        b = Graph.from_bytes(convert(g, cut, 2).data)
        op = b.ops[b.producer[cut]]
        op.inputs = np.repeat(op.inputs[0], count)
        with pytest.raises(Mismatch):
            seams(b, cut)


def test_changed_tile_connections_are_refused(models):
    g = Graph.load(models.path["branch"])
    cut = models.tensors["branch"]["cut"]
    b = Graph.from_bytes(convert(g, cut, 2).data)
    # A commutative swap survives all numerical probes but the wiring has changed.
    add = next(op for i, op in enumerate(b.ops) if b.op_name(i) == "ADD")
    add.inputs = add.inputs[::-1].copy()
    with pytest.raises(Mismatch):
        compare_structure(g, b, cut)


def test_verifier_cannot_overwrite_models(models, tmp_path):
    cut = models.tensors["pool"]["cut"]
    original, patched = tmp_path / "source.tflite", tmp_path / "candidate.npz"
    original.write_bytes(models.path["pool"].read_bytes())
    patched.write_bytes(convert(Graph.load(original), cut, 2).data)
    alias = tmp_path / "alias.csv"
    alias.hardlink_to(original)
    before = original.read_bytes(), patched.read_bytes()
    for option, path in (("--csv", alias), ("--save-failure", patched.with_suffix(""))):
        assert main(["verify", "--original", str(original), "--patched", str(patched), "--cut", str(cut),
                     option, str(path)]) == 2
        assert (original.read_bytes(), patched.read_bytes()) == before


@pytest.mark.parametrize("change", ["missing", "duplicate", "nan", "flash", "cpu"])
def test_incomplete_or_wrong_benchmark_is_not_a_match(tmp_path, change):
    cols = "variant mode model_sha256 sram_kib flash_kib estimated_ms macs cpu_operators fits_1110_kib cpu_operators_identical"
    rows = [dict(zip(cols.split(), f"original {mode} h 100 200 1 10 3 yes yes".split())) for mode in ("Size", "Performance")]
    for folder in ("new", "recorded"):
        target = tmp_path / folder
        target.mkdir()
        with (target / "benchmarks.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, cols.split())
            writer.writeheader()
            writer.writerows(rows)
        if change == "missing":
            rows.pop()
        elif change == "duplicate":
            rows.append(rows[0])
        elif change == "nan":
            rows[1]["sram_kib"] = "nan"
        elif change == "flash":
            rows[1]["flash_kib"] = "200.75"
        else:
            rows[1]["cpu_operators_identical"] = "NO"
    assert reproduce.compare_results(tmp_path / "new", tmp_path / "recorded")


def test_partial_overlap_is_not_silently_dropped():
    ranges = [vela.Allocation(0, 1, a, a + 100, 100, "NHWC", str(a)) for a in (0, 50)]
    with pytest.raises(vela.VelaError):
        vela.find_peak(ranges)


def test_tail_positions_even_on_narrow_rows():
    from tflite_patch.rewrite import add_padding
    rng = np.random.default_rng(883)
    for _ in range(1000):
        h, w, c = map(int, rng.integers(1, 34, 3))
        y, x = int(rng.integers(h)), int(rng.integers(w))
        a, b = int(rng.integers(1, h-y+1)), int(rng.integers(1, w-x+1))
        t, d, l, r = add_padding((1, h, w, c), (1, a, b, c), y, x)
        assert min(t, d, l, r) >= 0

        def tail(height, width):
            n = height * width * c
            return (np.arange(n) >= n - n % 16).reshape(height, width, c)

        assert np.array_equal(tail(h, w)[y:y+a, x:x+b], tail(t+a+d, l+b+r)[t:t+a, l:l+b])


@pytest.mark.parametrize("args, message", [
    (["--jobs", "0"], "positive"), (["--cuts", "396", "396"], "duplicate"),
    (["--kernels", "builtin", "builtin"], "duplicate"), (["--photos", "."], "collide"),
])
def test_ambiguous_benchmark_rows_are_refused(monkeypatch, tmp_path, args, message):
    monkeypatch.chdir(tmp_path)
    for name in ("a.png", "a_small.png"):
        (tmp_path / name).touch()
    monkeypatch.setattr(reproduce.vela, "version", lambda: "5.1.0")
    monkeypatch.setattr("sys.argv", ["reproduce.py", "--model", "a.png", "--config", "a_small.png", "--other-inputs",
                                     "--out", "build", *args])
    with pytest.raises(SystemExit, match=message):
        reproduce.main()
    assert not (tmp_path / "build").exists()


def test_padded_add_keeps_cpu_operators(tmp_path):
    # Seed 435 caught the large optimized ADD error and compiles entirely on the NPU.
    from test_vela import TEST_INI
    source = tmp_path / "before.tflite"
    source.write_bytes(random_model(435))
    data = convert(Graph.load(source), 12, 2, layout="plain").data
    patched = Graph.from_bytes(data)
    assert any(patched.op_name(i) == "PAD" for i in range(len(patched.ops)))
    (tmp_path / "after.tflite").write_bytes(data)
    (tmp_path / "test.ini").write_text(TEST_INI)
    for mode in vela.MODES:
        a, b = (vela.compile_model(tmp_path, name + ".tflite", "test.ini", mode, f"{name}/{mode}")
                for name in ("before", "after"))
        assert vela.same_cpu_operators(a, b) and not b.cpu_compiled
