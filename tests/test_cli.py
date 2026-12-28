"""The command line, run as a separate process from an unrelated directory."""

import hashlib
import subprocess
import sys

import numpy as np
import pytest

from tflite_patch.graph import Graph, ids, to_bytes


def run(folder, *arguments):
    line = [sys.executable, "-m", "tflite_patch", *map(str, arguments)]
    return subprocess.run(line, cwd=folder, capture_output=True, text=True)


@pytest.fixture
def pool(models):
    return models.path["pool"], models.tensors["pool"]["cut"]


def test_help(tmp_path):
    assert run(tmp_path, "--help").returncode == 0
    for command in ("inspect", "convert", "verify"):
        result = run(tmp_path, command, "--help")
        assert result.returncode == 0 and "--" in result.stdout


def test_inspect_convert_verify(tmp_path, pool):
    model, cut = pool
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    listing = run(tmp_path, "inspect", "--model", model)
    assert listing.returncode == 0 and digest in listing.stdout and "MAX_POOL_2D" in listing.stdout
    detail = run(tmp_path, "inspect", "--model", model, "--cut", cut)
    assert detail.returncode == 0 and "4x4 grid" in detail.stdout and "receptive field" in detail.stdout

    made = run(tmp_path, "convert", "--model", model, "--cut", cut, "--grid", 3, "--output", "new/patched.tflite")
    assert made.returncode == 0, made.stderr
    assert [p.name for p in (tmp_path / "new").iterdir()] == ["patched.tflite"]  # no temporary files
    assert hashlib.sha256(model.read_bytes()).hexdigest() == digest

    checked = run(tmp_path, "verify", "--original", model, "--patched", "new/patched.tflite", "--cut", cut,
                  "--csv", "rows.csv")
    assert checked.returncode == 0, checked.stderr
    assert "30/30 inputs are byte-identical" in checked.stdout
    assert len((tmp_path / "rows.csv").read_text().splitlines()) == 31


@pytest.mark.parametrize("arguments, message", [
    (["--cut", "9999", "--grid", "2"], "tensor 9999 does not exist"),
    (["--cut", "1", "--grid", "2"], "is a constant"),
    (["--cut", "CUT", "--grid", "1"], "grid 1 is not supported; choose one of 2, 3, 4"),
    (["--cut", "CUT", "--grid", "5"], "grid 5 is not supported"),
    (["--cut", "CUT", "--grid", "2", "--layout", "packed"], "packed layout needs"),
    (["--cut", "text", "--grid", "2"], "invalid int value"),
    (["--grid", "2"], "--cut"),
])
def test_invalid_requests_write_nothing(tmp_path, pool, arguments, message):
    model, cut = pool
    arguments = [str(cut) if a == "CUT" else a for a in arguments]
    result = run(tmp_path, "convert", "--model", model, "--output", "out.tflite", *arguments)
    assert result.returncode == 2 and message in result.stderr
    assert "Traceback" not in result.stderr and not list(tmp_path.iterdir())


def test_unsafe_requests_name_the_cause(tmp_path, models):
    t = models.tensors["branch"]
    split = run(tmp_path, "convert", "--model", models.path["branch"], "--cut", t["residual"], "--grid", 2, "--output", "o.tflite")
    assert split.returncode == 2 and "also crosses the cut" in split.stderr
    t = models.tensors["resize"]
    resize = run(tmp_path, "convert", "--model", models.path["resize"], "--cut", t["after"], "--grid", 2, "--output", "o.tflite")
    assert resize.returncode == 2 and "op 2 RESIZE_BILINEAR" in resize.stderr
    (tmp_path / "broken.tflite").write_bytes(models.path["pool"].read_bytes()[:900])
    damaged = run(tmp_path, "inspect", "--model", "broken.tflite")
    assert damaged.returncode == 2 and "damaged or truncated" in damaged.stderr
    assert not (tmp_path / "o.tflite").exists()


def test_damaged_references_are_a_refusal_not_a_difference(tmp_path, pool):
    """Status 1 means "the models differ", so a damaged input must never end with it."""
    model, _ = pool
    data = Graph.load(model).model
    data.subgraphs[0].operators[1].inputs = np.array([500], np.int32)
    (tmp_path / "broken.tflite").write_bytes(to_bytes(data))
    for command in (["inspect"], ["convert", "--cut", 4, "--grid", 2, "--output", "o.tflite"]):
        result = run(tmp_path, *command, "--model", "broken.tflite")
        assert result.returncode == 2 and "operator 1 refers to tensor 500" in result.stderr
        assert "Traceback" not in result.stderr


def test_an_original_that_does_not_load_is_a_refusal(tmp_path, pool):
    """The graph is readable, but LiteRT rejects a filter whose zero point is not 0."""
    model, cut = pool
    run(tmp_path, "convert", "--model", model, "--cut", cut, "--grid", 2, "--output", "p.tflite")
    for name in ("p.tflite", model):
        graph = Graph.load(tmp_path / name)
        q = graph.tensors[ids(graph.ops[-1].inputs)[1]].quantization
        q.zeroPoint = q.zeroPoint + 1
        (tmp_path / f"bad_{(tmp_path / name).name}").write_bytes(to_bytes(graph.model))
    for command in (["convert", "--model", "bad_pool.tflite", "--grid", 2, "--output", "o.tflite"],
                    ["verify", "--original", "bad_pool.tflite", "--patched", "bad_p.tflite"]):
        result = run(tmp_path, *command, "--cut", cut)
        assert result.returncode == 2 and "error: LiteRT cannot load bad_pool.tflite" in result.stderr
    assert not (tmp_path / "o.tflite").exists()


def test_existing_files_are_protected(tmp_path, pool):
    model, cut = pool
    copy = tmp_path / "model.tflite"
    copy.write_bytes(model.read_bytes())
    link = tmp_path / "link.tflite"
    link.symlink_to(copy)
    for output in (copy, link):
        for extra in ([], ["--force"]):
            result = run(tmp_path, "convert", "--model", copy, "--cut", cut, "--grid", 2, "--output", output, *extra)
            assert result.returncode == 2 and "is the input model" in result.stderr
    assert copy.read_bytes() == model.read_bytes()

    first = ["convert", "--model", copy, "--cut", cut, "--grid", 2, "--output", "p.tflite"]
    assert run(tmp_path, *first).returncode == 0
    assert "already exists" in run(tmp_path, *first).stderr
    assert run(tmp_path, *first, "--force").returncode == 0


def test_unusable_paths_are_refusals_not_differences(tmp_path, pool):
    model, cut = pool
    (tmp_path / "file").write_text("not a folder")
    for arguments in (
        ["verify", "--original", model, "--patched", "missing.tflite", "--cut", cut],
        ["inspect", "--model", "missing.tflite"],
        ["convert", "--model", model, "--cut", cut, "--grid", 2, "--output", "file/out.tflite"],
    ):
        result = run(tmp_path, *arguments)
        assert result.returncode == 2 and result.stderr.startswith("error: ") and "Traceback" not in result.stderr


def test_verify_fails_on_a_changed_model(tmp_path, pool, models):
    model, cut = pool
    run(tmp_path, "convert", "--model", model, "--cut", cut, "--grid", 2, "--output", "p.tflite")
    data = bytearray((tmp_path / "p.tflite").read_bytes())
    graph = Graph.from_bytes(bytes(data))
    weights = graph.model.buffers[graph.tensors[graph.ops[-1].inputs[1]].buffer].data.tobytes()
    data[bytes(data).index(weights)] ^= 0x40
    (tmp_path / "changed.tflite").write_bytes(data)
    result = run(tmp_path, "verify", "--original", model, "--patched", "changed.tflite", "--cut", cut)
    assert result.returncode == 1 and "changed" in result.stderr
    same = run(tmp_path, "verify", "--original", model, "--patched", model, "--cut", cut)
    assert same.returncode == 1 and "same model" in same.stderr
    other = models.path["odd"]
    unrelated = run(tmp_path, "verify", "--original", model, "--patched", other, "--cut", cut)
    assert unrelated.returncode == 1 and "is this a patched model with this cut?" in unrelated.stderr


def test_verify_checks_the_structure_before_it_runs_the_file(tmp_path, models):
    """LiteRT aborts the whole process on an Add whose scale is missing, so it must never see one."""
    model, cut = models.path["branch"], models.tensors["branch"]["cut"]
    run(tmp_path, "convert", "--model", model, "--cut", cut, "--grid", 2, "--output", "p.tflite")
    data = Graph.load(tmp_path / "p.tflite").model
    name = f"tile_r1c0/t{models.tensors['branch']['residual']}".encode()
    next(t for t in data.subgraphs[0].tensors if t.name == name).quantization.scale = None
    (tmp_path / "damaged.tflite").write_bytes(to_bytes(data))
    result = run(tmp_path, "verify", "--original", model, "--patched", "damaged.tflite", "--cut", cut)
    assert result.returncode == 1 and "ADD is neither an exact copy of an original operator" in result.stderr


def test_verify_survives_joins_that_make_no_sense(tmp_path, pool):
    model, cut = pool
    run(tmp_path, "convert", "--model", model, "--cut", cut, "--grid", 2, "--output", "p.tflite")
    graph = Graph.load(tmp_path / "p.tflite")
    graph.ops[graph.producer[cut]].builtinOptions = None
    graph.ops[graph.producer[cut]].builtinOptionsType = 0
    (tmp_path / "no_options.tflite").write_bytes(to_bytes(graph.model))
    graph = Graph.load(tmp_path / "p.tflite")
    graph.tensors[ids(graph.ops[graph.producer[cut]].inputs)[0]].shape = np.array([12], np.int32)
    (tmp_path / "flat_row.tflite").write_bytes(to_bytes(graph.model))
    for name in ("no_options", "flat_row"):
        result = run(tmp_path, "verify", "--original", model, "--patched", f"{name}.tflite", "--cut", cut)
        assert result.returncode == 1 and result.stderr.startswith("different: ") and "Traceback" not in result.stderr
