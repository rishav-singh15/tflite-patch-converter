"""Tile geometry, checked against a separate 1-D implementation that shares no code with it."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from tflite_patch.geometry import Axis, Span, Window
from tflite_patch.graph import ConversionError


def axis(windows, length: int, step: int = 1) -> Axis:
    """An Axis over a plain chain of windowed operators, without building a model."""
    made = object.__new__(Axis)
    made.region = SimpleNamespace(source=0, cut=len(windows))
    made.name, made.length, made.steps = "height", {0: length}, []
    for i, window in enumerate(windows):
        made.length[i + 1] = window.output_length(made.length[i])
        made.steps.append((f"op {i}", [i], i + 1, window))
    made.stride, made.field = made._stride_and_field()
    made.period = int(np.lcm(made.stride, step))
    return made


# The spatial operators on the longest path to ST tensor 396.
ST_396 = [Window(3, 2, True), Window(3, 1, True), Window(3, 2, True),
          Window(3, 1, True), Window(3, 1, True), Window(3, 1, True), Window(3, 2, True)]


def reference_layer(x, weights, stride, dilation, same, pool):
    """Direct TFLite semantics: SAME pads floor(total / 2) first; pools ignore padding."""
    n, reach = len(x), (len(weights) - 1) * dilation + 1
    if same:
        size = -(-n // stride)
        before = max(0, (size - 1) * stride + reach - n) // 2
    else:
        size, before = (n - reach) // stride + 1, 0
    out = []
    for i in range(size):
        taps = [(i * stride - before + q * dilation, w) for q, w in enumerate(weights)]
        inside = [(x[p], w) for p, w in taps if 0 <= p < n]
        out.append(max(v for v, _ in inside) if pool else sum(v * w for v, w in inside))
    return np.array(out, dtype=object)  # exact Python integers


def random_chain(rng):
    n, layers, length = int(rng.integers(20, 130)), [], None
    length = n
    for _ in range(int(rng.integers(1, 6))):
        taps, stride = int(rng.integers(1, 6)), int(rng.choice([1, 1, 2, 3]))
        dilation = int(rng.choice([1, 2, 3])) if stride == 1 else 1
        same, pool = bool(rng.integers(2)), bool(rng.integers(4) == 0)
        dilation = 1 if pool else dilation
        window = Window((taps - 1) * dilation + 1, stride, same)
        if (length if same else length - window.kernel + 1) < 4 * stride:
            continue
        length = window.output_length(length)
        layers.append((window, rng.integers(-9, 10, taps).tolist(), dilation, pool))
    return n, layers


@pytest.mark.parametrize("seed", range(150))
def test_kept_outputs_match_a_direct_computation(seed):
    rng = np.random.default_rng(seed)
    n, layers = random_chain(rng)
    if not layers:
        pytest.skip("the random chain is empty")
    line = axis([layer[0] for layer in layers], n, step=int(rng.choice([1, 8])))

    def run(x):
        for window, weights, dilation, pool in layers:
            x = reference_layer(x, weights, window.stride, dilation, window.same, pool)
        return x

    x = rng.integers(-128, 128, n).astype(object)
    full = run(x)
    for grid, partition in itertools.product((2, 3, 4), ("equal", "balanced")):
        if len(full) < grid:
            continue
        edges = line.boundaries(grid, partition)
        joined = []
        for lo, hi in itertools.pairwise(edges):
            tile = line.tile(Span(lo, hi))
            local = run(x[tile.read.lo:tile.read.hi])
            assert len(local) == tile.local[len(layers)].length
            joined += list(local[tile.crop.lo:tile.crop.hi])
        assert joined == list(full)


def test_st_prefix_windows():
    line = axis(ST_396, 480)
    assert (line.stride, line.field) == (8, 43)
    tiles = [line.tile(Span(lo, lo + 15)) for lo in range(0, 60, 15)]
    assert [str(t.need) for t in tiles] == ["[0,141)", "[106,261)", "[226,381)", "[346,480)"]
    assert [str(t.read) for t in tiles] == ["[0,144)", "[104,264)", "[224,384)", "[344,480)"]
    assert [t.crop.lo for t in tiles] == [0, 2, 2, 2]


def test_replicated_layers_keep_the_original_padding():
    line = axis(ST_396, 480)
    for lo in range(0, 60, 15):
        local = line.tile(Span(lo, lo + 15)).local
        for _, (source,), _, window in line.steps:
            assert window.pad_before(local[source].length) == window.pad_before(line.length[source])


def test_a_wider_halo_can_still_be_wrong():
    """Positions 15 to 29 need input [106,261). The size of the halo alone proves nothing."""
    line = axis(ST_396, 480)
    assert Span(15, 30) in line.trace(Span(98, 264))[7].exact  # an odd local length restores the phase
    with pytest.raises(ConversionError, match="out of phase"):
        line.trace(Span(98, 266))  # wider at the end, and now every output is misplaced


def test_a_short_halo_is_not_exact():
    line = axis(ST_396, 480)
    assert Span(15, 30) not in line.trace(Span(112, 264))[7].exact
    assert Span(15, 30) not in line.trace(Span(104, 256))[7].exact


@pytest.mark.parametrize("partition", ["equal", "balanced"])
@pytest.mark.parametrize("length", [33, 47, 60, 97, 101, 120])
@pytest.mark.parametrize("grid", [2, 3, 4])
def test_tiles_cover_the_cut_once(grid, length, partition):
    edges = axis([Window(3, 1, True), Window(5, 2, True)], 2 * length).boundaries(grid, partition)
    assert edges[0] == 0 and edges[-1] == length and len(edges) == grid + 1
    assert all(lo < hi for lo, hi in itertools.pairwise(edges))


def test_balanced_partition_shrinks_the_largest_window():
    line = axis(ST_396, 480)
    largest = {}
    for partition in ("equal", "balanced"):
        edges = line.boundaries(4, partition)
        largest[partition] = max(line.tile(Span(*pair)).read.size for pair in itertools.pairwise(edges))
    assert edges == [0, 16, 30, 44, 60]
    assert largest == {"equal": 160, "balanced": 152}


@pytest.mark.parametrize("seed", range(20))
def test_balanced_partition_is_optimal(seed):
    """Compare with every possible set of boundaries on small random chains."""
    rng = np.random.default_rng(500 + seed)
    while True:
        n, layers = random_chain(rng)
        line = axis([layer[0] for layer in layers], n, step=int(rng.choice([1, 8])))
        length = line.length[len(layers)]
        if 3 <= length <= 22:
            break
    for grid in (2, 3):
        def cost(edges):
            sizes = [line.tile(Span(*pair)).read.size for pair in itertools.pairwise(edges)]
            return max(sizes), sum(sizes)

        options = [(0, *inner, length) for inner in itertools.combinations(range(1, length), grid - 1)]
        assert cost(line.boundaries(grid, "balanced")) == min(map(cost, options))


def test_too_few_positions_for_the_grid():
    with pytest.raises(ConversionError, match="too small for 4 tiles"):
        axis([Window(3, 2, True)], 6).boundaries(4, "equal")
