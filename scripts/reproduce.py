"""Reproduce every number of the ST benchmark from the original model and the supplied INI.

    python scripts/reproduce.py --model "$MODEL" --config "$INI" --out build/fresh

For each cut and grid this converts the model, checks structure, interface and bit equality
in LiteRT, compiles original and patched models with Vela in both modes, compares the CPU
operators and traces the peak SRAM. Any failed check stops the run with a non-zero status,
and results are written only when the whole matrix is complete.

This file holds the ST benchmark profile. The converter itself knows nothing about ST.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime
import hashlib
import itertools
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import make_fixtures
import numpy as np

from tflite_patch import Graph, convert, vela
from tflite_patch.equivalence import (
    KERNELS,
    Mismatch,
    Pair,
    compare_arrays,
    compare_interface,
    compare_structure,
    general_inputs,
    load_interpreter,
    probes,
    run_inputs,
)
from tflite_patch.geometry import Axis, Span, plan_tiles
from tflite_patch.rewrite import Patcher

EXPECTED = {
    "model": "6c2ccc8d146ac0849406ed8207e30a5e4cc80df2ffbfb15b7cc15ac9e9c5078d",
    "config": "2b5eb919cdf2ebc021bdf9556e10b329c375765aeed00c09a97b84e4ed356e41",
}
VELA_VERSION = "5.1.0"
CEILING_KIB, PREFERRED_KIB = 1110, 1100
RANDOM_GRAPHS = 2000  # random networks converted and compared by the test suite with --extended
ROOT = Path(__file__).resolve().parents[1]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stop(message: str) -> None:
    sys.exit(f"error: {message}")


@dataclasses.dataclass(frozen=True)
class Variant:
    group: str  # "plain", "packed", "balanced" or "sweep"
    cut: int
    grid: int
    layout: str
    partition: str = "equal"

    @property
    def id(self) -> str:
        return f"c{self.cut}_g{self.grid}_{self.layout}" + ("_balanced" if self.partition == "balanced" else "")


def plan_variants(graph: Graph, cuts, grids, extended: bool) -> list[Variant]:
    """The requested matrix in both layouts, then the separately labelled experiments."""
    variants = [Variant(layout, cut, grid, layout) for layout in ("plain", "packed") for cut in cuts for grid in grids]
    if extended:
        variants += [Variant("balanced", cuts[-1], grid, layout, "balanced")
                     for layout in ("plain", "packed") for grid in grids if grid > 2]
        # Tensor 375 is only the input QUANTIZE, so tiling it cannot save anything.
        others = [t for t in graph.legal_cuts if t not in cuts and len(graph.region(t).ops) > 1]
        variants += [Variant("sweep", cut, grid, "packed") for cut in others for grid in grids]
    return variants


# Equivalence ---------------------------------------------------------------------------


def photo_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def photo_inputs(folder: Path, shape, dtype) -> Iterator[tuple[str, str, np.ndarray]]:
    """Each photo once at full size and once as small copies that straddle the tile seams."""
    from PIL import Image

    _, height, width, _ = shape
    for path in photo_files(folder):
        photo = Image.open(path).convert("RGB")
        side = min(photo.size)
        left, top = (photo.width - side) // 2, (photo.height - side) // 2
        photo = photo.crop((left, top, left + side, top + side))
        full = photo.resize((width, height), Image.Resampling.BILINEAR)
        small = Image.new("RGB", (width, height), (114, 114, 114))
        size = height // 6
        figure = photo.resize((size, size), Image.Resampling.BILINEAR)
        for y, x in itertools.product((1 / 4, 1 / 2, 3 / 4), (1 / 3, 1 / 2, 2 / 3)):
            small.paste(figure, (round(x * width) - size // 2, round(y * height) - size // 2))
        origin = f"{path.name} sha256 {digest(path.read_bytes())[:12]}, centre crop, bilinear"
        for name, image in ((f"photo_{path.stem}", full), (f"photo_{path.stem}_small", small)):
            yield name, origin, (np.asarray(image, np.int16) + np.iinfo(dtype).min)[None].astype(dtype)


def check_equality(original: Path, patched: Path, cut: int, kernels: str, photos: Path | None) -> list[dict]:
    pair = Pair(original, patched, cut, kernels)
    inputs = pair.inputs()
    if photos:
        source = pair.region.source
        inputs = itertools.chain(inputs, photo_inputs(photos, pair.graph.shape(source), np.dtype(pair.graph.type_name(source).lower())))
    rows = []
    for row in run_inputs(pair, inputs):
        details, image = row.pop("details"), row.pop("image")
        if not row["pass"]:
            failure = patched.with_suffix(f".{kernels}.failure.npz")
            np.savez_compressed(failure, input=image)
            bad = next(d for d in details if not d["equal"])
            raise Mismatch(f"{patched.stem}, {kernels} kernels, input {row['input']}: {bad}; input saved to {failure}")
        rows.append({"variant": patched.stem, "kernels": kernels, **row})
    return rows


def merge_kernels(rows: list[dict]) -> list[dict]:
    """One row per variant and input. Mismatches are summed over the kernel sets named in the row."""
    merged: dict[tuple[str, str], dict] = {}
    for row in rows:
        pair = merged.setdefault((row["variant"], row["input"]), {
            "variant": row["variant"], "input": row["input"], "input_sha256": row["input_sha256"], "kernels": "",
            "cut_tensor": "", "cut_mismatches": 0, "int8_head_tensors": "", "int8_head_mismatches": 0,
            "output_tensors": "", "output_mismatches": 0, "max_integer_error": 0, "pass": "yes"})
        if pair["input_sha256"] != row["input_sha256"]:
            stop(f"{row['variant']}: input {row['input']} differs between kernel sets")
        pair["kernels"] = f"{pair['kernels']} {row['kernels']}".strip()
        pair["cut_tensor"] = pair["cut_tensor"] or row["cut_tensors"]
        for stage in ("int8_head", "output"):
            pair[f"{stage}_tensors"] = pair[f"{stage}_tensors"] or row[f"{stage}_tensors"]
        for stage in ("cut", "int8_head", "output"):
            pair[f"{stage}_mismatches"] += row[f"{stage}_mismatches"]
        pair["max_integer_error"] = max(pair["max_integer_error"], row["cut_max_error"], row["int8_head_max_error"])
        pair["pass"] = "yes" if row["pass"] and pair["pass"] == "yes" else "NO"
    return list(merged.values())


def kernel_sets_on_original(original: Path, graph: Graph, cut: int) -> dict:
    """How far LiteRT's optimized and reference kernels disagree on the unpatched model."""
    pair = [load_interpreter(original, kernels) for kernels in ("builtin", "reference")]
    heads = [p.tensor for p in probes(graph, cut) if p.stage == "int8 head"]
    source, inputs, values, different, error, first = graph.region(cut).source, 0, 0, 0, 0, len(graph.ops)
    for _, _, image in general_inputs(graph.shape(source), np.dtype(graph.type_name(source).lower())):
        for interpreter in pair:
            interpreter.set_tensor(source, image)
            interpreter.invoke()
        inputs += 1
        for t in heads:
            result = compare_arrays(*(i.get_tensor(t) for i in pair))
            values, different = values + pair[0].get_tensor(t).size, different + result["mismatches"]
            error = max(error, result["max_error"])
        changed = (index for t, index in sorted(graph.producer.items(), key=lambda item: item[1])
                   if not np.array_equal(pair[0].get_tensor(t), pair[1].get_tensor(t)))
        first = min(first, next(changed, first))
    return {"inputs": inputs, "int8_head_values": values, "different": different, "max_error": error,
            "first_operator": graph.label(first) if first < len(graph.ops) else None}


def head_ranges(original: Path, graph: Graph, cut: int, photos: Path) -> list[dict]:
    """The shared scale of each int8 head and the range of each raw channel on the photos."""
    interpreter, source = load_interpreter(original, "builtin"), graph.region(cut).source
    seen: dict[tuple[int, int], list[np.ndarray]] = {}
    for _, _, image in photo_inputs(photos, graph.shape(source), np.dtype(graph.type_name(source).lower())):
        interpreter.set_tensor(source, image)
        interpreter.invoke()
        for t in (p.tensor for p in probes(graph, cut) if p.stage == "int8 head"):
            values = interpreter.get_tensor(t).reshape(-1, graph.shape(t)[-1]).astype(int)
            for kind, column in enumerate(values.T):
                seen.setdefault((t, kind), []).append(column)
    rows = []
    for (t, kind), columns in seen.items():
        q, used = graph.tensors[t].quantization, np.unique(np.concatenate(columns))
        scale, zero = float(q.scale[0]), int(q.zeroPoint[0])
        rows.append({"tensor": t, "shape": "x".join(map(str, graph.shape(t))), "scale": scale, "zero_point": zero,
                     "int8_min": (-128 - zero) * scale, "int8_max": (127 - zero) * scale, "channel": kind,
                     "photo_min": (used[0] - zero) * scale, "photo_max": (used[-1] - zero) * scale, "int8_levels_used": len(used)})
    return rows


def run_tests(model: Path, config: Path, log: Path) -> dict:
    """Run the whole test suite, including the ST tests and a long random-graph test."""
    env = {**os.environ, "MODEL": str(model.resolve()), "INI": str(config.resolve()),
           "TFLITE_PATCH_RANDOM_GRAPHS": str(RANDOM_GRAPHS)}
    line = ["-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "tests"]
    result = subprocess.run([sys.executable, *line], cwd=ROOT, env=env, capture_output=True, text=True)
    text = "".join(part for part in result.stdout.splitlines(keepends=True) if not part.startswith("INFO:"))
    found = re.search(r"(\d+) of (\d+) random graphs converted, all bit-identical", text)
    moved = re.search(r"optimized kernels: (\d+) of them differ, (\d+) of those without an ADD before the cut", text)
    if result.returncode or not found or not moved:
        stop(f"the test suite failed\n{text[-3000:]}{result.stderr[-2000:]}")
    log.write_text(f"TFLITE_PATCH_RANDOM_GRAPHS={RANDOM_GRAPHS} MODEL=$MODEL INI=$INI python {' '.join(line)}\n\n{text}")
    return {"summary": text.strip().splitlines()[-1], "random_graphs": int(found[2]),
            "random_graphs_converted_and_identical": int(found[1]),
            "different_with_optimized_kernels": int(moved[1]), "different_without_add": int(moved[2])}


def negative_controls(original: Path, graph: Graph, cut: int, work: Path) -> dict:
    """Two defects that must be noticed. They are never counted as test results."""
    region = graph.region(cut)
    plan = plan_tiles(graph, region, 4, layout="plain")
    axis, rows = Axis(graph, region, 1), list(plan.rows)
    read = Span(rows[1].read.lo + axis.stride, rows[1].read.hi)
    local = axis.trace(read)
    crop = Span(rows[1].keep.lo - local[cut].origin, rows[1].keep.hi - local[cut].origin)
    rows[1] = dataclasses.replace(rows[1], read=read, local=local, crop=crop)
    path = work / "negative_control.tflite"
    path.write_bytes(Patcher(graph, region, dataclasses.replace(plan, rows=tuple(rows))).build())
    pair = Pair(original, path, cut)
    results = list(run_inputs(pair, pair.inputs()))
    path.unlink()

    values = np.zeros((1, 6, 6, 2), np.int8)
    changed = values.copy()
    changed[0, 4, 1, 1] = 1
    one = compare_arrays(values, changed)
    if one["equal"] or not any(not r["pass"] for r in results):
        stop("a negative control was not noticed")
    return {
        "halo_one_step_short": {
            "defect": f"second tile row of a 4x4 grid reads {axis.stride} input rows too few",
            "inputs": len(results), "inputs_that_failed": sum(not r["pass"] for r in results),
            "cut_mismatches_min": min(r["cut_mismatches"] for r in results),
            "cut_mismatches_max": max(r["cut_mismatches"] for r in results),
        },
        "one_changed_int8_element": {"mismatches": one["mismatches"], "max_error": one["max_error"], "at": one["first"]["at"]},
    }


# Vela ----------------------------------------------------------------------------------


def compile_matrix(root: Path, names: list[str], config: str) -> dict[tuple[str, str], vela.Compilation]:
    runs = {}
    for name, mode in itertools.product(names, vela.MODES):
        runs[name, mode] = vela.compile_model(root, f"models/{name}.tflite", config, mode, f"vela_out/{name}/{mode}")
    return runs


def benchmark_row(name: str, variant: Variant | None, mode: str, run, base, best_ms: float, model_sha: str) -> dict:
    sram, ms = run.sram_kib, run.milliseconds
    return {
        "variant": name, "group": variant.group if variant else "original",
        "cut": variant.cut if variant else "", "grid": f"{variant.grid}x{variant.grid}" if variant else "",
        "layout": variant.layout if variant else "", "partition": variant.partition if variant else "",
        "mode": mode, "compiled": "yes", "sram_kib": sram, "flash_kib": run.flash_kib,
        "on_chip_flash_kib": run.number("on_chip_flash_memory_used"), "compiled_file_bytes": run.compiled_bytes,
        "estimated_ms": round(ms, 6),
        "sram_saving_pct": round(100 * (base.sram_kib - sram) / base.sram_kib, 4),
        "latency_change_pct": round(100 * (ms - base.milliseconds) / base.milliseconds, 4),
        "latency_vs_best_original_pct": round(100 * (ms - best_ms) / best_ms, 4),
        "macs": int(run.number("nn_macs")), "sram_traffic_bytes": int(run.number("sram_total_bytes")),
        "off_chip_flash_traffic_bytes": int(run.number("off_chip_flash_total_bytes")),
        "cpu_operators": run.cpu_compiled.total(),
        "cpu_operators_identical": "yes" if vela.same_cpu_operators(base, run) else "NO",
        "fits_1110_kib": "yes" if sram <= CEILING_KIB else "no", "fits_1100_kib": "yes" if sram <= PREFERRED_KIB else "no",
        "model_sha256": model_sha,
    }


def describe_allocation(graph: Graph, name: str, cut: int | None) -> str:
    """Name an allocation by its role; tile activations carry their origin in the tensor name."""
    index = next((t for t in range(len(graph.tensors)) if graph.tensor_name(t) == name), None)
    if index in graph.inputs:
        return "model input"
    if index is not None and index == cut:
        return "stitched cut"
    if name.startswith("row_"):
        return "row of tiles being joined"
    if name.startswith("tile_"):
        return "tile activation"
    return f"original tensor {index}" if index is not None else "compiler buffer"


def peak_rows(name: str, mode: str, run, graph: Graph, cut: int | None) -> list[dict]:
    peak = vela.find_peak(vela.parse_allocations(run.log))
    if peak.bytes != run.sram_kib * 1024:
        stop(f"{name} {mode}: allocations end at {peak.bytes} bytes but the summary reports {run.sram_kib} KiB")
    rows = [{"variant": name, "mode": mode, "time": peak.time, "allocation": a.name[:60],
             "role": describe_allocation(graph, a.name, cut), "format": a.format, "bytes": a.size,
             "kib": a.size / 1024, "address": f"{a.low:#x}-{a.high:#x}", "live": f"{a.start}-{a.end}"} for a in peak.live]
    if peak.holes:
        rows.append({"variant": name, "mode": mode, "time": peak.time, "allocation": "(unused gap)", "role": "alignment gap",
                     "format": "", "bytes": peak.holes, "kib": peak.holes / 1024, "address": "", "live": ""})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare_results(new: Path, old: Path) -> list[str]:
    """Differences between two result folders in the columns that must reproduce.

    The recorded folder may be an extended run. Every requested row must
    be present exactly once. Report even small movements in either memory.

    Vela 5.1.0 does not place buffers identically in every build. The same model and command gave
    1,059.4 KiB on x86-64 and 1,064.5 KiB on ARM Linux, with equal time and MACs. SRAM may therefore
    move by up to 1% when the two folders come from different platforms. Otherwise either memory may move by 512 bytes.
    """
    found, moved = [], []

    def platform_of(folder):
        path = folder / "manifest.json"
        environment = json.loads(path.read_text())["environment"] if path.exists() else {}
        return environment.get("system"), environment.get("machine")

    other_platform = platform_of(new) != platform_of(old)

    def table(folder):
        rows = {}
        with open(folder / "benchmarks.csv", newline="") as file:
            for r in csv.DictReader(file):
                key = r["variant"], r["mode"]
                if key in rows:
                    found.append(f"{folder}: duplicate run {' '.join(key)}")
                rows[key] = r
        return rows

    a, b = table(new), table(old)
    if not a:
        found.append("the new benchmark has no runs")
    shared_variants = {name for name, _ in a.keys() & b.keys()}
    for key in sorted(b.keys() - a.keys()):
        if key[0] in shared_variants:
            found.append(f"missing new mode: {' '.join(key)}")
    for key in sorted(a.keys() - b.keys()):
        found.append(f"missing recorded run: {' '.join(key)}")
    for key in sorted(a.keys() & b.keys()):
        for column in ("model_sha256", "estimated_ms", "macs", "cpu_operators", "fits_1110_kib",
                       "fits_1100_kib", "cpu_operators_identical", "compiled"):
            if a[key].get(column) != b[key].get(column):
                found.append(f"{' '.join(key)}: {column} is {a[key].get(column)}, recorded {b[key].get(column)}")
        for column, limit in (("sram_kib", 0.5), ("flash_kib", 0.5)):
            now, recorded = float(a[key][column]), float(b[key][column])
            if column == "sram_kib" and other_platform:
                limit = 0.01 * recorded
            if not math.isfinite(now - recorded) or abs(now - recorded) > limit:
                found.append(f"{' '.join(key)}: {column} is {now}, recorded {recorded}")
            elif now != recorded:
                moved.append(f"{' '.join(key)}: {column} moved from {recorded} to {now}")
    if other_platform:
        print(f"platforms differ: {platform_of(new)} here, {platform_of(old)} recorded; SRAM may move by up to 1%")
    for line in moved:
        print(f"compiler noise: {line}")
    print(f"compared {len(a.keys() & b.keys())} runs with {old}: {len(found)} differences")
    return found


# Orchestration -------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cuts", type=int, nargs="+", default=[378, 379, 396])
    parser.add_argument("--grids", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--out", type=Path, required=True, help="new or empty folder for all output")
    parser.add_argument("--kernels", nargs="+", choices=list(KERNELS), default=list(KERNELS),
                        help="LiteRT kernel sets to compare under (reference is the slow one)")
    parser.add_argument("--extended", action="store_true",
                        help="add the balanced partition, all other legal cuts, negative controls, the pooling "
                             "fixture and the full test suite")
    parser.add_argument("--photos", type=Path, help="folder of .png or .jpg photos to include")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--compare", type=Path, help="recorded results folder to compare with")
    parser.add_argument("--other-inputs", action="store_true", help="allow a model or INI with a different SHA-256")
    args = parser.parse_args()

    if args.jobs < 1:
        stop("--jobs must be positive")
    if any(len(set(items)) != len(items) for items in (args.cuts, args.grids, args.kernels)):
        stop("duplicate cuts, grids or kernel sets would repeat benchmark rows")
    # Trust nothing that was not checked in this run.
    if args.out.exists() and any(args.out.iterdir()):
        stop(f"{args.out} is not empty; choose a new folder so that old results cannot be mixed in")
    inputs = {}
    for key, path in (("model", args.model), ("config", args.config)):
        if not path.is_file():
            stop(f"{key} file {path} does not exist")
        data = path.read_bytes()
        inputs[key] = {"file": path.name, "bytes": len(data), "sha256": digest(data)}
        if digest(data) != EXPECTED[key] and not args.other_inputs:
            stop(f"{path} has SHA-256 {digest(data)}, expected {EXPECTED[key]}; use --other-inputs to continue anyway")
    try:
        found = vela.version()
    except vela.VelaError as error:
        stop(str(error))
    if found != VELA_VERSION:
        stop(f"Vela {found} is installed, but the benchmark requires {VELA_VERSION}")
    if args.photos:
        if find_spec("PIL") is None:
            stop("--photos needs Pillow, which is part of requirements-lock.txt")
        if not args.photos.is_dir() or not photo_files(args.photos):
            stop(f"{args.photos} contains no .png or .jpg files")

        names = [p.stem + suffix for p in photo_files(args.photos) for suffix in ("", "_small")]
        if len(set(names)) != len(names):
            stop("photo names collide, including generated _small copies")

    started = datetime.datetime.now(datetime.timezone.utc)
    models, results = args.out / "models", args.out / "results"
    evidence = results / "evidence"
    for folder in (models, evidence):
        folder.mkdir(parents=True, exist_ok=True)
    # The INI sits at the root of the run because Vela resolves `dir/file.ini` inside its own package.
    config = args.config.name
    shutil.copyfile(args.config, args.out / config)
    original = models / "original.tflite"
    shutil.copyfile(args.model, original)
    graph = Graph.load(original)

    variants = plan_variants(graph, args.cuts, args.grids, args.extended)
    print(f"{len(variants)} variants, {2 * (len(variants) + 1)} compilations")
    structure = {}
    for v in variants:
        path = models / f"{v.id}.tflite"
        result = convert(graph, v.cut, v.grid, v.partition, v.layout)
        path.write_bytes(result.data)
        facts = compare_structure(graph, Graph.load(path), v.cut)
        interface = compare_interface(original, path)
        structure[v.id] = {
            "cut": v.cut, "grid": v.grid, "layout": v.layout, "partition": v.partition, "group": v.group,
            "bytes": len(result.data), "sha256": digest(result.data),
            "windows": {name: [{"keep": [t.keep.lo, t.keep.hi], "need": [t.need.lo, t.need.hi], "read": [t.read.lo, t.read.hi]}
                               for t in tiles] for name, tiles in (("rows", result.plan.rows), ("columns", result.plan.cols))},
            "input_pixels_read_ratio": round(result.plan.input_overhead, 4), **facts, "interface": interface,
        }
    print("structure and interface: equal for every variant")

    jobs = list(itertools.product(variants, args.kernels))
    equality = []
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(check_equality, original, models / f"{v.id}.tflite", v.cut, kernels, args.photos) for v, kernels in jobs]
        for (v, kernels), future in zip(jobs, futures):
            try:
                rows = future.result()
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)  # report the first failure now
                raise
            equality += rows
            print(f"  {v.id:<28} {kernels:<10} {len(rows)}/{len(rows)} inputs byte-identical", flush=True)

    runs = compile_matrix(args.out, ["original", *(v.id for v in variants)], config)
    base = {mode: runs["original", mode] for mode in vela.MODES}
    best_ms = min(run.milliseconds for run in base.values())
    by_id = {v.id: v for v in variants}
    rows = [benchmark_row(name, by_id.get(name), mode, run, base[mode], best_ms, digest((models / f"{name}.tflite").read_bytes()))
            for (name, mode), run in runs.items()]
    extra = [r["variant"] + " " + r["mode"] for r in rows if r["cpu_operators_identical"] != "yes"]
    if extra:
        stop(f"the CPU operators changed in {', '.join(extra)}")
    if len(rows) != 2 * (len(variants) + 1):
        stop("the benchmark matrix is incomplete")
    print(f"vela: {len(rows)} compilations, CPU operators identical to the original in every one")

    peaks = []
    for (name, mode), run in runs.items():
        if name == "original" or by_id[name].group != "sweep":
            cut = by_id[name].cut if name in by_id else None
            peaks += peak_rows(name, mode, run, Graph.load(models / f"{name}.tflite"), cut)

    fixture_rows, controls, tests, disagreement = [], None, None, None
    if args.extended:
        disagreement = kernel_sets_on_original(original, graph, args.cuts[-1])
        controls = negative_controls(original, graph, args.cuts[-1], args.out)
        tests = run_tests(args.model, args.config, evidence / "tests.txt")
        print(f"tests: {tests['summary']}")
        data, tensors = make_fixtures.pool_model()
        (models / "fixture_pool.tflite").write_bytes(data)
        pooled = Graph.from_bytes(data)
        names = ["fixture_pool"]
        for grid in args.grids:
            names.append(f"fixture_pool_g{grid}")
            (models / f"{names[-1]}.tflite").write_bytes(convert(pooled, tensors["cut"], grid).data)
            check_equality(models / "fixture_pool.tflite", models / f"{names[-1]}.tflite", tensors["cut"], "reference", None)
        fixtures = compile_matrix(args.out, names, config)
        for (name, mode), run in fixtures.items():
            if not vela.same_cpu_operators(fixtures["fixture_pool", mode], run):
                stop(f"the pooling fixture CPU operators changed in {name} {mode}")
            fixture_rows.append({"model": name, "mode": mode, "sram_kib": run.sram_kib, "estimated_ms": round(run.milliseconds, 6),
                                 "max_pool_operations": run.log.count("Operation MaxPool"), "cpu_operators": run.cpu_compiled.total()})

    # Everything passed. Write the evidence.
    write_csv(results / "benchmarks.csv", rows)
    pairs = merge_kernels(equality)
    if any(r["pass"] != "yes" for r in pairs) or len(pairs) != len(variants) * len({r["input"] for r in pairs}):
        stop("the equivalence table is incomplete")
    write_csv(results / "equivalence.csv", pairs)
    write_csv(evidence / "input_recipes.csv", list({r["input"]: {"input": r["input"], "recipe": r["recipe"]} for r in equality}.values()))
    write_csv(results / "peak_memory.csv", peaks)
    if fixture_rows:
        write_csv(results / "fixtures.csv", fixture_rows)
    write_csv(evidence / "vela_summaries.csv", [{"variant": n, "mode": m, **r.summary} for (n, m), r in runs.items()])
    write_csv(evidence / "cpu_operators.csv", [
        {"variant": n, "mode": m, "source": source, "operator": kind, "output": out, "shape": shape, "count": count}
        for (n, m), r in runs.items() for source, listing in (("vela log", r.cpu_log), ("compiled model", r.cpu_compiled))
        for (kind, out, shape), count in sorted(listing.items())])
    write_csv(evidence / "cycles_by_operator.csv", [
        {"variant": n, "mode": m, "operator": kind, "rows": count, "ms": round(cycles / vela.CLOCK_HZ * 1000, 6)}
        for (n, m), r in runs.items() for kind, (count, cycles) in sorted(r.cycles.items())])
    schedule = []
    for (name, mode), run in runs.items():
        steps = vela.parse_schedule(run.log)
        top = max(step.used for step in steps)
        schedule += [{"variant": name, "mode": mode, **dataclasses.asdict(step)} for step in steps if step.used == top]
    write_csv(evidence / "schedule_peaks.csv", schedule)
    if args.photos:
        write_csv(evidence / "head_ranges.csv", head_ranges(original, graph, args.cuts[-1], args.photos))

    # A variant/input pair counts once, however many kernel sets and tensors it was checked with.
    validation = {
        "variants": len(variants),
        "unique_variant_input_pairs": len(pairs),
        "pairs_by_group": {g: sum(by_id[r["variant"]].group == g for r in pairs) for g in dict.fromkeys(v.group for v in variants)},
        "kernel_sets": args.kernels,
        "inputs_per_variant": len({r["input"] for r in pairs}),
        "mismatches": sum(r["cut_mismatches"] + r["int8_head_mismatches"] + r["output_mismatches"] for r in pairs),
        "vela_runs": len(rows), "vela_runs_with_identical_cpu_operators": sum(r["cpu_operators_identical"] == "yes" for r in rows),
        "legal_cuts": list(graph.legal_cuts),
        "refused_cuts": {t: graph.cut_problems(t) for t in (380, 384, 388, 392, 398) if t < len(graph.tensors)},
        "negative_controls": controls or "not run (--extended)",
        "tests": tests or "not run (--extended)",
        "original_model_builtin_vs_reference": disagreement or "not run (--extended)",
        "photos": {p.name: digest(p.read_bytes()) for p in photo_files(args.photos)} if args.photos else "not run (--photos)",
        "structure": structure,
    }
    (results / "validation.json").write_text(json.dumps(validation, indent=1) + "\n")
    # The report builder reads results and cannot influence them, so it is not listed.
    source = sorted(p for folder in ("src", "scripts", "tests") for p in (ROOT / folder).rglob("*.py")
                    if p.name != "build_report.py")
    manifest = {
        "run_id": started.strftime("%Y%m%dT%H%M%SZ"),
        "started_utc": started.isoformat(timespec="seconds"),
        "seconds": round((datetime.datetime.now(datetime.timezone.utc) - started).total_seconds()),
        "command": ["python", "scripts/reproduce.py", "--model", "$MODEL", "--config", "$INI",
                    *itertools.chain.from_iterable((flag, *map(str, values)) for flag, values in
                                                   (("--cuts", args.cuts), ("--grids", args.grids), ("--kernels", args.kernels))),
                    *(["--extended"] if args.extended else []), *(["--photos", "$PHOTOS"] if args.photos else []), "--out", "build/fresh"],
        "inputs": inputs,
        "source_sha256": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in source},
        "environment": {"python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
                        **{name: version(name) for name in ("ethos-u-vela", "ai-edge-litert", "flatbuffers", "numpy")}},
        "models": {name: {"file": f"models/{name}.tflite", "bytes": (models / f"{name}.tflite").stat().st_size,
                          "sha256": digest((models / f"{name}.tflite").read_bytes())} for name in ("original", *by_id)},
        "vela_runs": [{"variant": n, "mode": m, "exit_status": 0, "command": " ".join(r.command), "log_sha256": digest(r.log.encode()),
                       "compiled_sha256": r.compiled_sha256} for (n, m), r in runs.items()],
        "note": "Vela 5.1.0 output bytes vary between runs of the same input, so log and compiled hashes identify this run only.",
    }
    (results / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")

    fitting = sorted((r for r in rows if r["fits_1110_kib"] == "yes" and r["group"] != "original"), key=lambda r: r["estimated_ms"])
    print(f"equality: {len(pairs)} variant/input pairs, 0 mismatches")
    if fitting:
        best = fitting[0]
        print(f"fastest variant within {CEILING_KIB} KiB: {best['variant']} ({best['mode']}), {best['sram_kib']:.2f} KiB, "
              f"{best['estimated_ms']:.2f} ms ({best['latency_vs_best_original_pct']:+.1f}% against the original)")
    else:
        least = min(rows, key=lambda r: r["sram_kib"])
        print(f"no variant fits {CEILING_KIB} KiB; the smallest is {least['variant']} ({least['mode']}), {least['sram_kib']:.2f} KiB")
    print(f"results written to {results}")
    if args.compare:
        differences = compare_results(results, args.compare)
        for line in differences:
            print(f"  {line}")
        return 1 if differences else 0
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Mismatch, vela.VelaError) as error:
        stop(str(error))
