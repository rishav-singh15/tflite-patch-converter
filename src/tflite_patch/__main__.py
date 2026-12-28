"""Command line: inspect legal cuts, convert a model, verify a converted model.

Exit status: 0 success, 1 the patched model differs from the original, 2 the request was refused.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import __version__
from .equivalence import KERNELS, Mismatch, Pair, compare_interface, compare_structure, run_inputs
from .geometry import GRIDS, LAYOUTS, PARTITIONS, Plan, plan_tiles
from .graph import ConversionError, Graph
from .rewrite import convert


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _size(shape) -> str:
    return "x".join(map(str, shape))


def describe_plan(plan: Plan) -> list[str]:
    height, width = plan.largest_read
    lines = [
        f"stride {_size(plan.stride)}, receptive field {_size(plan.field)}, layout {plan.layout}, partition {plan.partition}",
        f"largest tile input {height}x{width}; tiles read {plan.input_overhead:.2f}x the input pixels in total",
    ]
    for name, parts in (("rows", plan.rows), ("columns", plan.cols)):
        lines.append(f"{name}: " + "  ".join(f"keep {t.keep} read {t.read}" for t in parts))
    return lines


def inspect(args) -> int:
    graph = Graph.load(args.model)
    print(f"model    {Path(args.model).name}")
    print(f"sha256   {sha256(args.model)}")
    print(f"graph    {len(graph.ops)} operators, {len(graph.tensors)} tensors, {len(graph.model.buffers)} buffers")
    for side, tensors in (("input", graph.inputs), ("output", graph.outputs)):
        for t in tensors:
            print(f"{side:<8} {t} {graph.type_name(t)} {_size(graph.shape(t))} {graph.tensor_name(t)}")
    if args.cut is not None:
        region = graph.region(args.cut)
        print(f"\ncut {args.cut}: legal, {len(region.ops)} operators are replicated per tile")
        for grid in GRIDS:
            try:
                plan = plan_tiles(graph, region, grid, args.partition, args.layout)
                print(f"\n{grid}x{grid} grid\n  " + "\n  ".join(describe_plan(plan)))
            except ConversionError as error:
                print(f"\n{grid}x{grid} grid\n  refused: {error}")
        return 0
    print("\nlegal cuts\n  tensor  producer                shape            stride  field")
    for t in graph.legal_cuts:
        try:
            plan = plan_tiles(graph, graph.region(t), GRIDS[0])
            window = f"{_size(plan.stride):<7} {_size(plan.field)}"
        except ConversionError as error:
            window = str(error)
        print(f"  {t:<7} {graph.label(graph.producer[t]):<23} {_size(graph.shape(t)):<16} {window}")
    if not graph.legal_cuts:
        print("  none")
    return 0


def _convert(args) -> int:
    model, output = Path(args.model), Path(args.output)
    before = Graph.load(model)
    if output.exists():
        if output.samefile(model):
            raise ConversionError("the output path is the input model; choose another file")
        if not args.force:
            raise ConversionError(f"{output} already exists; use --force to replace it")
    result = convert(before, args.cut, args.grid, args.partition, args.layout)

    # Write next to the destination, check the reopened file, and only then publish it.
    digest = sha256(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=output.parent, prefix=f".{output.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(result.data)
        facts = compare_structure(Graph.load(model), Graph.load(temporary), args.cut)
        compare_interface(model, temporary)
        if sha256(model) != digest:
            raise ConversionError(f"{model} changed while it was being converted")
        os.chmod(temporary, 0o644)
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    size, original = len(result.data), model.stat().st_size
    print(f"wrote    {output}")
    print(f"sha256   {sha256(output)}")
    print(f"size     {size} bytes ({100 * (size / original - 1):+.2f}% against the original)")
    print(f"cut      tensor {args.cut}, {args.grid}x{args.grid} grid")
    print("plan     " + "\n         ".join(describe_plan(result.plan)))
    print(f"graph    {facts['replicated_operators']} replicated, {facts['suffix_operators']} unchanged, added {facts['added_operators']}")
    print(f"weights  {facts['shared_constant_tensors']} constant tensors shared by all {facts['tiles']} tiles, none copied")
    print("checked  structure, interface and LiteRT allocation; run `verify` for bit equality")
    return 0


def _verify(args) -> int:
    reports = [Path(args.csv)] if args.csv else []
    if args.save_failure:
        reports.append(Path(args.save_failure if args.save_failure.endswith(".npz") else args.save_failure + ".npz"))
    protected = [Path(args.original), Path(args.patched)]
    for path in reports:
        for other in protected:
            if path.resolve() == other.resolve() or (path.exists() and other.exists() and path.samefile(other)):
                raise ConversionError(f"verification output {path} would overwrite {other}")
        protected.append(path)
    pair = Pair(args.original, args.patched, args.cut, args.kernels)
    facts = pair.structure
    compare_interface(args.original, args.patched)
    print(f"structure  equal outside the {facts['tiles']}-tile region; {facts['shared_constant_tensors']} constant tensors shared")
    print("interface  names, order, types, shapes, quantization and signatures are equal")
    rows, failed = [], 0
    for row in run_inputs(pair, pair.inputs()):
        details, image = row.pop("details"), row.pop("image")
        rows.append(row)
        if row["pass"]:
            continue
        failed += 1
        bad = next(d for d in details if d["mismatches"] or not d["equal"])
        print(f"DIFFERENT  {row['input']}: {bad['stage']} tensor {bad['tensor']}, {bad['mismatches']} elements, "
              f"max error {bad['max_error']}, first {bad['first']}")
        if args.save_failure and failed == 1:
            np.savez_compressed(args.save_failure, input=image, name=row["input"], tensor=bad["tensor"])
            print(f"           input saved to {args.save_failure}")
    if failed and args.kernels != "reference" and any(pair.graph.op_name(i) == "ADD" for i in pair.region.ops):
        print("note       LiteRT's optimized int8 ADD can depend on the position of a value, so an exact patch can")
        print("           fail here; repeat with --kernels reference to diagnose (docs/design.md, Kernel sets)")
    if args.csv:
        with open(args.csv, "w", newline="") as file:
            writer = csv.DictWriter(file, rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    compared = {stage: [p.tensor for p in pair.probes if p.stage == stage] for stage in ("cut", "int8 head", "output")}
    print(f"values     {len(rows) - failed}/{len(rows)} inputs are byte-identical at {compared}")
    return 1 if failed else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tflite_patch", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, run, text: str):
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(run=run)
        return sub

    def tiling(sub):
        sub.add_argument("--partition", choices=PARTITIONS, default="equal",
                         help="equal tiles, or boundaries that minimize the largest tile input")
        sub.add_argument("--layout", choices=LAYOUTS, default="auto",
                         help="how tiles read the input: plain slices, packed 8-deep view, or packed when possible")

    sub = add("inspect", inspect, "List legal cut tensors, or explain one cut and its tile windows.")
    sub.add_argument("--model", required=True)
    sub.add_argument("--cut", type=int, help="tensor index to explain")
    tiling(sub)

    sub = add("convert", _convert, "Write one patched model that computes everything before the cut in tiles.")
    sub.add_argument("--model", required=True)
    sub.add_argument("--cut", type=int, required=True, help="tensor index where tiling stops")
    sub.add_argument("--grid", type=int, required=True, help="tiles per side: 2, 3 or 4")
    sub.add_argument("--output", required=True)
    sub.add_argument("--force", action="store_true", help="replace an existing output file")
    tiling(sub)

    sub = add("verify", _verify, "Compare a patched model with its original: structure, interface and bytes.")
    sub.add_argument("--original", required=True)
    sub.add_argument("--patched", required=True)
    sub.add_argument("--cut", type=int, required=True)
    sub.add_argument("--kernels", choices=KERNELS, default="builtin",
                     help="LiteRT kernels: builtin (default), reference, or xnnpack (outputs only)")
    sub.add_argument("--csv", help="write one row per input")
    sub.add_argument("--save-failure", help="save the first failing input to this .npz file")

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (ConversionError, OSError) as error:  # OSError: a path that cannot be read or written
        print(f"error: {error}", file=sys.stderr)
        return 2
    except Mismatch as error:
        print(f"different: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
