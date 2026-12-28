"""Run Vela and read its results strictly.

A row is produced only from a run that exited with status 0 into an empty directory and
wrote one compiled model, one summary for this network and target, and one CPU listing.
Everything else raises VelaError, so a missing or stale file can never look like a result.
"""

from __future__ import annotations

import csv
import hashlib
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .graph import Graph, ids

MODES = ("Size", "Performance")
TARGET = {
    "accelerator_configuration": "Ethos_U55_64",
    "system_config": "My_Sys_Cfg",
    "memory_mode": "My_Mem_Mode_Parent",
}
CLOCK_HZ = 400e6


class VelaError(Exception):
    """A compilation or one of its outputs cannot be trusted."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise VelaError(message)


def find_executable() -> str:
    """The `vela` installed beside the running Python, so that versions cannot be mixed up."""
    beside = Path(sys.executable).with_name("vela")
    return str(beside) if beside.exists() else "vela"


def command(model: str, config: str, mode: str, out_dir: str) -> list[str]:
    """The requested command line, unchanged apart from the paths and the mode."""
    return [
        "vela", model,
        "--accelerator-config", "ethos-u55-64",
        "--config", config,
        "--system-config", "My_Sys_Cfg",
        "--memory-mode", "My_Mem_Mode_Parent",
        "--optimise", mode,
        "--output-dir", out_dir,
        "--show-cpu-operations",
        "--verbose-schedule", "--verbose-allocation", "--verbose-performance",
    ]


def version(executable: str | None = None) -> str:
    executable = executable or find_executable()
    try:
        result = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=60)
    except OSError as error:
        raise VelaError(f"cannot run {executable}: {error.strerror}") from error
    _require(result.returncode == 0, f"{executable} --version exited with status {result.returncode}")
    return result.stdout.strip()


# Parsers -------------------------------------------------------------------------------


def parse_summary(path: Path, network: str) -> dict[str, str]:
    """The single data row of a summary CSV, checked against the requested target."""
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    _require(len(rows) == 1, f"{path.name}: expected one result row, found {len(rows)}")
    row = rows[0]
    _require(row.get("network") == network, f"{path.name}: result is for {row.get('network')!r}, not {network!r}")
    for key, value in TARGET.items():
        _require(row.get(key) == value, f"{path.name}: {key} is {row.get(key)!r}, not {value!r}")
    try:
        _require(float(row["core_clock"]) == CLOCK_HZ, f"{path.name}: core clock is {row['core_clock']}")
        cycles = float(row["cycles_total"]) / float(row["core_clock"])
        _require(abs(cycles - float(row["inference_time"])) < 1e-6, f"{path.name}: inference_time is not in seconds")
    except (KeyError, ValueError) as error:
        raise VelaError(f"{path.name}: missing or invalid column {error}") from error
    return row


def check_units(summary: dict[str, str], log: str) -> None:
    """The CSV memory columns are KiB only if they agree with the labelled lines of the log."""
    for column, label in (("sram_memory_used", "SRAM"), ("off_chip_flash_memory_used", "Off-chip Flash")):
        found = re.findall(rf"^Total {label} used\s+([\d.]+) KiB$", log, re.M)
        _require(len(found) == 1, f"the log has {len(found)} 'Total {label} used' lines, expected one")
        _require(abs(float(found[0]) - float(summary[column])) <= 0.0051,
                 f"{column} is {summary[column]} but the log reports {found[0]} KiB")


def parse_cpu_listing(log: str) -> Counter:
    """CPU operators named in the log, as (type, output name, output shape) with multiplicity."""
    headers = list(re.finditer(r"^CPU operators = (\d+) ", log, re.M))
    _require(len(headers) == 1, f"the log has {len(headers)} CPU listings, expected one")
    block = log[headers[0].end():].split("NPU operators = ", 1)[0]
    found = re.findall(r"^\s+CPU: (\S+) = (.*) \(outputs \[([\d, ]*)\]\)$", block, re.M)
    listing = Counter((kind, name, "x".join(shape.split(", "))) for kind, name, shape in found)
    _require(listing.total() == int(headers[0][1]),
             f"the log announces {headers[0][1]} CPU operators but lists {listing.total()}")
    return listing


def compiled_cpu_operators(path: Path) -> Counter:
    """CPU operators left in the compiled model: everything that is not an ethos-u command stream."""
    graph = Graph.load(path)
    names = [graph.op_name(index) for index in range(len(graph.ops))]
    _require("ethos-u" in names, f"{path.name} contains no ethos-u operator")
    left = Counter()
    for index, name in enumerate(names):
        if name != "ethos-u":
            for t in ids(graph.ops[index].outputs):
                left[(name, graph.tensor_name(t), "x".join(map(str, graph.shape(t))))] += 1
    return left


@dataclass(frozen=True)
class Step:
    """One operation of the final schedule with Vela's own memory breakdown, in bytes."""

    index: int
    operator: str
    ofm: str
    cascade: int
    used: int
    op: int
    buffers: int
    cascade_buffers: int
    non_local: int


def parse_schedule(log: str) -> list[Step]:
    steps, head, cascade = [], None, 0
    for line in log.splitlines():
        if match := re.match(r"\s*(\d+): Operation (\S+)\s+- OFM ([\d, ]+)", line):
            head, cascade = match, 0
        elif match := re.search(r"Assigned Cascade = (\d+)", line):
            cascade = int(match[1])
        elif match := re.search(r"Memory Used: (\d+) bytes \(op=(\d+), buf=(\d+), ccd=(\d+), nl=(\d+)\)", line):
            _require(head is not None, "a memory line appears before any operation")
            steps.append(Step(int(head[1]), head[2], head[3].replace(", ", "x"), cascade, *map(int, match.groups())))
            head = None
    _require(bool(steps), "the log contains no schedule")
    return steps


@dataclass(frozen=True)
class Allocation:
    start: int
    end: int
    low: int
    high: int
    size: int
    format: str
    name: str


@dataclass(frozen=True)
class Peak:
    """The live SRAM ranges at one allocation time. Aliased ranges are listed once."""

    time: int
    live: tuple[Allocation, ...]
    aliases: tuple[Allocation, ...]
    bytes: int  # highest address in use anywhere, which is what the summary reports

    @property
    def sum(self) -> int:
        return sum(a.size for a in self.live)

    @property
    def holes(self) -> int:
        return self.bytes - self.sum


def parse_allocations(log: str) -> list[Allocation]:
    """The SRAM allocation table, checked against the total that Vela prints below it."""
    match = re.search(r"^Allocation, memory Sram.*?\n.*?\n(.*?)^Allocation Peak Tensor Size: (\d+) bytes", log, re.M | re.S)
    _require(match is not None, "the log contains no SRAM allocation table")
    rows = []
    for line in match[1].splitlines():
        # times : addresses : size : running total : format : tensor name (may contain colons)
        times, addresses, size, _, form, name = (cell.strip() for cell in line.split(":", 5))
        start, end = (int(value) for value in times.split("-"))
        low, high = (int(value, 16) for value in addresses.split("-"))
        rows.append(Allocation(start, end, low, high, int(size), form, name))
    _require(bool(rows), "the SRAM allocation table is empty")
    top = max(a.high for a in rows)
    _require(top == int(match[2]), f"allocations end at byte {top}, but Vela reports a peak of {match[2]}")
    return rows


def find_peak(allocations: list[Allocation]) -> Peak:
    """The first time at which the most distinct SRAM bytes are live."""

    def live(time: int) -> list[Allocation]:
        return [a for a in allocations if a.start <= time <= a.end]

    def distinct(rows):
        kept, aliases = {}, []
        for a in sorted(rows, key=lambda a: (-a.size, a.low, a.start, a.name)):
            if (a.low, a.high) in kept:
                aliases.append(a)
            else:
                _require(not any(a.low < k.high and k.low < a.high for k in kept.values()),
                         f"partially overlapping SRAM allocations at {a.name}")
                kept[a.low, a.high] = a
        return tuple(kept.values()), tuple(aliases)

    times = sorted({a.start for a in allocations})
    best = max(times, key=lambda t: (sum(a.size for a in distinct(live(t))[0]), -t))
    kept, aliases = distinct(live(best))
    return Peak(best, kept, aliases, max(a.high for a in allocations))


def cycles_by_operator(path: Path, summary: dict[str, str]) -> dict[str, tuple[int, float]]:
    """Estimated cycles per original operator type from the per-layer CSV: {type: (rows, cycles)}."""
    totals: dict[str, tuple[int, float]] = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            rows, cycles = totals.get(row["Original Operator"], (0, 0.0))
            totals[row["Original Operator"]] = rows + 1, cycles + float(row["Op Cycles"])
    total = sum(cycles for _, cycles in totals.values())
    _require(abs(total - float(summary["cycles_total"])) <= 1, f"{path.name}: the layers do not add up to the total")
    return totals


# Compilation ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Compilation:
    command: list[str]
    summary: dict[str, str]
    cpu_log: Counter
    cpu_compiled: Counter
    log: str = field(repr=False)
    compiled_sha256: str = ""
    compiled_bytes: int = 0  # whole file; Vela's flash figure leaves out the command stream
    cycles: dict[str, tuple[int, float]] = field(default_factory=dict)

    def number(self, column: str) -> float:
        return float(self.summary[column])

    @property
    def sram_kib(self) -> float:
        return self.number("sram_memory_used")

    @property
    def flash_kib(self) -> float:
        return self.number("off_chip_flash_memory_used")

    @property
    def milliseconds(self) -> float:
        return self.number("inference_time") * 1000


def compile_model(
    root: Path, model: str, config: str, mode: str, out_dir: str, executable: str | None = None
) -> Compilation:
    """Compile `model` in one mode. All paths are relative to `root`, which becomes the cwd.

    `config` should be a bare file name: Vela reads a two-part relative path such as
    `dir/file.ini` as one of its own bundled configurations.
    """
    if mode not in MODES:
        raise VelaError(f"unknown mode {mode}; choose one of {', '.join(MODES)}")
    out = root / out_dir
    _require(not out.exists() or not any(out.iterdir()), f"{out_dir} is not empty; refusing to mix runs")
    out.mkdir(parents=True, exist_ok=True)
    line = command(model, config, mode, out_dir)
    executable = executable or find_executable()
    try:
        result = subprocess.run([executable, *line[1:]], cwd=root, capture_output=True, text=True, timeout=1800)
    except OSError as error:
        raise VelaError(f"cannot run {executable}: {error.strerror}") from error
    (out / "vela.log").write_text(result.stdout)
    (out / "vela.err").write_text(result.stderr)
    if result.returncode:
        reason = (result.stderr or result.stdout).strip().splitlines() or ["no output"]
        raise VelaError(f"{model} ({mode}): Vela exited with status {result.returncode}: {reason[-1]}")
    return read_run(out, Path(model).stem, line)


def read_run(out: Path, network: str, line: list[str]) -> Compilation:
    """Validate and parse the files of one finished run."""
    log_path, compiled = out / "vela.log", out / f"{network}_vela.tflite"
    log = log_path.read_text() if log_path.exists() else ""
    _require(bool(log.strip()), f"{out.name}: the Vela log is missing or empty")
    _require(compiled.exists() and compiled.stat().st_size > 0, f"{out.name}: no compiled model {compiled.name}")
    summaries = sorted(out.glob("*_summary_*.csv"))
    _require(len(summaries) == 1, f"{out.name}: expected one summary CSV, found {len(summaries)}")
    summary = parse_summary(summaries[0], network)
    check_units(summary, log)
    listing, left = parse_cpu_listing(log), compiled_cpu_operators(compiled)
    _require(listing.total() == left.total(),
             f"{out.name}: the log lists {listing.total()} CPU operators but the compiled model has {left.total()}")
    data = compiled.read_bytes()
    cycles = cycles_by_operator(out / f"{network}_per-layer.csv", summary)
    return Compilation(line, summary, listing, left, log, hashlib.sha256(data).hexdigest(), len(data), cycles)


def same_cpu_operators(baseline: Compilation, candidate: Compilation) -> bool:
    """True if type, output identity and multiplicity match, in the log and in the compiled model."""
    return baseline.cpu_log == candidate.cpu_log and baseline.cpu_compiled == candidate.cpu_compiled
