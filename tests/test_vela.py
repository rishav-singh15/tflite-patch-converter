"""The Vela result reader must refuse anything that is not a complete, matching run."""

from collections import Counter
from importlib.util import find_spec

import pytest

from tflite_patch import convert, vela
from tflite_patch.graph import Graph

# A stand-in configuration for these tests only. Benchmarks use the supplied himax_vela.ini.
TEST_INI = """
[System_Config.My_Sys_Cfg]
core_clock=400e6
axi0_port=Sram
axi1_port=OffChipFlash
Sram_clock_scale=1.0
Sram_burst_length=32
Sram_read_latency=16
Sram_write_latency=16
OffChipFlash_clock_scale=0.0625
OffChipFlash_burst_length=32
OffChipFlash_read_latency=64
OffChipFlash_write_latency=64
[Memory_Mode.My_Mem_Mode_Parent]
const_mem_area=Axi1
arena_mem_area=Axi0
cache_mem_area=Axi0
"""

LOG = """Schedule: 'graph'
\t0: Operation Conv2D  - OFM 1, 8, 8, 4 (in Sram)
\t\tAssigned Cascade = 0
\t\tMemory Used: 2048 bytes (op=1024, buf=0, ccd=0, nl=1024)
Allocation, memory Sram, usage mask: FeatureMap|Staging
Start Time - End Time  : Start Addr -   End Addr: Tensor Size: Memory Usage: Format         : Name
         0 -          3:        0x0 -      0x400:        1024:         2048: NHWC           : input:0
         1 -          5:      0x400 -      0x800:        1024:         2048: NHCWB16        : a
         3 -          7:      0x400 -      0x800:        1024:         2048: NHCWB16        : a_alias
Allocation Peak Tensor Size: 2048 bytes == 2 KiB

Total SRAM used                                  2.00 KiB
Total Off-chip Flash used                        1.50 KiB

CPU operators = 2 (10.0%)
   CPU: Passthrough = head:0 (outputs [1, 4, 4, 2])
   CPU: Passthrough = head:1 (outputs [1, 2, 2, 2])
NPU operators = 18 (90.0%)
   NPU: Conv2D = a (outputs [1, 8, 8, 4])
"""

SUMMARY = {"experiment": "default", "network": "m", **vela.TARGET, "core_clock": "400000000.0",
           "inference_time": "0.001", "cycles_total": "400000", "sram_memory_used": "2.0",
           "off_chip_flash_memory_used": "1.5"}


def write_summary(path, **changes):
    row = {**SUMMARY, **changes}
    path.write_text(",".join(row) + "\n" + ",".join(row.values()) + "\n")
    return path


def test_listing_schedule_and_allocations():
    assert vela.parse_cpu_listing(LOG) == Counter({("Passthrough", "head:0", "1x4x4x2"): 1,
                                                   ("Passthrough", "head:1", "1x2x2x2"): 1})
    assert vela.parse_schedule(LOG)[0].non_local == 1024
    peak = vela.find_peak(vela.parse_allocations(LOG))
    assert (peak.time, peak.sum, peak.bytes, peak.holes) == (1, 2048, 2048, 0)


def test_an_empty_cpu_set_is_not_a_missing_listing():
    none = "CPU operators = 0 (0.0%)\nNPU operators = 18 (100.0%)\n"
    assert vela.parse_cpu_listing(none) == Counter()
    for bad, message in ((LOG.replace("CPU operators = 2", "CPU operators = 3"), "announces 3 CPU operators but lists 2"),
                         ("no listing here", "0 CPU listings"), (LOG + LOG, "2 CPU listings")):
        with pytest.raises(vela.VelaError, match=message):
            vela.parse_cpu_listing(bad)


def test_aliased_ranges_are_counted_once():
    rows = vela.parse_allocations(LOG)
    peak = vela.find_peak(rows)
    at_three = [a for a in rows if a.start <= 3 <= a.end]
    assert len(at_three) == 3 and peak.sum == 2048  # `a` and `a_alias` share one address range


@pytest.mark.parametrize("change, message", [
    ({"network": "other"}, "result is for 'other'"),
    ({"system_config": "Ethos_U55_Deep_Embedded"}, "system_config"),
    ({"memory_mode": "Sram_Only"}, "memory_mode"),
    ({"accelerator_configuration": "Ethos_U55_128"}, "accelerator_configuration"),
    ({"core_clock": "500000000.0"}, "core clock"),
    ({"inference_time": "1.0"}, "not in seconds"),
])
def test_summaries_for_another_target_are_refused(tmp_path, change, message):
    vela.parse_summary(write_summary(tmp_path / "good.csv"), "m")
    with pytest.raises(vela.VelaError, match=message):
        vela.parse_summary(write_summary(tmp_path / "bad.csv", **change), "m")


def test_bytes_are_not_mistaken_for_kib():
    vela.check_units(SUMMARY, LOG)
    with pytest.raises(vela.VelaError, match="the log reports 2.00 KiB"):
        vela.check_units({**SUMMARY, "sram_memory_used": "2048"}, LOG)


def fake_vela(tmp_path, script: str) -> str:
    path = tmp_path / "fake-vela"
    path.write_text("#!/bin/sh\n" + script)
    path.chmod(0o755)
    return str(path)


def test_failed_silent_and_stale_runs_are_refused(tmp_path):
    def attempt(name, script):
        return vela.compile_model(tmp_path, "m.tflite", "c.ini", "Size", name, fake_vela(tmp_path, script))

    with pytest.raises(vela.VelaError, match="status 3: out of memory"):
        attempt("failed", "echo out of memory >&2; exit 3")
    with pytest.raises(vela.VelaError, match="log is missing or empty"):
        attempt("silent", "exit 0")
    with pytest.raises(vela.VelaError, match="no compiled model"):
        attempt("nothing", "echo compiled")
    with pytest.raises(vela.VelaError, match="expected one summary CSV, found 0"):
        attempt("no_summary", "echo compiled; echo x > no_summary/m_vela.tflite")
    with pytest.raises(vela.VelaError, match="cannot run"):
        vela.compile_model(tmp_path, "m.tflite", "c.ini", "Size", "absent", str(tmp_path / "not-there"))
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "m_summary_My_Sys_Cfg.csv").write_text("old result")
    with pytest.raises(vela.VelaError, match="not empty"):
        attempt("used", "exit 0")


def test_a_different_cpu_operator_at_the_same_count_is_noticed():
    def run(log, compiled):
        return vela.Compilation([], SUMMARY, Counter(log), Counter(compiled), "")

    a, b = ("Passthrough", "head:0", "1x4x4x2"), ("Passthrough", "head:1", "1x2x2x2")
    c, d = ("DEQUANTIZE", "head:0", "1x4x4x2"), ("DEQUANTIZE", "head:1", "1x2x2x2")
    baseline = run([a, b], [c, d])
    assert vela.same_cpu_operators(baseline, run([b, a], [d, c]))
    assert not vela.same_cpu_operators(baseline, run([a, a], [c, d]))
    assert not vela.same_cpu_operators(baseline, run([a, b], [c, ("SLICE", "head:1", "1x2x2x2")]))
    assert not vela.same_cpu_operators(baseline, run([a], [c]))


@pytest.mark.skipif(find_spec("ethosu") is None, reason="ethos-u-vela is not installed")
def test_pooling_inside_tiles_compiles_without_new_cpu_operators(models, tmp_path):
    graph, cut = Graph.load(models.path["pool"]), models.tensors["pool"]["cut"]
    (tmp_path / "test.ini").write_text(TEST_INI)
    (tmp_path / "before.tflite").write_bytes(models.path["pool"].read_bytes())
    (tmp_path / "after.tflite").write_bytes(convert(graph, cut, 2).data)
    for mode in vela.MODES:
        before, after = (vela.compile_model(tmp_path, f"{name}.tflite", "test.ini", mode, f"out/{name}/{mode}")
                         for name in ("before", "after"))
        assert vela.same_cpu_operators(before, after) and not after.cpu_compiled
        assert after.log.count("Operation MaxPool") == 4 * before.log.count("Operation MaxPool")
        assert vela.find_peak(vela.parse_allocations(after.log)).bytes == after.sram_kib * 1024
        # The compiled file holds the command stream on top of what Vela counts as flash.
        assert after.compiled_bytes == (tmp_path / f"out/after/{mode}/after_vela.tflite").stat().st_size
        assert after.compiled_bytes > after.flash_kib * 1024
