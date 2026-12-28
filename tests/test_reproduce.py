"""The comparison with recorded results: what must be equal, and what the compiler may move."""

import csv
import json

import pytest
import reproduce

ROW = {"variant": "c1_g2_packed", "mode": "Size", "model_sha256": "ab", "sram_kib": "1000.0", "flash_kib": "500.0",
       "estimated_ms": "12.5", "macs": "7", "cpu_operators": "3", "fits_1110_kib": "yes"}


def folder(path, **changes):
    path.mkdir()
    with open(path / "benchmarks.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, ROW)
        writer.writeheader()
        writer.writerow({**ROW, **changes})
    return path


def test_compiler_noise_is_reported_but_is_not_a_difference(tmp_path, capsys):
    """Two runs of Vela 5.1.0 on the same file can differ by a few hundred bytes of flash and, rarely, of SRAM."""
    old = folder(tmp_path / "old")
    assert reproduce.compare_results(folder(tmp_path / "same"), old) == []
    assert "0 differences" in capsys.readouterr().out
    assert reproduce.compare_results(folder(tmp_path / "noise", sram_kib="1000.484375", flash_kib="500.125"), old) == []
    out = capsys.readouterr().out
    assert "0 differences" in out and "c1_g2_packed Size: sram_kib moved from 1000.0 to 1000.484375" in out


@pytest.mark.parametrize("machine, sram, differences", [
    ("x86_64", "1005.140625", 1), ("arm64", "1005.140625", 0), ("arm64", "1010.5", 1), ("arm64", "989.5", 1)])
def test_sram_may_move_further_only_between_platforms(tmp_path, capsys, machine, sram, differences):
    old, new = folder(tmp_path / "old"), folder(tmp_path / "new", sram_kib=sram)
    for path, name in ((old, "x86_64"), (new, machine)):
        (path / "manifest.json").write_text(json.dumps({"environment": {"system": "Linux", "machine": name}}))
    assert len(reproduce.compare_results(new, old)) == differences
    out = capsys.readouterr().out
    assert ("platforms differ" in out) == (machine != "x86_64")
    assert ("moved from 1000.0" in out) == (not differences)


def test_budget_flag_must_agree_even_between_platforms(tmp_path, capsys):
    old, new = folder(tmp_path / "old"), folder(tmp_path / "new", sram_kib="1001", fits_1110_kib="no")
    for path, name in ((old, "x86_64"), (new, "arm64")):
        (path / "manifest.json").write_text(json.dumps({"environment": {"system": "Linux", "machine": name}}))
    assert len(reproduce.compare_results(new, old)) == 1
    assert "1 differences" in capsys.readouterr().out


@pytest.mark.parametrize("change", [{"sram_kib": "1001.5"}, {"flash_kib": "498.9"}, {"estimated_ms": "12.500001"}, {"macs": "8"},
                                    {"model_sha256": "cd"}, {"cpu_operators": "4"}, {"fits_1110_kib": "no"}, {"mode": "Performance"}])
def test_real_differences_are_found(tmp_path, capsys, change):
    assert len(reproduce.compare_results(folder(tmp_path / "new", **change), folder(tmp_path / "old"))) == 1
    assert "1 differences" in capsys.readouterr().out
