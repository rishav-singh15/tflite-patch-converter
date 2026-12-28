"""Build the two-page PDF report from the recorded results.

    python scripts/build_report.py

Measured numbers are read from the files in results/, and the few sizes written out in the
text are checked against them. The script fails if the result is not exactly two pages or if
a key number is missing from the extracted text.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from pypdf import PdfReader
from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, Flowable, Frame, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://edgeai.st.com/model-explorer/models/6b12b894f13f7aed6812267c/info?targetId=6adf73910df428aa0253c5f2"
BEST, SMALLEST = "c396_g3_packed", "c396_g4_packed"
OLD_BEST = "c396_g4_plain"
CEILING, PREFERRED = 1110, 1100

INK, MUTED, RULE, TINT = HexColor("#191919"), HexColor("#5c5c5c"), HexColor("#c9ced4"), HexColor("#eaf1fb")
HEAD = HexColor("#1b4f8a")
SEGMENTS = [HexColor(c) for c in ("#257de0", "#f47230", "#00b894", "#f2a600")]
MARGIN = 18 * mm
WIDTH = A4[0] - 2 * MARGIN


def use_fonts() -> tuple[str, str, str]:
    """Embed Liberation Sans and Mono where installed.

    The built-in Helvetica and Courier have the same character widths, so the layout does
    not change without them.
    """
    folder = Path("/usr/share/fonts/truetype/liberation")
    files = {"Text": "LiberationSans-Regular.ttf", "Text-Bold": "LiberationSans-Bold.ttf", "Mono": "LiberationMono-Regular.ttf"}
    if not all((folder / name).exists() for name in files.values()):
        return "Helvetica", "Helvetica-Bold", "Courier"
    for name, file in files.items():
        pdfmetrics.registerFont(TTFont(name, folder / file))
    pdfmetrics.registerFontFamily("Text", normal="Text", bold="Text-Bold", italic="Text", boldItalic="Text-Bold")
    return tuple(files)


class Results:
    """The recorded evidence, indexed by variant and Vela mode."""

    def __init__(self, folder: Path):
        def table(name):
            with open(folder / name, newline="") as file:
                return list(csv.DictReader(file))

        self.runs = {(r["variant"], r["mode"]): r for r in table("benchmarks.csv")}
        self.cycles = {(r["variant"], r["mode"], r["operator"]): float(r["ms"]) for r in table("evidence/cycles_by_operator.csv")}
        self.peaks = table("peak_memory.csv")
        pools = table("fixtures.csv")
        assert len(pools) == 8 and all(int(row["cpu_operators"]) == 0 for row in pools)
        self.heads = table("evidence/head_ranges.csv")
        self.validation = json.loads((folder / "validation.json").read_text())
        self.manifest = json.loads((folder / "manifest.json").read_text())
        self.date = datetime.fromisoformat(self.manifest["started_utc"]).strftime("%d %B %Y")
        pairs = table("equivalence.csv")
        assert len(pairs) == self.validation["unique_variant_input_pairs"] == 43 * 34
        assert all(row["pass"] == "yes" for row in pairs)
        assert len(self.runs) == self.validation["vela_runs"] == 88
        assert all(r["cpu_operators"] == "3" and r["compiled"] == "yes" for r in self.runs.values())
        tests = self.validation["tests"]
        self.random_total, self.random_converted = tests["random_graphs"], tests["random_graphs_converted_and_identical"]
        bad = [k for k, r in self.runs.items() if r["cpu_operators_identical"] != "yes"]
        if bad or self.validation["mismatches"]:
            sys.exit(f"error: the recorded results contain failures: {bad}")

    def sram(self, variant, mode="Size") -> float:
        return float(self.runs[variant, mode]["sram_kib"])

    def ms(self, variant, mode="Size") -> float:
        return float(self.runs[variant, mode]["estimated_ms"])

    def value(self, variant, column, mode="Size") -> float:
        return float(self.runs[variant, mode][column])

    def extra_ms(self, variant, operator) -> float:
        return self.cycles[variant, "Size", operator] - self.cycles["original", "Size", operator]

    def segments(self, variant) -> list[float]:
        """Peak SRAM in KiB split into frame, quantized image, stitched output and the rest."""
        parts = [0.0, 0.0, 0.0, 0.0]
        for row in self.peaks:
            if (row["variant"], row["mode"]) == (variant, "Size"):
                name, role = row["allocation"], row["role"]
                if role == "model input":
                    kind = 0
                elif name == "tfl.quantize" or re.fullmatch(r"tile_\w+/t375(_packed)?", name):
                    kind = 1
                elif role in ("stitched cut", "row of tiles being joined"):
                    kind = 2
                else:
                    kind = 3
                parts[kind] += float(row["kib"])
        assert abs(sum(parts) - self.sram(variant)) < 1e-6, (variant, parts)
        return parts


def n(value: float, digits: int = 1) -> str:
    """Thousands separators and half-up rounding, as in the Week 1 report."""
    return f"{Decimal(value).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP):,}"


class PeakChart(Flowable):
    """Stacked bars of peak SRAM with the ceiling as a reference line."""

    names = ("Input frame", "Quantized frame or tile", "Stitched cut and row being joined", "Other buffers and gaps")
    label, bar, gap, total = 126, 14, 7, 1400

    def __init__(self, bars, fonts):
        super().__init__()
        self.bars, (self.text, self.bold, _) = bars, fonts
        self.width, self.height = WIDTH, 17 + len(bars) * (self.bar + self.gap) + 9

    def draw(self):
        c, left = self.canv, self.label
        scale = (self.width - left - 58) / self.total
        c.setFont(self.text, 8.8)
        x = 0
        for name, color in zip(self.names, SEGMENTS):
            c.setFillColor(color)
            c.rect(x, self.height - 8, 7, 7, stroke=0, fill=1)
            c.setFillColor(INK)
            c.drawString(x + 10, self.height - 7.5, name)
            x += 10 + pdfmetrics.stringWidth(name, self.text, 8.8) + 14
        top, ceiling = self.height - 17, left + CEILING * scale
        for row, (name, parts, strong) in enumerate(self.bars):
            y = top - (row + 1) * self.bar - row * self.gap
            font = self.bold if strong else self.text
            c.setFillColor(INK)
            c.setFont(font, 9.3)
            c.drawString(0, y + 4, name)
            c.drawRightString(self.width, y + 4, f"{n(sum(parts))} KiB")
            x = left
            for value, color, on in zip(parts, SEGMENTS, (white, INK, INK, INK)):
                if not value:
                    continue
                c.setFillColor(color)
                c.rect(x, y, value * scale - 1.2, self.bar, stroke=0, fill=1)
                caption, middle = f"{value:,.0f}", x + value * scale / 2
                wide = pdfmetrics.stringWidth(caption, self.text, 8.8)
                if abs(middle - ceiling) < wide / 2 + 4:  # keep the number clear of the reference line
                    middle = ceiling + wide / 2 + 4
                if wide + 6 < value * scale:
                    c.setFillColor(on)
                    c.setFont(self.text, 8.8)
                    c.drawCentredString(middle, y + 4, caption)
                x += value * scale
        c.setStrokeColor(MUTED)
        c.setLineWidth(1.1)
        c.setDash(5, 3)
        c.line(ceiling, 9, ceiling, top + 2)
        c.setDash()
        c.setFillColor(MUTED)
        c.setFont(self.text, 8.8)
        c.drawCentredString(ceiling, 0, f"ceiling {CEILING:,} KiB")


def build(results: Results, target: Path) -> None:
    fonts = text, bold, mono = use_fonts()
    base = ParagraphStyle("base", fontName=text, fontSize=10, leading=13.1, textColor=INK, spaceAfter=5)
    style = {
        "body": base,
        "title": ParagraphStyle("title", base, fontName=bold, fontSize=16, leading=19, spaceAfter=2),
        "byline": ParagraphStyle("byline", base, textColor=MUTED, fontSize=9.5, spaceAfter=7),
        "head": ParagraphStyle("head", base, fontName=bold, fontSize=11.5, leading=14, textColor=HEAD, spaceBefore=5, spaceAfter=3),
        "note": ParagraphStyle("note", base, fontSize=8.8, leading=11.2, textColor=MUTED, spaceAfter=6),
        "cell": ParagraphStyle("cell", base, fontSize=9.3, leading=11, spaceAfter=0),
        "right": ParagraphStyle("right", base, fontSize=9.3, leading=11, spaceAfter=0, alignment=TA_RIGHT),
    }
    r, story = results, []
    entry = r.validation["structure"][BEST]
    assert entry["replicated_operators"] == 22 * 9 and entry["shared_constant_tensors"] == 34
    assert entry["suffix_operators"] == 210


    def add(kind: str, words: str) -> None:
        story.append(Paragraph(" ".join(words.split()), style[kind]))

    saving = 100 * (1 - r.sram(BEST) / r.sram("original"))
    slower = 100 * (r.ms(BEST) / r.ms("original") - 1)
    v = r.validation
    grids = ("g2", "g3", "g4")

    # Page 1 --------------------------------------------------------------------------
    add("title", "TFLite patch converter for the ST person detector")
    add("byline", f"Rishav Singh, {r.date}")

    add("head", "Result")
    add("body", f"""I built a converter that takes the quantized TFLite detector and writes one new TFLite file whose first
        layers run tile by tile. I recommend the <b>cut at tensor 396 with a 3×3 grid, compiled in Size mode</b>. Vela’s SRAM
        figure falls from {n(r.sram("original"))} to <b>{n(r.sram(BEST))} KiB</b> ({n(saving)}% less), and the estimated NPU time
        rises from {n(r.ms("original"))} to <b>{n(r.ms(BEST))} ms</b> ({n(slower)}% more). That is
        {n(PREFERRED - r.sram(BEST))} KiB under the preferred {PREFERRED:,} KiB and {n(CEILING - r.sram(BEST))} KiB under the {CEILING:,} KiB
        ceiling.
        If {n(r.sram("original"), 0)} KiB is available, the original is still the faster choice.""")
    assert set(v["kernel_sets"]) == {"builtin", "reference", "xnnpack"} and v["inputs_per_variant"] == 34 and len(v["photos"]) == 2
    add("body", f"""The patched models gave the same values as the original in every test. I ran {v["variants"]} variants on
        {v["inputs_per_variant"]} inputs each: 17 general patterns, 13 aimed at tile edges and seams, and four images made from
        two photos. In all <b>{v["unique_variant_input_pairs"]:,} comparisons</b> the joined
        tensor, the three int8 heads and the three float outputs matched byte for byte, with both LiteRT’s
        reference and optimized kernels. The final outputs also matched with XNNPACK. Inputs, output order, shapes and
        quantization are unchanged. All {v["vela_runs"]} Vela compilations kept just the original three CPU operations, one
        Dequantize per output.""")
    add("head", "Setup")
    add("body", f"""The model is <link href="{SOURCE}" color="#1b4f8a"><u>ST’s</u></link>
        <font name="{mono}" size="8.8">st_yoloxn_d100_w025</font> COCO person detector, 480×480×3, w8a8 post-training
        quantized. SHA-256 of the file I used:<br/>
        <font name="{mono}" size="8.8">{r.manifest["inputs"]["model"]["sha256"]}</font><br/>
        I compiled with Vela {r.manifest["environment"]["ethos-u-vela"]} for Ethos-U55-64 at 400 MHz, using the supplied
        <font name="{mono}" size="8.8">himax_vela.ini</font> unchanged (My_Sys_Cfg, My_Mem_Mode_Parent). Times are Vela’s NPU
        estimates, without the CPU operations or the decoder. I have not run anything on a board yet.""")

    add("head", "All requested cuts and grids")
    rows = [["", "Size mode", "", "", "Performance mode", "", ""],
            ["Cut / grid", "SRAM KiB", "Flash KiB", "Est. ms", "SRAM KiB", "Flash KiB", "Est. ms"]]
    order = ["original", *(f"c{cut}_{grid}_packed" for cut in (378, 379, 396) for grid in grids)]
    for name in order:
        label = "Original" if name == "original" else f"{name[1:4]} / {name[6]}×{name[6]}"
        rows.append([label, *(n(r.value(name, column, mode), digits) for mode in ("Size", "Performance")
                              for column, digits in (("sram_kib", 2), ("flash_kib", 2), ("estimated_ms", 2)))])
    assert r.sram(BEST) <= CEILING < r.sram(BEST, "Performance")  # so only the Size half of the row is highlighted
    marks = [("BACKGROUND", (0, order.index(BEST) + 2), (3, order.index(BEST) + 2), TINT),
             ("FONTNAME", (0, order.index(BEST) + 2), (3, order.index(BEST) + 2), bold)]
    table = Table(rows, colWidths=[WIDTH * w for w in (0.16, *([0.14] * 6))], rowHeights=[14, 14, *([14.6] * len(order))])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), text), ("FONTSIZE", (0, 0), (-1, -1), 9.3), ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("SPAN", (1, 0), (3, 0)), ("SPAN", (4, 0), (6, 0)), ("ALIGN", (1, 0), (6, 0), "CENTER"),
        ("FONTNAME", (0, 0), (-1, 1), bold), ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LINEBELOW", (1, 0), (3, 0), 0.5, RULE), ("LINEBELOW", (4, 0), (6, 0), 0.5, RULE),
        ("LINEBELOW", (0, 1), (-1, 1), 0.8, INK), ("LINEBELOW", (0, 2), (-1, 2), 0.5, RULE),
        ("LINEBELOW", (0, 5), (-1, 5), 0.5, RULE), ("LINEBELOW", (0, 8), (-1, 8), 0.5, RULE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK), *marks]))
    story.append(table)
    story.append(Spacer(1, 4))
    add("note", f"""SRAM is Vela’s “Total SRAM used”. The highlighted result fits in Size mode only.
        All {v["vela_runs"]} runs are in results/benchmarks.csv. Vela’s placement varies slightly between builds:
        an ARM Linux build gave 1,064.5 KiB for the highlighted file, still under {PREFERRED:,}.""")

    flash = [r.value(name, "flash_kib", mode) for name in order for mode in ("Size", "Performance")]
    assert all(1194 < x < 1196 for x in flash)
    stored = [r.value(name, "compiled_file_bytes") / 1024 for name in ("original", BEST, SMALLEST)]
    sweep = {k: x for k, x in r.runs.items() if x["group"] == "sweep"}
    other = [(k, x) for k, x in sweep.items() if x["fits_1110_kib"] == "yes"]
    assert [k for k, _ in other] == [("c397_g4_packed", "Size")]
    cuts = sorted({x["cut"] for x in sweep.values()})
    assert len(cuts) == 7
    floor = r.sram("original")
    assert min(r.sram(k, m) for k, m in r.runs if k[:4] in ("c378", "c379")) == floor
    patched = {key: r.ms(*key) for key in r.runs if key[0] != "original"}
    assert min(patched.values()) > r.ms("original")
    assert min((key for key in patched if r.sram(*key) <= CEILING), key=patched.get) == (BEST, "Size")
    add("body", f"""Cuts 378 and 379 come too early to help. The last Add of the first residual stack still runs at full size, with
        tensor 379 (450 KiB), its two inputs (225 KiB each) and the concat destination 394 (450 KiB) in memory together. That
        is {n(floor, 0)} KiB again. Cut 396 comes after this block, so the block is tiled too and the peak drops.""")
    add("body", f"""Every patched version is slower than the original because the overlap between tiles is computed more than once. Of
        those that fit under {CEILING:,} KiB, 396 with 3×3 is the fastest. Of seven other cuts I tried, only 397 with 4×4 fits
        ({n(r.sram("c397_g4_packed"))} KiB, {n(r.ms("c397_g4_packed"))} ms, Size mode). Tiles share one copy of the weights, so
        flash stays near 1,195 KiB. The longer command stream grows the file from {n(stored[0], 0)} to
        {n(stored[1], 0)} KiB for 3×3 and {n(stored[2], 0)} KiB for 4×4.""")

    window = v["structure"][BEST]["windows"]["rows"][1]
    keep, need, read = window["keep"], window["need"], window["read"]
    assert PREFERRED < CEILING
    add("head", "How the converter works")
    add("body", f"""For each tile, a Slice reads the part of the image it needs, overlap included. The early layers run on it with the
        original weights, a second Slice trims the result, and Concatenation joins the pieces into tensor 396. The other
        210 operators run once, unchanged.""")
    add("body", f"""For example, output rows {keep[0]} to {keep[1] - 1} depend on input rows {need[0]} to {need[1] - 1}. The converter reads
        {read[0]} to {read[1] - 1}, because starting on a multiple of the total stride, 8, keeps every layer in step with the
        original.""")
    add("body", """The cut must be the only tensor passing from the tiled part to the rest. Cutting at 392 would split a branch, because
        operator 18 still needs tensor 379, so the converter refuses it and suggests 379 or 394.""")

    story.append(PageBreak())

    # Page 2 --------------------------------------------------------------------------
    add("head", "Reading the input differently is what gets it under the ceiling")
    add("body", f"""In my Week 1 layout even 4×4 needed {n(r.sram(OLD_BEST))} KiB. The 675 KiB image has to stay in memory while
        the tiles are read, and each quantized tile took far more room than its data. A 160×160×3 tile holds 75 KiB, but Vela
        stored it in 16-channel blocks, so three channels took the space of sixteen: 400 KiB.""")
    add("body", """The new layout views the 480×480×3 image as 480×180×8, slices and quantizes in that view, and then goes back
        to the RGB shape. Reshape does not move any bytes, so the values stay the same, and Vela now stores the same tile in
        75 KiB. The peak moves away from the input to a residual Add.""")
    assert r.segments(OLD_BEST)[:2] == [675, 400] and r.segments("original")[:2] == [675, 675]  # sizes used in the text
    bars = [("Original", r.segments("original"), False), ("396, 4×4, Week 1 layout", r.segments(OLD_BEST), False),
            ("396, 4×4, new layout", r.segments(SMALLEST), False), ("396, 3×3, new layout", r.segments(BEST), True)]
    story.append(Spacer(1, 4))
    story.append(PeakChart(bars, fonts))
    story.append(Spacer(1, 4))
    gap = sum(int(row["bytes"]) for row in r.peaks if row["variant"] == SMALLEST
              and row["mode"] == "Size" and row["role"] == "alignment gap")
    assert r.segments(BEST) == [675, 0, 150, 234.375]
    assert r.segments(OLD_BEST) == [675, 400, 140.625, 42.5]
    add("note", f"""Size mode, KiB, at the moment of peak use. The recommended model holds 675 KiB of input, 150 KiB of
        stitched output and 234.375 KiB of tile data. The 4×4 total for the new layout includes a {gap}-byte gap. Labels are
        rounded.""")

    rows = [["Cut 396, Size mode", "Week 1 layout", "", "New layout", ""],
            ["Grid", "SRAM KiB", "Est. ms", "SRAM KiB", "Est. ms"]]
    for grid in grids:
        pair = [f"c396_{grid}_{layout}" for layout in ("plain", "packed")]
        rows.append([f"{grid[1]}×{grid[1]}", *(n(f(x), 2) for x in pair for f in (r.sram, r.ms))])
    table = Table(rows, colWidths=[WIDTH * w for w in (0.28, *([0.18] * 4))], rowHeights=[14] * len(rows))
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), text), ("FONTSIZE", (0, 0), (-1, -1), 9.3), ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("FONTNAME", (0, 0), (-1, 1), bold),
        ("SPAN", (1, 0), (2, 0)), ("SPAN", (3, 0), (4, 0)), ("ALIGN", (1, 0), (4, 0), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LINEBELOW", (1, 0), (2, 0), 0.5, RULE), ("LINEBELOW", (3, 0), (4, 0), 0.5, RULE),
        ("LINEBELOW", (0, 1), (-1, 1), 0.8, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK)]))
    story.append(table)
    story.append(Spacer(1, 6))

    old, new = "c396_g3_plain", BEST
    traffic = [r.value(x, "off_chip_flash_traffic_bytes") / 1e6 for x in (old, new)]
    macs, moved = (100 * (r.value(new, k) / r.value("original", k) - 1) for k in ("macs", "sram_traffic_bytes"))
    add("body", f"""The new layout is also faster. For 3×3 it saves {n(r.sram(old) - r.sram(new))} KiB and
        {n(r.ms(old) - r.ms(new))} ms against Week 1, with {n(r.extra_ms(old, "Quantize") - r.extra_ms(new, "Quantize"))} ms of
        that in Quantize and {n(r.extra_ms(old, "Conv2D") - r.extra_ms(new, "Conv2D"))} ms in Conv2D. Vela can use larger
        convolution stripes, and its flash traffic estimate drops from {n(traffic[0], 2)} to {n(traffic[1], 2)} MB. Overlap still has a
        price: the recommended model does {n(macs)}% more MACs than the original and moves {n(moved)}% more data through SRAM.""")
    small = "c396_g4_packed_balanced"
    assert r.sram(small) == min(r.sram(*key) for key in r.runs)
    add("body", f"""If SRAM matters more than time, the smallest result is <b>{n(r.sram(small))} KiB</b> at {n(r.ms(small))} ms. It
        uses 4×4 with balanced tiles, where the edge tiles, which have less overlap, produce a little more of the output.""")

    control, kernels = v["negative_controls"]["halo_one_step_short"], v["original_model_builtin_vs_reference"]
    assert control["inputs_that_failed"] == control["inputs"] == 30
    assert v["tests"]["different_with_optimized_kernels"] == v["tests"]["different_without_add"] == 0
    add("head", "Testing beyond this detector")
    add("body", f"""The detector has no pooling before these cuts, so I tested MaxPool2D on a separate int8 model with SAME and VALID
        padding. All three grids matched and compiled in both modes with no CPU operators.""")
    add("body", f"""I also ran the converter on {r.random_total:,} random graphs with odd sizes, strides, dilation, pooling, residuals
        and channel joins. It converted {r.random_converted:,}, and all of them matched on two inputs each with reference and
        optimized kernels. It refused the other {r.random_total - r.random_converted}, because every tile would have had to read
        the whole image.""")
    add("body", f"""These graphs exposed a real bug in an earlier version. LiteRT’s optimized int8 Add works in blocks of 16 values
        and can round the leftover values differently, so tiling could move a value from one case to the other. Nine graphs
        failed for this reason. The converter now pads and crops around such an Add when it has to, and all nine match. The
        detector was never affected, and its patched files are the same with and without the fix. As a
        check on the tests themselves, making the overlap eight rows too short failed on all {control["inputs"]} synthetic inputs.""")

    add("head", "Limits and next steps")
    add("body", f"""The converter handles one static image at a time and refuses operators that it cannot tile before the cut,
        such as ResizeBilinear. Tests on a finite set of inputs are strong evidence, not a proof. The next step is the board: run
        both compiled models on the same frames, compare the int8 heads before Dequantize, and measure real memory and time. PC
        output is not a safe reference for this, because even there the original’s reference and optimized kernels differ on
        {n(100 * kernels["different"] / kernels["int8_head_values"])}% of head values.""")
    rows = v["structure"][BEST]["windows"]["rows"]
    shared = rows[0]["need"][1] - rows[1]["need"][0]
    fine = [h for h in r.heads if h["shape"] == "1x60x60x18"]
    assert len(fine) == 18 and len({h["scale"] for h in fine}) == 1
    step = float(fine[0]["scale"])
    lowest = min(fine, key=lambda h: float(h["photo_min"]))
    add("body", f"""In training I would try two things. First, move some 3×3 layers past the cut. Neighbouring tiles need
        {shared} shared rows or columns of input today, and fewer early 3×3 layers would shrink that. I would judge it by
        small-person recall and COCO person AP as well as SRAM and time.""")
    add("body", f"""Second, check calibration. The 60×60 head uses one step of {n(step, 3)} for all 18 channels, and channel
        {lowest["channel"]} reached −{n(-float(lowest["photo_min"]))} on the photos, so a few wide channels may cost the others
        precision. I would compare float and int8 accuracy first.""")

    def footer(canvas, document):
        canvas.setFont(text, 8.8)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(A4[0] - MARGIN, 9 * mm, f"{document.page} / 2")

    # Date the file by the evidence run it describes, so that a rebuild gives the same bytes.
    os.environ["SOURCE_DATE_EPOCH"] = str(int(datetime.fromisoformat(r.manifest["started_utc"]).timestamp()))
    document = BaseDocTemplate(str(target), pagesize=A4, title="TFLite patch converter: results for the ST person detector",
                               author="Rishav Singh", subject="Export-time patching of a quantized detector for Ethos-U55",
                               invariant=1)
    frame = Frame(MARGIN, 15 * mm, WIDTH, A4[1] - 30 * mm, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    document.addPageTemplates(PageTemplate(frames=[frame], onPage=footer))
    document.build(story)


def check(results: Results, path: Path) -> None:
    pages = PdfReader(path).pages
    if len(pages) != 2:
        sys.exit(f"error: the report has {len(pages)} pages, not 2")
    words = " ".join(" ".join(page.extract_text() for page in pages).split())
    wanted = [results.manifest["inputs"]["model"]["sha256"], results.date]
    wanted += [n(results.value(BEST, c, m), 2) for c in ("sram_kib", "estimated_ms") for m in ("Size", "Performance")]
    missing = [w for w in wanted if w not in words]
    if missing:
        sys.exit(f"error: the PDF text lacks {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the two-page PDF report from results/.")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "Rishav_Singh_TFLite_Patch_Converter.pdf")
    args = parser.parse_args()
    results = Results(args.results)
    build(results, args.output)
    check(results, args.output)
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes, 2 pages)")


if __name__ == "__main__":
    main()
