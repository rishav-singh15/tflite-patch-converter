# TFLite patch converter

This tool takes a quantized TFLite model and writes a new one whose first layers run in overlapping tiles. That lowers peak SRAM on an Ethos-U NPU. The result is still a single TFLite graph with the same input, outputs, quantization and weights, so it goes through Vela like the original and the existing decoder keeps working. Nothing is retrained or recalibrated.

Results for ST's `st_yoloxn_d100_w025` person detector (480×480×3, w8a8), compiled with Vela 5.1.0 for Ethos-U55-64 in Size mode:

| Model | SRAM KiB | Estimated ms | Compiled file KiB | Within 1,110 KiB |
|---|---:|---:|---:|---|
| Original | 1,350.0 | 117.0 | 1,229 | no |
| Cut at tensor 396, 3×3 grid (recommended) | 1,059.4 | 129.5 | 1,256 | yes |
| Cut at tensor 396, 4×4 grid | 966.1 | 135.7 | 1,295 | yes |

I tested 43 patched variants on 34 inputs each, and every one matched the original byte for byte. All 88 Vela compilations kept only the three CPU operators that the original already has. The times are Vela's estimates. Nothing has been run on a board yet.

- [Report (PDF, two pages)](docs/Rishav_Singh_TFLite_Patch_Converter.pdf): results and how it works
- [Design notes](docs/design.md): why the values stay the same, and where a runtime could break that

## Quick start

You need Python 3.12 or 3.13 on Linux x86-64 or on a Mac with Apple Silicon (macOS 12 or later). LiteRT 2.5.0 has no package for Intel Macs. The recorded results come from Python 3.12.16 on Linux x86-64.

On a Mac, `uname -m` should print `arm64`. If Python 3.12 is missing, install it with `brew install python@3.12`. On Linux, some distributions package `venv` separately.

From the project folder:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e .
python -m pytest -q
```

The tests build their own small models. Without the ST model, the 14 tests that need it are skipped and the rest should pass.

The ST model and the Vela configuration are not part of this repository. Point two variables at your copies and run the tests again to include them:

```bash
export MODEL=/path/to/st_yoloxn_d100_w025_coco_person_480x480x3_w8a8_ptq.tflite
export INI=/path/to/himax_vela.ini
python -m pytest -q
```

The model is the COCO person w8a8 PTQ file from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models/6b12b894f13f7aed6812267c/info?targetId=6adf73910df428aa0253c5f2), SHA-256 `6c2ccc8d146ac0849406ed8207e30a5e4cc80df2ffbfb15b7cc15ac9e9c5078d`. The configuration is the `himax_vela.ini` supplied with the task. The benchmark checks both files before it starts.

## Convert one model

```bash
python -m tflite_patch inspect --model "$MODEL"
python -m tflite_patch convert --model "$MODEL" --cut 396 --grid 3 --output build/c396_g3.tflite
python -m tflite_patch verify --original "$MODEL" --patched build/c396_g3.tflite --cut 396
```

`inspect` lists cuts that pass the graph checks. Geometry checks can still refuse a grid. With `--cut 396` it shows the tile windows for each grid. `convert` checks the new file before it puts it in place. `verify` compares structure, interface and values, and ends with

```text
values     30/30 inputs are byte-identical at {'cut': [396], 'int8 head': [575, 545, 605], 'output': [576, 546, 606]}
```

`verify` uses LiteRT's optimized kernels by default. With `--kernels reference` it uses the slower reference kernels. Compare each patched model against the original under the same kernels. Investigate any difference before deployment, even if another kernel set agrees. A test with `--kernels xnnpack` checks the public outputs only.

| Option of `convert` | Meaning |
|---|---|
| `--cut` | Index of the tensor where tiling stops |
| `--grid` | 2, 3 or 4 tiles per side |
| `--layout` | `auto` (default) slices the input through an 8-channel view if it can, which saved SRAM and time on this detector. `plain` slices the image directly, as in the Week 1 report |
| `--partition` | `equal` (default) or `balanced`, which minimizes the largest input window on each axis |
| `--force` | Replace an existing output file. The input model is never overwritten |

Exit status 0 means success, 1 means the patched model differs from the original, 2 means the request was refused or a file cannot be used. A refused cut names the tensor or operator, the reason and the nearest legal cuts, for example

```text
error: tensor 392 is not a legal cut
  tensor 379 also crosses the cut (read by op 18 CONV_2D), so a branch would be split
  nearest legal cuts: 379 before, 394 after
```

For the device, compile the patched file as you would the original. Use an absolute INI path or run beside the INI. Vela 5.1.0 can resolve `dir/file.ini` inside its package. The compiled ST models need `ethos-u` and `DEQUANTIZE`. An uncompiled model uses additional operators, including uint8 `SLICE` on this detector. Check support on any other runtime.

## Reproduce the benchmark

```bash
python scripts/reproduce.py --model "$MODEL" --config "$INI" --out build/fresh --compare results
```

This checks both input hashes and Vela 5.1.0, converts three cuts × three grids in both layouts, runs three LiteRT kernel sets and compiles the original and all variants in both modes. Expect 38 compared runs and 0 differences. `--kernels builtin` runs a shorter check. Use a new output folder for each run.

The model hashes, estimated times, MACs, CPU operators and budget flags must match exactly. Memory may move a little, because Vela does not place buffers identically in every build. The comparison prints each such change as `compiler noise`. It allows 512 bytes, or up to 1% of SRAM between different platforms. For example, the recommended model came out at 1,064.5 KiB instead of 1,059.4 KiB with one ARM Linux build of the same Vela version, so a Mac may show either figure. Both are below the preferred 1,100 KiB.

On an Apple Silicon Mac the same run gave 540 matching pairs, no mismatches and 1,059.38 KiB for the recommended model. One line was reported as a difference: `c396_g3_packed` in Performance mode used 1,194.23 KiB of flash instead of 1,194.75. That is 528 bytes, just over the 512-byte limit, and it is the same small flash movement as in the other rows. I left the limit as it was.

To recreate the full recorded benchmark instead, set `PHOTOS` to a folder containing only `astronaut.png` and `camera.png` from scikit-image 0.26.0. The images are in the wheel under `skimage/data/`. Check their SHA-256 values against `results/validation.json`. Each photo gives two inputs, a resized image and a montage.

```bash
export PHOTOS=/path/to/photos
python scripts/reproduce.py --model "$MODEL" --config "$INI" --out build/full --extended --photos "$PHOTOS"
```

This also tests balanced partitions, seven other cuts containing convolutions, a separate pooling model, negative controls and 2,000 random graphs. The input-only quantization cut 375 is omitted from the sweep. `--photos` also accepts other PNG and JPEG images for experiments. Each stem must be unique, including generated names ending in `_small`.

The PDF is generated from the packaged results:

```bash
python scripts/build_report.py --output build/report.pdf
```

To build it from a new full run, add `--results build/full/results`. Without the Liberation fonts, which a Mac normally does not have, it uses Helvetica and Courier with the same layout.

### Reading the results

| File | Content |
|---|---|
| `results/benchmarks.csv` | One row per model and Vela mode: SRAM, flash, size of the compiled file, estimated latency, change against the original in the same mode, traffic, CPU check, budget check, model hash |
| `results/equivalence.csv` | One row per model and input: mismatches at the cut, the int8 heads and the outputs, summed over the kernel sets listed in the row |
| `results/peak_memory.csv` | What is in SRAM at the peak of each run, without the runs for the other legal cuts |
| `results/validation.json` | Totals, tile windows, structure checks, refused cuts, negative controls, test summary |
| `results/fixtures.csv` | Vela results for the pooling test model, separate from the ST results |
| `results/manifest.json` | Input, source and model hashes, versions, ST compiler commands |
| `results/evidence/` | Vela summaries, CPU operators, cycles by operator type, schedule peaks, per-channel ranges of the int8 heads, test log |

In the packaged test log, $PYTEST_TMP stands for the temporary test directory. Five lines reporting a difference come from intentionally damaged benchmark tables. Each test requires the comparison to catch the damage.

The three CPU operators are the original `DEQUANTIZE` operators behind the outputs. Vela's log calls them `Passthrough`. The CPU check compares type, name, shape and count in the log and in the compiled model.

SRAM and flash are in KiB as Vela reports them. For this model the off-chip flash figure matches the compiled read-only buffer, mostly shared weights. It leaves out the command stream, which grows with the number of tiles, so use `compiled_file_bytes` for the size that has to be stored. Estimated latency covers the NPU only. The per-layer CSV assigns zero cycles to all three CPU operators. SRAM savings are relative to the original in the same mode.

## What is supported

The tiled region supports `QUANTIZE` at the model input, `CONV_2D`, `DEPTHWISE_CONV_2D`, `ADD`, `CONCATENATION` along channels and `MAX_POOL_2D`, with fused NONE, RELU, RELU6 or RELU_N1_TO_1. The input can be int8, or uint8 followed by `QUANTIZE`. Padding, stride, dilation, uneven grids and rectangular inputs are handled. The converter copies the suffix verbatim at the operator level. The CLI still needs LiteRT to load the whole file, and Vela support must be checked separately.

The converter refuses cuts inside residual or concat blocks, any other operator before the cut, dynamic spatial dimensions, batch sizes above one, several subgraphs, float or int16 tiled activations, concatenation along height or width, spatially broadcast Add inputs, and grids that would make every tile read the whole input.

### Limits

- The checks compare LiteRT results on a PC. The compiled network has not been executed on an NPU.
- The argument in [docs/design.md](docs/design.md) depends on how each kernel rounds. Tests cover a finite set of inputs.
- For int8 `ADD` with equal shapes or one scalar constant, the converter preserves the 16-element block boundary of LiteRT 2.5.0’s optimized kernel. If necessary it inserts zero-point `PAD` and a crop around the Add. This guard changes none of the ST graphs. Other runtimes may round differently.
- Batch size is fixed at one, even if the stored input signature permits other batch sizes. Only one model input may feed the tiled region. The checks assume a valid TFLite file and do not replace a general FlatBuffer validator.

## Repository

```text
src/tflite_patch/   graph.py (cuts, file format), geometry.py (tile windows), rewrite.py (new graph),
                    equivalence.py (checks), vela.py (compile and parse), __main__.py (commands)
scripts/            reproduce.py (benchmark), make_fixtures.py (test models), build_report.py (PDF)
tests/              fast tests, plus test_st_model.py for the ST model
docs/               design notes and report
results/            evidence from the recorded run
```
