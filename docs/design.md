# Design notes

How the converter works, why the patched model returns the same values, and what the checks can and cannot show.

## What is emitted

For every grid cell the converter writes one copy of the operators before the cut:

1. `SLICE` reads an overlapping window from the original model input.
2. Every ancestor operator of the cut is repeated with its original operator code, options, weights, biases, scales and zero points. The converter adds activation tensors and small shape, slice or padding constants. An Add may receive extra positions temporarily, as explained under [Kernel sets](#kernel-sets).
3. `SLICE` keeps the part of the result that belongs to this tile.

`CONCATENATION` joins the tiles of a row along the width and the rows along the height. The last join writes into the original cut tensor, and all later operators stay as they were. Original tensors keep their index, so inputs, outputs, output order and signatures need no translation. Prefix activations that nothing uses any more stay in the tensor list without a producer or a reader.

## Why kept values should match

Height and width are independent, so take one axis. Let *n* be the input length and *S* the product of strides on a path to the cut. The planner checks that branches have the same accumulated stride where they meet.

1. **Coverage.** The boundaries 0 = b₀ < b₁ < … < b_g = L split the cut axis into disjoint intervals, so every cut position is kept by exactly one tile.
2. **Needed input.** A windowed operator with effective kernel k = (taps − 1)·d + 1, stride s and leading padding p computes outputs [a, b) from inputs [a·s − p, (b − 1)·s − p + k), clipped to the frame. `required_input` applies this backwards from the kept interval. Both sides of an Add and all inputs of a channel concat need the same positions. Where branches meet again, their needs are merged.
3. **Phase.** SAME padding is p = ⌊max(0, (⌈n/s⌉ − 1)·s + k − n) / 2⌋, which depends on n only through n mod s. The window is therefore widened to start at a multiple of S and to end at a position congruent to n modulo S. By induction over the layers, every local length is congruent to the full-frame length modulo the strides that follow. Each repeated operator then computes the same leading padding as the original, and local position j is full-frame position j + start / (stride so far).
4. **Exact part.** `trace` recomputes local sizes, padding and origins forward from the operator options, without using steps 2 and 3, and tracks which local values have the same operands as in the full frame. Values beyond a true frame edge are padding in both graphs. Values beyond an inner tile edge are padding only in the tile, so every position that reads one is excluded. A plan is refused unless all kept positions are in the exact part.
5. **Padding values.** Convolution uses the activation zero point for real zero. Max pooling ignores out-of-range positions. No artificial padding at a tile edge reaches a kept value. When a pointwise Add needs extra positions, `PAD` uses each input’s zero point and the result is cropped immediately.
6. **Arithmetic.** With the same operands, options and constants, a repeated integer operator returns the same integer at each kept position.
7. **Joins.** `SLICE`, `RESHAPE` and `CONCATENATION` copy values. The tensors they connect have the same type, scale and zero point, so nothing is rescaled.
8. **Suffix.** The operators after the cut are unchanged and read the same cut values.

Step 6 assumes deterministic arithmetic with the same rounding for corresponding positions. That assumption needs checking on each runtime. See [Kernel sets](#kernel-sets).

### Example: middle tile row of a 3×3 grid at tensor 396

The cut has 60 rows, S is 8 and the receptive field is 43.

| Step | Rows |
|---|---|
| Kept at the cut | [20, 40) |
| Input needed | [146, 341) |
| Input read | [144, 344) |
| Local cut | 25 rows, the first is full-frame row 144 / 8 = 18 |
| Crop | local rows [2, 22) |

The starting position matters as much as the size. Rows [15, 30) of the same cut need input [106, 261). The wider window [98, 266) contains all of it, but the input of its third layer then starts at row 49, which a stride of 2 cannot line up with the original. `tests/test_geometry.py` checks this case and compares 150 random operator chains with a separate one-dimensional implementation.

## Which cuts are legal

The converter follows data dependencies backwards from the cut, so an unrelated operator with a lower index stays outside the tiled region. These are the main graph requirements.

- every operator in the region is `QUANTIZE` at the model input, `CONV_2D`, `DEPTHWISE_CONV_2D`, `ADD`, `CONCATENATION` along channels or `MAX_POOL_2D`, with int8 activations and a static batch-one NHWC shape.
- the region reads exactly one model input.
- no value other than the cut leaves the region.

The last rule is what keeps residual and concat blocks whole. In the ST model tensor 379 feeds both the residual chain and the short branch that joins it at the concat. At tensor 392 the short branch still needs 379 after the cut, so 379 would have to exist in full as well, and the cut is refused.

## Input layouts

In the `plain` layout each tile is sliced from the RGB image and then quantized. This is the graph from the Week 1 report. In the `packed` layout the image 1×H×W×3 is first viewed as 1×H×(3W/8)×8. Tiles are sliced and quantized in that view and then viewed as 1×h×w×3 again. `RESHAPE` keeps the byte order and `QUANTIZE` works on single values, so both layouts return the same values. Slices must fall on whole groups of 8 values, which widens some windows to a multiple of 8 pixels.

`--layout auto` uses `packed` when the model input is read only by `QUANTIZE`, has fewer than 8 channels and has a row length divisible by 8. Otherwise it uses `plain`.

Three decisions in Vela 5.1.0 help explain this detector’s results. File names refer to `ethosu/regor/compiler` in the Vela source distribution, the native backend that Vela 5.1.0 uses by default.

- Vela can fold `SLICE` into its consumer (`MoveSplitSliceToConsumer` in `graphir_optimiser.cpp`).
- The elementwise packing pass can increase depth for shallow tensors. Its checks exclude sliced operations (`scheduler_packing.cpp`).
- The scheduler can use NHCWB16, a format that reserves channels in groups of 16. Some connections need linear NHWC storage instead. The producer and consumer shapes are among the inputs to this decision (`UpdateSchedulerTensor` in `scheduler.cpp`).

At 396 with equal 4×4 tiles, the plain layout produces an interior `tile_r2c2/t375` with 160×160×3 values. Vela’s Size allocation is 409,600 bytes in NHCWB16. The packed layout uses 76,800 bytes in NHWC for `tile_r2c2/t375_packed`. Its next convolution reads the values as RGB. Both layouts quantize the same values at this cut.

With the 3×3 layout, the central tile’s first convolution has an output stripe one row high in the plain schedule and ten rows high in the packed schedule. The Vela log also changes the weight buffer from none to 608 bytes for that operation. These observations are consistent with better weight reuse. Total flash traffic and the cycle estimates are in `results/benchmarks.csv` and `results/evidence/cycles_by_operator.csv`. The raw Vela logs are created locally under the benchmark output directory.

## Peak SRAM

`vela.find_peak` takes the first allocation time with the largest total of distinct live ranges. A range that appears under two names after an in-place Add is counted once. Nonidentical overlapping ranges are refused. Vela’s reported SRAM corresponds to the highest allocated end address over the whole run. The CSV includes any difference between that reserved amount and the distinct live bytes at the chosen time. A peak in the schedule and the allocator’s high address can differ. See `results/peak_memory.csv` for the principal variants, and `results/evidence/schedule_peaks.csv` for all ST runs.

In Size mode the original first reaches 1,350 KiB when the 675 KiB uint8 input and its equally large int8 copy coexist. There is a second peak at the last Add of the first residual stack. Tensor 379 (450 KiB), tensors 388 and 391 (225 KiB each) and the concat destination 394 (450 KiB) are live together. Tensors 387 and 388 alias the same storage. The Add writes into part of the concat destination. Cuts 378 and 379 leave this work at full resolution.

At 396 with equal packed 3×3 tiles the corresponding Add runs on the central tile. The peak at allocation time 206 is 1,084,800 bytes.

| Live storage | Bytes | KiB |
|---|---:|---:|
| Full input | 691,200 | 675 |
| Stitched tensor 396 | 115,200 | 112.5 |
| One row of tiles | 38,400 | 37.5 |
| Local 379 and concat destination 394 | 160,000 | 156.25 |
| Two local Add inputs | 80,000 | 78.125 |
| Total | 1,084,800 | 1,059.375 |

The full input survives until the last read. Other buffers, including the stitch, also span multiple tiles. A graph with nine tiles therefore does not divide peak SRAM by nine. With equal packed 4×4 tiles the live buffers total 988,800 bytes. A 496-byte gap brings reserved SRAM to 989,296 bytes (966.109375 KiB). In the plain 4×4 case the peak occurs during the initial convolution cascade. The frame, quantized tile, stitched cut, row and remaining buffers use 675 + 400 + 112.5 + 28.125 + 42.5 = 1,258.125 KiB.

## Kernel sets

The comparison runs with three LiteRT kernel sets: `builtin` (optimized kernels, no delegate), `reference`, and `xnnpack` (LiteRT's default, with the XNNPACK delegate, public outputs only).

Compare the two graphs **within each kernel set**. LiteRT 2.5.0’s optimized same-shape int8 `ADD` rounds some values differently in a complete 16-element block and in its scalar remainder. With input scales 0.055 and 0.03, output scale 0.07 and the settings in `test_reference_add_does_not_depend_on_position`, 515 of the 65,536 operand pairs differ from reference in one long tensor, and none differ in 8-element tensors. A repeated pair of −127 and −44 gives −111 in full blocks and −110 in the remainder. Reference results are independent of the tested lengths. The recorded run used x86-64. An ARM64 Linux build of the same version, run under emulation, gave the same 515 pairs and the same 16-element boundary.

An earlier version of the converter changed optimized results in 9 of 1,996 accepted random graphs. The two shapes can have different remainders, so a kept value can otherwise move between rounding paths. `rewrite.add_padding` handles two operands of equal shape, or one operand and a scalar constant, as follows. LiteRT adds a scalar over the whole flat tensor, so it has the same remainder. A constant with one value per channel is added pixel by pixel and needs no guard.

1. If the tile contains no position from the original scalar remainder, choose a padded element count divisible by 16.
2. Otherwise preserve the original remainder length and the distance of the last relevant pixel from the end. When a remainder spans rows, keep the full row width. This puts each retained element on its original rounding path.
3. Use the least-area matching spatial shape in the search, zero-point pad the activations, run the copied Add and immediately crop. This may add work and temporary memory. No padding is needed for the ST variants.

`tests/test_review.py` replays all nine failing seeds, tests scalar and per-channel constants, checks 1,000 random tail masks and compiles a padded Add case in both modes. The full sweep checks both reference and optimized results for every accepted random graph on two inputs. The 16-element observation is specific to the tested kernel. Other targets and kernel versions require separate checks.

On the unmodified detector the optimized and reference runs differ on 1,522 of 1,445,850 int8 head values over the 17 general inputs. The maximum difference is one step. The first observed difference is at operator 163, a convolution in a detection head. This is why a device comparison should run **both compiled models** on the same frames and compare the int8 buffers before the three CPU dequantizations. Then measure application memory and latency separately.

## What the tests show

- `tests/test_geometry.py`: kept outputs against an independent implementation, phase, coverage, optimal balanced boundaries.
- `tests/test_graph.py`: legal cuts, split branches, unsupported operators and details, damaged files, including 500 copies with one flipped bit.
- `tests/test_rewrite.py`: weight sharing, untouched suffix and interface, buffer alignment, determinism, tampering.
- `tests/test_equivalence.py`: fixtures with pooling inside the tiles, random graphs, outdated shapes after the cut, and converters broken on purpose.
- `tests/test_cli.py`, `tests/test_vela.py`: command line, and refusal of failed, stale, incomplete or mismatched compiler results.
- `tests/test_st_model.py` checks the ST graph, equality and budget. These tests need the external model. The budget test also needs the INI.
- `tests/test_reproduce.py` and `tests/test_review.py` check benchmark comparison and regression cases, including damaged models and output paths.

Equal results on test inputs support the argument above but do not prove it for every input. They were obtained in LiteRT on a PC. The code that Vela generates was compiled and inspected but not executed.

## The heads of the ST model

The serialized output order is 576, 546, 606. The corresponding int8 tensors 575, 545 and 605 have spatial sizes 30×30, 60×60 and 15×15. All have 18 channels. The graph contains a convolutional stem, depthwise and pointwise layers, residual and concat blocks, two bilinear upsampling operations in the feature pyramid, and three detection heads. For example, operator 170 concatenates tensors 544, 543 and 538 with 12, 3 and 3 channels. Operator 171 dequantizes that result. Preserve the exact channel and output order for the existing decoder.

`results/evidence/head_ranges.csv` lists zero-based raw channel indices. This avoids inferring decoder semantics from layer names. On the four photo inputs, channels 4, 10 and 16 of the 60×60 head have long negative tails. Channel 16 reaches about −87. The head uses one scale of 0.3991027 and zero point 112. The export establishes the scale, but these four images do not establish what set it during calibration or whether a different scale would improve accuracy. For that question, compare the float and int8 models on labeled held-out images using the actual decoder.

## Notes on Vela 5.1.0

- For this detector the off-chip flash total matches the compiled read-only buffer. The compiled file also stores the command stream and metadata. The command stream is about 33 kB for the original, 61 kB for 396 with 3×3 and 100 kB with 4×4 in Size mode. Use `compiled_file_bytes` for the complete file.
- The per-layer CSV assigns zero cycles to the three CPU dequantizations. The latency in the report excludes their runtime cost.
- The off-chip flash figure can move slightly between compilations of the same file. SRAM can move too. The variant at 437 with packed 4×4 tiles gave 1,497.75 KiB in one run and 1,498.23 KiB in another, because of a 496-byte gap. The recommended model gave 1,059.375 KiB in 200 of 200 repeated compilations on x86-64. An ARM64 Linux build of Vela 5.1.0 under emulation gave 1,064.516 KiB with the plain command and 1,059.375 KiB with the verbose flags that the benchmark uses. Estimated time and MACs were identical. `--compare` prints every movement. It allows 512 bytes, or 1% of SRAM between different platforms, and the budget flags must always agree. For deployment, use the summary of the file that you actually ship.
- An unprefixed two-part relative INI path such as `dir/file.ini` can resolve inside Vela’s installed configuration folder. The benchmark stages the unchanged file beside the model directory and passes its bare filename.
- For 396 with a 4×4 grid, `--partition balanced` places the cut boundaries at 0, 16, 30, 44 and 60. This reduces the largest input window from 160×160 to 152×152 while keeping total pixels read at 1.5625 times the frame. It saves a little more SRAM at a small latency cost in Size mode.

## Limits

- Batch one, static shapes, one subgraph, int8 activations, square grids of 2, 3 or 4. The input signature may say −1 for the batch, but a patched model cannot be resized to a larger batch.
- The compiled ST models use the same CPU operator set. Running the uncompiled graph requires a runtime with the emitted operator versions and types, including uint8 `SLICE` for this model.
- Not supported before the cut: other operators, concatenation along height or width, Add with spatially broadcast activations or spatially varying constants, TANH or SIGN_BIT activations.
- The observed Vela schedule retains the ST input through the last tile read. Other runtimes may schedule the graph differently.

The code uses the generated schema module `ai_edge_litert.schema_py_generated` and the interpreter options `experimental_preserve_all_tensors` and `experimental_op_resolver_type`. They are not stable public interfaces. `requirements-lock.txt` lists the versions that were tested. The generated packer does not guarantee the schema’s requested 16-byte buffer alignment, so `graph.py` aligns buffers itself.
