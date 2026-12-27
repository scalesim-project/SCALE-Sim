# Trace streaming in SCALE-Sim

Streaming reduced **peak memory and CPU time by a factor of 4.0 each** across the 197 configurations both versions completed (geometric means). All 3,416 output files were byte-identical between versions.

The [baseline](https://github.com/scalesim-project/SCALE-Sim/commit/5d56644a6170931508621eafc68a1c8e641821b0) saves traces after each layer but retains the matrices until the run ends. [Streaming](https://github.com/scalesim-project/SCALE-Sim/commit/34a2b7c5c121243d1126c06c6cb38a6d1bca4347) processes dense demands in windows, writes trace rows in blocks or discards them, and releases matrices after each layer. It also simplifies read-buffer lookups and batches output writes.

## Reported cases

The [#69](https://github.com/scalesim-project/SCALE-Sim/issues/69) convolution completed in **685 MB** with traces. In [#53](https://github.com/scalesim-project/SCALE-Sim/issues/53), going from 1 to 16 layers added **4 MB** with streaming (Table 1).

**Table 1.** Peak memory in separate weight-stationary tests with estimated DRAM bandwidth (`CALC`). Baseline runs stopped at the 12,288 MB limit where indicated.

| Case | Traces | Baseline | Streaming |
|---|---|---:|---:|
| #69 · 1080×1920×32 convolution | On / off | Both stopped | 685 / 670 MB |
| #69 · YOLO, 22 layers | Off | Stopped in layer 1 | 933 MB |
| #53 · 1 / 4 / 16 layers | Off | 507 / 1,325 / 4,718 MB | 52 / 54 / 56 MB |

The #69 tests used a 256×256 array and 8 MB per SRAM. The #53 test used the Python API, which loads fewer libraries than the command line.

## Performance

Baseline memory grew with simulated work. Streaming used 163–644 MB across 203 configurations (Figure 1). It ran faster in 196 of 197 pairs. The exception was a 64³ GEMM on a 64×64 input-stationary array (1.32 to 1.36 s, **0.97×**), within run-to-run variation. Geometric mean speed-up was 3.1× with traces and 9.7× without.

![Peak memory and CPU speed-up versus demand entries. Speed-ups range from 0.97× to 161×.](documentation/resources/memory_analysis/scaling.png)

**Figure 1.** Each non-stall cycle contributes R + 2C entries on an R×C array. All axes are logarithmic. Points overlap. (a) Five baselines were skipped. The triangle marks a lower bound for GPT-2 on 32×32. The 16.6 GB peak includes swap. (b) Baseline CPU time divided by streaming CPU time. The 161× maximum used 4 kB SRAMs without traces.

Larger SRAMs still raise peak memory (Figure 2). The 512³ GEMM with 8 MB per SRAM in `CALC` mode showed a speed-up of **14× over the baseline**. A separate comparison gave **about 6× over release 3.1.0**, which predates the revised output bandwidth estimate.

![Streaming peak memory rises from 168 to 273 MB in CALC and from 173 to 336 MB in USER.](documentation/resources/memory_analysis/sensitivity.png)

**Figure 2.** Streaming peak memory for a weight-stationary 512³ GEMM on 32×32 without traces. `USER` fixes DRAM bandwidth at 10 words per cycle.

## Limits

- **Coverage.** Tests exclude sparsity, custom layouts, Ramulator, Accelergy and multi-core simulation. Sparsity and custom layouts can retain full-layer matrices.
- **Scripts.** Dense demands can be rebuilt and saved traces reloaded. Unsaved traces are lost. Direct `single_layer_sim` calls retain traces unless configured with `set_trace_output(path)` to write them or `set_trace_output(None)` to discard them.
- **Disk.** Writing traces still takes time. Disk usage is unchanged (20.5 GB for the #69 convolution). Accelergy writes temporary traces when saving is off. Interruptions can leave partial files.
- **Timing.** Runs used a virtual machine with four Intel Xeon cores at 2.1 GHz, 16 GB of memory, Python 3.13 and NumPy 2.5. Up to three simulations ran concurrently. Most measurements (252 of 394, including all long runs) used one run. Others used three-run medians. Avoid ranking speed-ups less than a factor of 1.5 apart.

[Measurements](documentation/resources/memory_analysis/memory_analysis_data.csv) include whole-process CPU time and peak resident memory. Memory uses 2²⁰ bytes per MB and 1,000 MB per GB. Trace sizes are decimal.
