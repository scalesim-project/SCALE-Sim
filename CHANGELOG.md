# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [Released]

## [3.2.0] - 2026-12-28

### Features

- Simulate a PyTorch model in one command with `python3 -m scalesim.scale --pytorch <model>`, or write just the topology file with `python3 -m scalesim.torch_to_topo <model>`. PyTorch is optional (see [requirements-torch.txt](requirements-torch.txt)). @farabimahmud requested this feature in #64. It builds on #131 by @Suyash20012000.
- Simulate up to N layers in parallel with `-j N` or `--jobs N`. Use `-j 0` for all CPU cores. The default is still one layer at a time. @V-Run-P requested this feature in #101.
- Simulate depth-wise convolutions in Krittika with the new `DP_conv` layer type. SCALE-Sim also recognizes depth-wise convolutions in StableHLO (`.mlir`) models.

### Changes

- SCALE-Sim now writes only the reports by default. Scripts that read SRAM or DRAM traces must enable trace saving with `-s Y` on the command line or `save_disk_space=False` in Python.
- GEMM is now the default topology format. SCALE-Sim reads a file as convolutions if any row has more than 6 values. Neither format requires `-i`. Use `-i gemm` or `-i conv` to override detection. Without `-t`, SCALE-Sim simulates the single GEMM layer in `topologies/GEMM_mnk/test_mnk_input.csv`.
- The single-core simulator now treats a depth-wise convolution as one layer (#9, reported by @AnandS09). Each report has one row per depth-wise layer instead of one per channel. Update scripts that expect a row for each channel. With traces enabled, each depth-wise layer has one trace folder.

### Fixes

- In `CALC` mode, `Avg OFMAP DRAM BW` now estimates the bandwidth each layer needs to run without stalls (#107, reported by @Oliverwang11). Previously, every layer used one array row per cycle. In `ws` and `is`, OFMAP writes including partial sums can fill the active half of the OFMAP SRAM. Transfers started at the estimated bandwidth can then finish long after the array, increasing `DRAM OFMAP Stop Cycle` and `Total Cycles (incl. prefetch)`. `Total Cycles` stays unchanged. `DRAM OFMAP Writes` now excludes padding. This fix leaves `USER` mode unchanged.
- `load_layer_params_from_list` no longer drops the first value (the IFMAP height) when you pass a layer as a list of values (#40, reported by @AnandS09).
- Large layers such as the convolution in #69 no longer run out of memory. SCALE-Sim writes traces as each layer runs and frees its matrices and buffers when it finishes (#69, reported by @Angiemaster, and #53, reported by @cawayee). In the [benchmark](README_memory_analysis.md), peak memory and CPU time each fell by a factor of 4.0 (geometric means). Reports and traces are unchanged. The `double_buffered_scratchpad` attributes `ifmap_trace_matrix`, `filter_trace_matrix` and `ofmap_trace_matrix` have been removed. Use `get_ifmap_sram_trace_matrix()`, `get_filter_sram_trace_matrix()` and `get_ofmap_sram_trace_matrix()`, respectively.
- Corrected the 13 depth-wise layers in each of the three MobileNet files in `topologies/conv_nets/`. All three now use `DP`. Previously, `mobilenet.csv` listed these layers as ordinary convolutions, and `mobilnet_paper.csv` and `mobilnet_4k.csv` listed them with one channel. Restored a missing trailing comma so SCALE-Sim can read `mobilnet_4k.csv`.
- The StableHLO converter now reads strides and dimension positions from the file, correcting stride detection for padded convolutions and channels-last (NHWC) output sizes. It also handles grouped convolutions and previously skipped 1-D convolutions.
- Krittika no longer stops when a layer has fewer filters than array columns or when there are more parts than filters or input rows. It excludes idle cores from the averages and from `Cores Used`.
- **Rerun your `USER` mode simulations.** The read buffers now prefetch IFMAP and filter data in the order the array uses it. Releases 2.0.2, 3.0.0 and 3.1.0 could incur extra stalls and DRAM reads, as @DongEon98 described in #130. For ResNet-18 with `configs/scale.cfg` in `USER` mode at bandwidth 20, stall cycles fell from 263,194,077 to 475,603 and total cycles from 265,713,913 to 2,995,439. This fix leaves `CALC` mode and cycles without stalls unchanged.
- When the stride does not fit the input evenly, SCALE-Sim no longer counts IFMAP SRAM reads outside the input. Only `SRAM IFMAP Reads` and `Avg IFMAP SRAM BW` change, in both bandwidth modes and in the multi-core simulator.
- The multi-core simulator now estimates cycles without stalls correctly. `AUTO` uses this estimate to select a partition and dataflow. `CONST_DF` uses it to select a partition for a fixed dataflow. In `USER` mode, stalls can make another choice faster.
- The PyTorch converter now handles `scaled_dot_product_attention` with `enable_gqa=True` and writes one pair of matrix multiplication rows per query head.
- In `USER` mode, read buffers now fetch only the words that enter the buffer on each refill. Previously, a larger SRAM could cause more DRAM reads (#26, reported by @datMaffin). Refills no longer skip words or count empty entries, and reported DRAM reads match the trace. In `os`, the buffer fetches only missing filter words when folds reuse data.
- In `USER` mode, read buffers now fetch custom layout lines in the order the array uses them. Runs with a custom IFMAP layout now finish when `IfmapOffset` is nonzero.
- **Rerun your simulations with custom layouts.** In 3.0.0 and 3.1.0, SCALE-Sim placed words in the wrong SRAM lines and columns, so it miscounted bank conflicts and stall cycles. Each tile now has its own line, and the layout file determines each word's column. The buffer now counts only whole lines that fit in each half of the SRAM. It used to count a partial line as a full one. The run stops if half the SRAM cannot hold one line. Custom filter layouts now skip pruned weights when reading from DRAM. Corrected the swapped layouts in `layouts/GEMM_mnk/vit_s_downscale_KM_NK.csv` and `layouts/GEMM_mnk/vit_s_downscale_MK_KN.csv` (#183).
- With `FilterOffset = 0`, sparse layers now keep the filter weight at address 0. Previously, filter compression could drop the first weight of each channel in a depth-wise layer or cause small layers to stop with an error. This affected both row-wise and layer-wise sparsity in `USER` and `CALC` modes, with or without a custom layout (#184).

## [3.1.0] - 2026-12-21

### Features

- The multi-core simulator, Krittika, is now in [multi-core/](multi-core/). Installing SCALE-Sim also installs the `krittika` package. Run it with `python3 -m krittika`. Matmul cores run convolution and GEMM layers, and vector cores run `relu`, `tanh`, `batch_norm` and `softmax`. Each run writes `TIME_REPORT.csv` using the TPU latency models (TPUv4 by default). @nuaaceieyty requested activation support (#150), and @shimingyu1026 requested the multi-core documentation and the Ramulator note (#156).
- The Accelergy flow for energy and power estimation, previously available only on the `isca-tutorial` branch, is now in [rundir-accelergy/](rundir-accelergy/). See [README_accelergy.md](README_accelergy.md).
- SCALE-Sim accepts StableHLO (`.mlir`) input and supports TPU latency models through `TimeLinearModel` (`TPUv4` or `TPUv6e`), per-operator latency models and bypass (analytical) mode.
- The TPU operator latency models are stored as NumPy files. Using them no longer requires scikit-learn or depends on its version.
- [README_layout.md](README_layout.md) and [README_accelergy.md](README_accelergy.md) are now in the repository (#164, reported by @singyaowu).

### Fixes

- Fixed a crash in every simulation on NumPy 2.5 and later with the message "only 0-dimensional arrays can be converted to Python scalars" (#160, reported by @tradlad; fixes proposed by @athebolt in #161 and @austinkimchi in #162).
- Fixed the read buffer's prefetch cursor, which could advance incorrectly and corrupt the fetch matrix (#111 reported by @xuanway, #82 reported by @Mo-guan and @ExcitingYi, fixed by @xoaryaa in #172).
- The output-stationary dataflow no longer counts OFMAP SRAM writes twice (#166, reported by @hxyyy1). This fix changes only `SRAM OFMAP Writes` and `Avg OFMAP SRAM BW`.
- The final OFMAP drain now waits for the previous drain to finish, so cycles in `OFMAP_DRAM_TRACE.csv` no longer go backwards (#158, reported by @chihyu-box). This changes `Total Cycles (incl. prefetch)` and the OFMAP DRAM columns. `Total Cycles` and `Stall Cycles` are unaffected by this fix.
- `Total Cycles` now reports the number of cycles in the layer. In 3.0.0 it reported the index of the last cycle, so every layer now reports one cycle more (#125, reported by @KelvinYang0320).
- `ScalesimReport.load_detail_report_data()` now stores the detail report in the correct attribute (#145, reported by @codingMMax). Also fixed `scalesim.get_total_cycles()`.
- Fixed reads with a Ramulator latency trace on current NumPy (#171, reported by @saahm).
- `python3 scalesim/scale.py` now runs from an uninstalled checkout without the "No module named 'scalesim'" error. `make` now installs SCALE-Sim (#170, reported by @saahm) and no longer deletes the Accelergy input files.
- In `USER` bandwidth mode, the IFMAP and FILTER DRAM interfaces used `IfmapSRAMBankBandwidth` and `FilterSRAMBankBandwidth` words per cycle, respectively. All three operands now use `Bandwidth` for DRAM. Results change for configurations where these values differ.
- Each layer now uses its own row of the custom layout file. Previously every layer used the first row. Results change for layers whose row differs from the first.
- Layout files now keep the last value of a row without a trailing comma, as in `layouts/conv_nets/alexnet.csv`. The `[layout]` section is optional, so `configs/eyeriss.cfg` loads again.
- The Ramulator patch now builds with GCC 13.
- Layer trace folders are now created with `os.makedirs`, so output paths that contain spaces work on Windows (fixed by @austinkimchi in #163).

### Testing and CI

- A [pytest suite](test/README.md) replaces the shell scripts that compared outputs and could report success even when the simulator crashed. A failed check now fails the pull request and identifies the differing value or trace row.
- General correctness checks cover every dataflow, bandwidth mode and workload type, as well as sparsity, custom layouts and the TPU time model.
- Separate CI jobs test the Ramulator flow, the Accelergy flow and StableHLO input end to end. The main test job also runs the multi-core simulator.
- Tests compare golden outputs value by value. The maintainers update the golden files. CI rejects pull requests from forks that change them.


## [3.0.0] - 2025-08-13

### Features
- Bug fixes
- Faster compute/memory simulation
- Sparsity Support: Layer-wise and row-wise sparsity support for efficient neural network execution
- Ramulator Integration: Detailed memory model integration for evaluating DRAM performance
- Accelergy Integration: Energy and power estimation capabilities
- Layout Support: Advanced memory layout configurations
- Multi-core Support: Support for multi-core simulations


## [2.0.2] - 2024-02-07

### Features
- Bug fixes
- Faster compute simulation
- Solved a memory leak issue
  
## [2.0.1] - 2021-04-16

### Features
- Modular codebase
- Python package
