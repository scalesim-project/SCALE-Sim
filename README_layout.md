# Layout Implementation in SCALE-Sim v3

## Overview
SCALE-Sim v3  models the memory system and layout organization of neural network accelerators. This document provides detailed information about the layout modeling features and implementation details.

## Key Components

The layout modeling system consists of two main components:

1. **Layout Modeling**: Supports various data organizations in the on-chip buffer
2. **Memory Latency Evaluation with Layout Consideration**: Evaluates actual bank conflicts under various bank organizations

## New Features

### On-Chip Buffer Bank Conflict Evaluation

The `[layout]` section configures the on-chip banks separately for the ifmap and filter buffers.

- `IfmapSRAMBankNum` / `FilterSRAMBankNum` set the number of banks
- `IfmapSRAMBankPort` / `FilterSRAMBankPort` set the number of ports per bank
- `IfmapSRAMBankBandwidth` / `FilterSRAMBankBandwidth` set the number of words in one SRAM line across all banks. This must be a multiple of the number of banks.

### Layout Modeling
- Supports per-layer layout specifications
- Each topology has its layout specification organized in a single CSV file passed with `-l`. The file has one row per layer, in the order of the topology file. Each layer now uses its own row. In 3.0.0 every layer used the first row.
- Controlled via:
  - `IfmapCustomLayout` and `FilterCustomLayout` (True/False)
  - True: Requires a layout to be specified
  - False: Evaluates bank conflict assuming precompiled order

## Layout Specification

In `USER` mode, a custom layout specifies three parameters for each tensor.

1. **Intraline Factor** gives the size of a tile in each dimension. One SRAM line holds one tile across all banks.
   ```
   ifmap_intraline_factor = [2, 2, 16]  # For dimensions X, Y, C
   ```

2. **Intraline Order** sets the order of words within a tile. Each word's column in the line determines its bank.
   ```
   ifmap_intraline_order = [0, 1, 2]  # Order: x->y->c
   ```

3. **Interline Order** sets the order of tiles and determines which line holds each tile.
   ```
   ifmap_interline_order = [1, 2, 0]  # Order: c->x->y
   ```

Each order gives the loop position of each dimension. The smallest value marks the outermost loop. For IFMAP height, width and channel, `1,2,0` means channel first, then height, then width. The layout file uses `4,5,3` for the same order across lines.

Each tile starts on a new line. If a tile is smaller than a line or extends past the edge of the tensor, unused positions stay empty. With sparsity, SCALE-Sim skips pruned weights when reading from DRAM and leaves their positions empty. It still reads all the words in each IFMAP line.

For example, a 4×4×8 IFMAP with factors `2,2,4`, intraline order `1,2,0` and interline order `4,5,3` occupies eight lines of 16 words each. The table shows four of them.

| Line | Rows | Columns | Channels |
|---|---|---|---|
| 0 | 0–1 | 0–1 | 0–3 |
| 1 | 0–1 | 2–3 | 0–3 |
| 2 | 2–3 | 0–1 | 0–3 |
| 4 | 0–1 | 0–1 | 4–7 |

Line 0 starts with the words of channel 0 at (row, column) positions (0, 0), (0, 1), (1, 0) and (1, 1). The same four positions follow for channels 1, 2 and 3 in turn.

### Layout file

The CSV file starts with a header line. Each row after the header contains the layer name followed by 20 values. The table numbers the values after the layer name.

| Values | Meaning |
|---|---|
| 1-6 | Intraline factors: IFMAP Height, IFMAP Width, Filter Height, Filter Width, Channel, Num Filter |
| 7-9 | IFMAP intraline order: Height, Width, Channel (values 0-2) |
| 10-12 | IFMAP interline order: Height, Width, Channel (values 3-5) |
| 13-16 | Filter intraline order: Num Filter, Channel, Filter Height, Filter Width (values 0-3) |
| 17-20 | Filter interline order: Num Filter, Channel, Filter Height, Filter Width (values 4-7) |

Here is the first layer of `layouts/conv_nets/alexnet.csv` with the optional trailing comma.

```csv
Conv1,4,224,1,1,1,96,1,2,0,4,5,3,3,0,1,2,7,4,5,6,
```

A row may end with or without a comma. In 3.0.0, a missing trailing comma caused SCALE-Sim to drop the last value. A custom layout run stops with an error if there are fewer rows than layers in the topology, if any row does not have exactly 20 values or if an order for an enabled operand does not assign each loop position exactly once.

- The product of the IFMAP intraline factors (Height x Width x Channel) must not exceed `IfmapSRAMBankBandwidth`.
- The product of the filter intraline factors (Num Filter x Channel x Filter Height x Filter Width) must equal `FilterSRAMBankBandwidth`.

See `layouts/conv_nets/` and `layouts/GEMM_mnk/` for example files.

## Memory System Architecture

### On-Chip Buffer Organization
- Organized in 2D structure
- Each horizontal row represents a single set containing the first row of all on-chip banks
- Total bandwidth across all banks equals the overall bandwidth
- Each bank has its own ports for fine-grained data access

### Buffer Components
1. **Active Buffer**: Holds data currently being used
2. **Prefetch Buffer**: Holds data to be used in the future
- Both buffers share the same memory space, each taking half of the total memory

## Simulation Flow

1. **Initialization**:
   - Parse input configurations
   - Initialize simulator and memory system
   - Set up layer parameters

2. **Prefetch Phase**:
   - Load prefetched ifmap and filter data into memory system
   - In `USER` mode, if an operand with a custom layout does not fit in the active buffer, fetch its lines in the order the array needs them
   - Create hashed buffer for efficient access
   - Handle data reformatting when matrix dimensions don't match buffer bandwidth

3. **Memory Request Serving**:
   - Process incoming memory requests
   - Handle bank conflicts and access patterns
   - Track stall cycles and latency

## Configuration Parameters

### Memory System Parameters
- `Bandwidth` in `[architecture_presets]` sets the DRAM bandwidth for every operand in data elements per cycle
- `active_buf_frac`: Percentage of total on-chip buffer allocated for active buffer
- `hit_latency`: Latency of accessing data from on-chip buffer
- `total_size_elems`: Total number of elements the on-chip buffer can hold

### Layout Parameters

The `[layout]` section is optional. Without it, SCALE-Sim uses no custom layout. Custom layouts are used in `USER` bandwidth mode (`InterfaceBandwidth: USER`).

- `IfmapCustomLayout`: Enable/disable custom ifmap layout
- `FilterCustomLayout`: Enable/disable custom filter layout
- `IfmapSRAMBankNum` / `FilterSRAMBankNum` set the number of banks
- `IfmapSRAMBankPort` / `FilterSRAMBankPort` set the number of ports per bank
- `IfmapSRAMBankBandwidth` / `FilterSRAMBankBandwidth` set the number of words in one SRAM line across all banks. This must be a multiple of the number of banks.

## Usage Example

```bash
python3 ./scalesim/scale.py -c configs/rebuttal_test_ws.cfg -l layouts/conv_nets/alexnet_part.csv -t topologies/conv_nets/alexnet_part.csv -p ./ >> log
```

## Limitations

1. Single-layer simulation only (no inter-layer fusion or pipelining)
2. No consideration of layout reorganization between layers
3. All tensors (ifmap, filter, ofmap) use the same bandwidth
4. Currently only models on-chip buffer reading without writing
5. Only input layouts are specified, not output layouts

## Future Work

1. Implement inter-layer layout reordering evaluation
2. Support different bandwidths for different tensors
3. Add output layout specification
4. Implement write operation modeling
5. Support more flexible bank organization configurations
