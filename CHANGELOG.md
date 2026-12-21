# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Fixes
- Every simulation crashed on NumPy 2.5 and later with "only 0-dimensional arrays can be
  converted to Python scalars".
- USER bandwidth mode: the IFMAP and FILTER DRAM interfaces ran at `IfmapSRAMBankBandwidth`
  and `FilterSRAMBankBandwidth` words per cycle instead of `Bandwidth`. All three operands
  now use `Bandwidth`; the SRAM bank bandwidths only describe on-chip SRAM lines for custom
  layouts. Results change for configs where these values differ.
- Custom layouts: every layer used the first row of the layout file. Each layer now uses
  its own row, and a layout file with fewer rows than the topology has layers is rejected.
  Results change for layers whose layout row differs from the first.

### Testing and CI
- Replaced the shell-script output diffs with a pytest suite (see test/README.md). Pull
  requests now fail when a check fails, and each failure says which value or trace row
  differs. The old scripts reported success even when the simulator crashed.
- New general correctness checks on every dataflow, bandwidth mode and workload type,
  plus sparsity, custom layout and the TPU time model.
- Golden outputs are compared value by value. They are maintained by the maintainers: CI
  rejects pull requests from forks that change them.

## [Released]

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
