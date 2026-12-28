# SCALE-Sim tests

On every pull request, the CI workflow (`.github/workflows/ci.yml`) runs
**Lint**, **Tests** (Python 3.11 and 3.14), **TPU latency (StableHLO)**, **PyTorch input**,
**Ramulator flow**, **Accelergy flow**, **Golden files** and **CI result**. The **CI result**
check on the pull request is green only if every other job passed. When it is red, each
failure says what went wrong (see [Reading a failure](#reading-a-failure)).

## Running the tests

```
pip install -e . -r requirements-dev.txt
pytest -n auto --dist loadgroup
```

With PyTorch installed, the 979 tests take about 85 seconds on 4 cores with
`pytest -n auto --dist loadgroup`.
Plain `pytest` also works (one process). To run part of the suite, use
`pytest test/test_invariants.py`, or select by name with `-k`, e.g. `pytest -k user_ws_gemm`.

## What is tested

| File | What it checks |
| --- | --- |
| `test_invariants.py` | General rules every run must satisfy, whatever the numbers (listed below). |
| `test_golden.py` | Every report and trace of the golden cases, compared value by value with the files stored in their golden folders. |
| `test_cli.py` | `python -m scalesim.scale` runs and writes its reports, uses the default topology when `-t` is omitted, and saves traces only with `-s Y`. |
| `test_harness.py` | The comparison code itself: it must fail when outputs differ or are missing. |
| `test_read_buffer_stall_accounting.py` | Unit test for the read buffer's stall accounting. |
| `test_utilities.py` | The report loader, `get_total_cycles()`, whether every file in `configs/` loads, input type detection and the Python defaults. |
| `test_ofmap_bandwidth.py` | The OFMAP DRAM bandwidth estimate in `CALC` mode. |
| `test_prefetch_order.py` | Checks that operands are fetched in the order the array uses them, small SRAMs do not fetch data more often than it is used, and sufficient bandwidth prevents stalls. |
| `test_buffer_model.py` | Compares `USER` mode stall cycles with an independent double-buffer model. The difference must be at most 2% of total cycles. |
| `test_layout_model.py` | Compares custom layout stall cycles with an independent model, with and without refills. Counts must match exactly. Also checks DRAM reads for operands that fit in the active buffer and errors for invalid layouts. |
| `test_sparsity.py` | Derives the expected filter weights from the sparsity pattern and compares their addresses with the SRAM and DRAM traces. Checks that changing `FilterOffset` leaves access counts and cycles unchanged. |
| `test_memory_use.py` | Checks window-independent outputs, trace writes during simulation, stable memory as cycle counts grow in the tested cases, and matrix release after each layer. |
| `test_parallel_layers.py` | Compares reports, traces, printed text and `REPEAT_CYCLE.csv` with 1 and 3 jobs, checks `-j` values and verifies that errors and killed processes stop the run. |
| `test_depthwise.py` | Compares cycles, utilization, access counts, every SRAM trace row and `USER` mode DRAM reads with a channel simulated alone. Also checks the TPU time model and the three MobileNet files. |
| `test_ramulator_trace.py` | Reads with a Ramulator latency trace. |
| `test_tpu_latency.py` | Bypass mode, StableHLO input and the operator latency models. |
| `test_torch_to_topo.py` | Topology rows, output sizes and MAC counts for PyTorch models, including function calls and attention. |
| `test_multicore.py` | The multi-core simulator. |
| `test_feature_flows.py` | The Ramulator and Accelergy flows end to end. |

The general rules in `test_invariants.py`:

- every report exists with the documented columns and one row per layer;
- 0 ≤ stall cycles ≤ total cycles ≤ total cycles including prefetch;
- utilization × cycles × PEs equals the workload's MAC count;
- percentages are in (0, 100];
- CALC mode has no stalls;
- in USER mode, no operand moves more than `Bandwidth` words per cycle to or from DRAM;
- in USER mode, each word is read from DRAM before the array uses it, and the reported DRAM reads match the trace;
- without a custom layout, the `[layout]` SRAM bank settings change nothing;
- the reports agree with each other, and SRAM traces agree with the access counts;
- the OFMAP words written to SRAM are the words written to DRAM;
- trace cycles never go back;
- each layer gives the same results when simulated alone (with a custom layout: with its
  own row of the layout file);
- the same input gives byte-identical output;
- `Total Cycles` equals the cycle of the last OFMAP SRAM write plus one;
- a layout row gives the same result with or without a comma at the end.

The simulator runs are listed in `sim_cases.py`:

- **Invariant cases** use tiny workloads from `test/data/` on an 8×4 array, so they cover
  partial folds and SRAM refills in a fraction of a second each. They include every
  dataflow (WS, IS, OS) × bandwidth mode (CALC, USER) × workload (conv, GEMM, depth-wise conv), plus
  sparsity, custom ifmap and filter layouts that differ per layer, and a TPU time model.
  Custom layout cases also include operands larger than their SRAMs.
- **Golden cases** are the five long-standing CI cases (CALC/WS conv, USER WS/IS/OS GEMM,
  sparsity). Each golden folder holds its inputs (`config.cfg`, `topology.csv`) next to
  the expected outputs (`*_REPORT.csv` and `layer0/*_TRACE.csv`), so you can rerun or
  inspect any of them by hand. Add `-s Y` when rerunning a case to save its traces.

How values are compared: whole numbers (cycles, counts, addresses) must match exactly;
fractions (utilization, bandwidth) must match within a relative 1e-9, which absorbs float
noise between Python and NumPy versions. Traces must match exactly.

## Optional features

Some tests need tools outside `requirements.txt`.

- StableHLO input (`tpu`) needs `jax` and `jaxlib` from [requirements-tpu.txt](../requirements-tpu.txt).
- PyTorch input (`torch`) needs `torch`. Tests that load models by name also need `torchvision`.
  Both are listed in [requirements-torch.txt](../requirements-torch.txt).
- The Ramulator flow (`ramulator`) needs a [built copy of Ramulator](../README_ramulator.md).
- The Accelergy flow (`accelergy`) needs [`accelergy` with the Aladdin plug-in](../README_accelergy.md).

If a tool is missing, the test is skipped. The environment variable
`SCALESIM_REQUIRED_FEATURES` takes a comma-separated list of features (`tpu`,
`torch`, `ramulator`, `accelergy`). For a listed feature, a missing tool fails the test.
The CI feature jobs each set this variable for the feature they test.

## Reading a failure

Each failure names the case, the file or rule, and the values. A report difference:

```
COMPUTE_REPORT.csv differs from the golden copy in test/general/golden_trace_user_is/
  1 value(s) differ:
    layer  column                         golden     new  change
    0      Total Cycles (incl. prefetch)   29815   29814  -1 (-0.00335%)
```

A trace difference shows the first row that differs, with its cycle:

```
layer0/IFMAP_SRAM_TRACE.csv differs from the golden copy in test/general/golden_trace_user_ws/
  first difference at row 1,354 (line 1,355 of the file), in column(s) 0 (only the cycle: same addresses, serviced at a different cycle)
    golden: cycle 5199 | columns 1-8: -1, -1, -1, -1, -1, -1, -1, -1, ...
    new:    cycle 3277 | columns 1-8: -1, -1, -1, -1, -1, -1, -1, -1, ...
    9,843 of the 11,200 rows present in both files differ
```

A broken rule names the layer and the numbers that break it:

```
DRAM reads exceed the configured Bandwidth:
  layer0/IFMAP_DRAM_TRACE.csv: 16 words in cycle -32, but Bandwidth is 4 (2,432 cycles over the limit)
```

A simulator crash fails every check of that case with the traceback and the last lines
the simulator printed.

In CI the same messages appear as annotations on the pull request and in a table on the
run's summary page, and the inputs and outputs of failing cases are attached to the run as
the `failed-outputs-python-<version>` artifact.

## Debugging a failure locally

```
pytest test/test_golden.py -k user_ws_gemm --keep-outputs sim-outputs
```

copies each failing case into `sim-outputs/<case>/`: the config it ran with
(`config.cfg`) and its outputs (`outputs/<case>/`), ready to compare with the golden
folder.

## Golden files belong to the maintainers

The golden folders (`test/**/golden_trace*/`) are the reference every change is judged
against, so a pull request does not change them, and does not use `--update-golden` to
make a failing check pass. CI enforces this: the **Golden files** check fails for any pull
request from a fork that touches a golden folder.

If your change is meant to change the simulator's output, leave the golden files alone
and explain in the pull request why the output changes. The failing golden checks show
the maintainers exactly what changed; they review it and update the golden files
themselves.

## For maintainers

**Accepting an output change.** Work on a branch inside this repository, not a fork (for
an outside contribution, push the contributor's commits to such a branch first). Then run

```
pytest test/test_golden.py --update-golden
```

It rewrites only the golden files whose values changed and lists them at the end. Review
them with `git diff --stat`, commit them with the reason for the change, and open the pull
request from that branch. The **Golden files** check passes for branches in this
repository and adds a notice listing the changed files for the reviewer. GitHub rejects
files over 100 MB; the largest golden file today is 68 MB.

**Re-testing open pull requests when the tests change.** CI tests a pull request merged
with `main` as `main` was when the run started. When tests or golden files on `main`
change, the earlier results of open pull requests are out of date: update each one with
`main` (the **Update branch** button on the pull request) so CI runs again against the
new tests. To enforce this, make **CI result** a required status check on `main` with
**Require branches to be up to date before merging** turned on; a pull request then
cannot be merged until it has passed against the latest `main`.

## Known simulator bugs

`KNOWN_BUGS` in `test_invariants.py` lists bugs these rules found in the simulator and the
cases they affect. Those checks are reported as expected failures (`xfailed`), with the
bug's description. When a fix lands, the affected checks pass and the test fails with
"known bug no longer reproduces": remove the entry in the same pull request.

No bugs are listed at present. The double count of OFMAP SRAM writes in the OS dataflow
(#166, reported by @hxyyy1) and the overlapping OFMAP drains (#158, reported by
@chihyu-box) are both fixed.

## Adding a case

Add a `SimCase` to `sim_cases.py`:

- to `INVARIANT_CASES` to run every rule on it, or
- (maintainers) to `GOLDEN_CASES`, with a new folder named `golden_trace_<something>`
  holding its `config.cfg` and `topology.csv`; create the expected outputs with
  `pytest test/test_golden.py -k <case> --update-golden`.
