# SCALE-Sim tests

CI runs these tests on every pull request (`.github/workflows/ci.yml`). The pull request
shows a **CI result** check that is green only if linting and every test passed. When it
is red, each failure says what went wrong (see [Reading a failure](#reading-a-failure)).

## Running the tests

```
pip install -e . -r requirements-dev.txt
pytest -n auto --dist loadgroup
```

That takes about 15 seconds on 4 cores. Plain `pytest` also works (one process, about
40 seconds). To run part of the suite: `pytest test/test_invariants.py`, or select by
name with `-k`, e.g. `pytest -k user_ws_gemm`.

## What is tested

| File | What it checks |
| --- | --- |
| `test_invariants.py` | General rules every run must satisfy, whatever the numbers: every report exists with the documented columns and one row per layer; 0 ≤ stall cycles ≤ total cycles ≤ total cycles including prefetch; utilization × cycles × PEs equals the workload's MAC count; percentages are in (0, 100]; CALC mode has no stalls; USER mode stays within the configured DRAM bandwidth; the reports agree with each other; SRAM traces agree with the access counts; trace cycles never go back; and the same input gives byte-identical output. |
| `test_golden.py` | Every report and trace of the golden cases, compared value by value with the files stored in their golden folders. |
| `test_cli.py` | `python -m scalesim.scale` runs and writes its reports. |
| `test_harness.py` | The comparison code itself: it must fail when outputs differ or are missing. |
| `test_read_buffer_stall_accounting.py` | Unit test for the read buffer's stall accounting. |

The simulator runs are listed in `sim_cases.py`:

- **Invariant cases** use tiny workloads from `test/data/` on an 8×4 array, so they cover
  partial folds and SRAM refills in a fraction of a second each. They include every
  dataflow (WS, IS, OS) × bandwidth mode (CALC, USER) × workload (conv, GEMM), plus
  sparsity, a custom memory layout and a TPU time model.
- **Golden cases** are the five long-standing CI cases (CALC/WS conv, USER WS/IS/OS GEMM,
  sparsity). Each golden folder holds its inputs (`config.cfg`, `topology.csv`) next to
  the expected outputs (`*_REPORT.csv` and `layer0/*_TRACE.csv`), so you can rerun or
  inspect any of them by hand.

How values are compared: whole numbers (cycles, counts, addresses) must match exactly;
fractions (utilization, bandwidth) must match within a relative 1e-9, which absorbs float
noise between Python and NumPy versions. Traces must match exactly.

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
Reported utilization does not match the workload's MAC count:
  layer 0 (conv_a): the report implies 261,750.7 MACs, the topology has 77,760
  layer 1 (conv_b): the report implies 12,906.4 MACs, the topology has 9,072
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

## When a change is meant to change the output

```
pytest test/test_golden.py --update-golden
```

rewrites only the golden files whose values changed and lists them at the end. Review
them with `git diff --stat`, commit them together with your change, and explain in the
pull request why the output changed. GitHub rejects files over 100 MB; the largest golden
file today is 68 MB.

## Known simulator bugs

`KNOWN_BUGS` in `test_invariants.py` lists bugs these rules found in the simulator and the
cases they affect. Those checks are reported as expected failures (`xfailed`), with the
bug's description. When a fix lands, the affected checks pass and the test fails with
"known bug no longer reproduces": remove the entry in the same pull request.

## Adding a case

Add a `SimCase` to `sim_cases.py`:

- to `INVARIANT_CASES` to run every rule on it, or
- to `GOLDEN_CASES`, with a new folder holding its `config.cfg` and `topology.csv`, then
  create the expected outputs with `pytest test/test_golden.py -k <case> --update-golden`.
