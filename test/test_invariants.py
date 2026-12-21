"""
General correctness rules that every SCALE-Sim run must satisfy, whatever the numbers.

Each rule is checked on every case in sim_cases.INVARIANT_CASES (all dataflows, both
bandwidth modes, conv and GEMM workloads, sparsity, custom layout, time model). A
failure names the rule, the case, the layer and the values that break the rule.
"""

import math

import numpy as np
import pytest

import sim_harness as harness
from sim_cases import INVARIANT_CASES

CALC_CASES = [c for c in INVARIANT_CASES if c.bandwidth_mode == "CALC"]
USER_CASES = [c for c in INVARIANT_CASES if c.bandwidth_mode == "USER"]
DENSE_CASES = [c for c in INVARIANT_CASES if not c.sparse]

# The report formats users and scripts rely on. A change here is a format change.
DENSE_BANDWIDTH_COLUMNS = [
    "LayerID", "Avg IFMAP SRAM BW", "Avg FILTER SRAM BW", "Avg OFMAP SRAM BW",
    "Avg IFMAP DRAM BW", "Avg FILTER DRAM BW", "Avg OFMAP DRAM BW"]
EXPECTED_COLUMNS = {
    "COMPUTE_REPORT.csv": [
        "LayerID", "Total Cycles (incl. prefetch)", "Total Cycles", "Stall Cycles",
        "Overall Util %", "Mapping Efficiency %", "Compute Util %"],
    "BANDWIDTH_REPORT.csv": DENSE_BANDWIDTH_COLUMNS,
    "DETAILED_ACCESS_REPORT.csv": ["LayerID"] + [
        f"{mem} {operand} {what}"
        for mem in ("SRAM", "DRAM")
        for operand, access in (("IFMAP", "Reads"), ("Filter", "Reads"), ("OFMAP", "Writes"))
        for what in ("Start Cycle", "Stop Cycle", access)],
    "TIME_REPORT.csv": ["LayerID", "Time (us)"],
    "SPARSE_REPORT.csv": [
        "LayerID", "Sparsity Representation", "Original Filter Storage",
        "New Storage (Filter+Metadata)", "Filter Metadata Storage",
        "Avg FILTER Metadata SRAM BW"],
}
SPARSE_BANDWIDTH_COLUMNS = (DENSE_BANDWIDTH_COLUMNS[:3] + ["Avg FILTER Metadata SRAM BW"]
                            + DENSE_BANDWIDTH_COLUMNS[3:])
TRACE_NAMES = [f"{operand}_{mem}_TRACE.csv"
               for operand in ("IFMAP", "FILTER", "OFMAP") for mem in ("SRAM", "DRAM")]


# ---- Known simulator bugs --------------------------------------------------------------
# Bugs these rules found in the simulator. For the cases listed, that check is reported as
# an expected failure (xfail) naming the bug; every other case must pass it. When a fix
# lands, the check starts passing and the test fails with "known bug no longer reproduces":
# remove the entry in the same change (and update the golden outputs it affects).
OS_OFMAP_WRITES_COUNTED_TWICE = (
    "Known simulator bug: in the OS dataflow, create_ofmap_demand_mat() in "
    "scalesim/compute/systolic_compute_os.py adds (array rows + array cols) to ofmap_writes for "
    "every fold on top of the real count, so SRAM OFMAP Writes and Avg OFMAP SRAM BW are too high.")
FINAL_OFMAP_DRAIN_OVERLAPS = (
    "Known simulator bug: empty_all_buffers() in scalesim/memory/write_buffer.py starts the "
    "final OFMAP drain at the last SRAM write cycle instead of after the previous drain ends, "
    "so the OFMAP DRAM trace goes back in time and Avg OFMAP DRAM BW can exceed the bandwidth.")
KNOWN_BUGS = {
    "ofmap_sram_trace_count": dict.fromkeys(
        ["os-CALC-conv", "os-CALC-gemm", "os-USER-conv", "os-USER-gemm", "layout-os-USER-conv"],
        OS_OFMAP_WRITES_COUNTED_TWICE),
    "ofmap_dram_trace_order": dict.fromkeys(
        ["ws-CALC-conv", "ws-CALC-gemm", "ws-USER-conv", "is-CALC-conv", "is-USER-conv",
         "tpuv5e-ws-CALC-conv"],
        FINAL_OFMAP_DRAIN_OVERLAPS),
    "ofmap_dram_bandwidth": dict.fromkeys(
        ["ws-USER-conv", "is-USER-conv"], FINAL_OFMAP_DRAIN_OVERLAPS),
}


def _ids(cases):
    return [case.name for case in cases]


@pytest.fixture
def result(case, simulate):
    return simulate(case)


def _listing(what, problems):
    listed = "\n".join(f"  {p}" for p in problems[:harness.MAX_LISTED])
    more = len(problems) - harness.MAX_LISTED
    if more > 0:
        listed += f"\n  ... and {more} more"
    return f"{what}:\n{listed}"


def check(problems, what, case=None, known_bug=None):
    """Fail with every problem listed, or pass if there are none.

    With known_bug set and the case listed under it in KNOWN_BUGS, the problems are an
    expected failure instead, and their absence is an error (the bug was fixed).
    """
    reason = KNOWN_BUGS.get(known_bug, {}).get(case.name) if known_bug and case else None
    if reason:
        if problems:
            pytest.xfail(f"{reason}\n{_listing(what, problems)}")
        pytest.fail(f"Known bug no longer reproduces for case '{case.name}': remove it from "
                    f"KNOWN_BUGS['{known_bug}'] in test/test_invariants.py.\n{reason}",
                    pytrace=False)
    if problems:
        pytest.fail(_listing(what, problems), pytrace=False)


def close(a, b, rel_tol=1e-9):
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=1e-9)


def per_layer(result):
    """COMPUTE, BANDWIDTH and DETAILED_ACCESS rows of each layer, merged into one dict."""
    merged = []
    reports = [result.records(name) for name in
               ("COMPUTE_REPORT.csv", "BANDWIDTH_REPORT.csv", "DETAILED_ACCESS_REPORT.csv")]
    for rows in zip(*reports):
        row = {}
        for part in rows:
            row.update(part)
        merged.append(row)
    return merged


# ---- 1. Complete output ---------------------------------------------------------------

@pytest.mark.parametrize("case", INVARIANT_CASES, ids=_ids(INVARIANT_CASES))
def test_reports_are_complete(case, result):
    """Every report exists with the documented columns, one finite row per layer."""
    num_layers = len(harness.topology_layers(case))
    problems = []
    for name in harness.expected_reports(case):
        report = result.report(name)
        expected = EXPECTED_COLUMNS[name]
        if name == "BANDWIDTH_REPORT.csv" and case.sparse:
            expected = SPARSE_BANDWIDTH_COLUMNS
        if report.header != expected:
            problems.append(f"{name}: columns are {report.header}, expected {expected}")
            continue
        if len(report.rows) != num_layers:
            problems.append(f"{name}: {len(report.rows)} rows, but the topology has "
                            f"{num_layers} layers")
        for index, row in enumerate(report.records()):
            if row["LayerID"] != index:
                problems.append(f"{name}: row {index} has LayerID {row['LayerID']}")
            for column, value in row.items():
                if value == "" or (isinstance(value, float) and not math.isfinite(value)):
                    problems.append(f"{name}: layer {index} '{column}' is {value!r}")
    found_layers = [p.name for p in result.layer_dirs()]
    expected_layers = [f"layer{i}" for i in range(num_layers)]
    if found_layers != expected_layers:
        problems.append(f"trace folders are {found_layers}, expected {expected_layers}")
    for folder in result.layer_dirs():
        missing = [t for t in TRACE_NAMES if not (folder / t).is_file()]
        if missing:
            problems.append(f"{folder.name} is missing traces: {', '.join(missing)}")
    check(problems, "Output is incomplete or malformed")


# ---- 2. Cycle accounting --------------------------------------------------------------

@pytest.mark.parametrize("case", INVARIANT_CASES, ids=_ids(INVARIANT_CASES))
def test_cycle_accounting(case, result):  # pylint: disable=unused-argument
    """0 <= Stall Cycles <= Total Cycles <= Total Cycles (incl. prefetch)."""
    problems = []
    for row in result.records("COMPUTE_REPORT.csv"):
        layer, total = row["LayerID"], row["Total Cycles"]
        stall, with_prefetch = row["Stall Cycles"], row["Total Cycles (incl. prefetch)"]
        if total <= 0:
            problems.append(f"layer {layer}: Total Cycles is {total}, expected > 0")
        if not 0 <= stall <= total:
            problems.append(f"layer {layer}: Stall Cycles {stall} is outside "
                            f"[0, Total Cycles = {total}]")
        if with_prefetch < total:
            problems.append(f"layer {layer}: Total Cycles (incl. prefetch) {with_prefetch} "
                            f"is less than Total Cycles {total}")
    check(problems, "Cycle counts are inconsistent")


# ---- 3. MAC count ---------------------------------------------------------------------

@pytest.mark.parametrize("case", DENSE_CASES, ids=_ids(DENSE_CASES))
def test_mac_count_matches_topology(case, result):
    """Overall Util % x Total Cycles x PEs / 100 equals the layer's MACs from the topology."""
    rows, cols = case.array_dims
    layers = harness.topology_layers(case)
    problems = []
    for layer, row in zip(layers, result.records("COMPUTE_REPORT.csv")):
        implied = row["Overall Util %"] * row["Total Cycles"] * rows * cols / 100
        if not close(implied, layer.macs):
            problems.append(f"layer {row['LayerID']} ({layer.name}): the report implies "
                            f"{implied:,.1f} MACs, the topology has {layer.macs:,}")
    check(problems, "Reported utilization does not match the workload's MAC count")


# ---- 4. Percentages -------------------------------------------------------------------

@pytest.mark.parametrize("case", INVARIANT_CASES, ids=_ids(INVARIANT_CASES))
def test_percentages_in_range(case, result):  # pylint: disable=unused-argument
    """Utilization, mapping efficiency and compute utilization are in (0, 100]."""
    problems = []
    for row in result.records("COMPUTE_REPORT.csv"):
        for column in ("Overall Util %", "Mapping Efficiency %", "Compute Util %"):
            value = row[column]
            if not 0 < value <= 100 + 1e-9:
                problems.append(f"layer {row['LayerID']}: {column} is {value}, "
                                f"expected in (0, 100]")
    check(problems, "Percentages out of range")


# ---- 5. Bandwidth modes ---------------------------------------------------------------

@pytest.mark.parametrize("case", CALC_CASES, ids=_ids(CALC_CASES))
def test_calc_mode_has_no_stall_cycles(case, result):  # pylint: disable=unused-argument
    """CALC mode computes the bandwidth needed for stall-free execution."""
    problems = [f"layer {row['LayerID']}: {row['Stall Cycles']} stall cycles"
                for row in result.records("COMPUTE_REPORT.csv") if row["Stall Cycles"] != 0]
    check(problems, "CALC (estimate bandwidth) mode reported stalls")


@pytest.mark.parametrize("case", USER_CASES, ids=_ids(USER_CASES))
def test_user_mode_respects_dram_bandwidth(case, result):
    """No operand's average DRAM bandwidth exceeds the bandwidth it was given.

    In USER mode the simulator takes the IFMAP and FILTER DRAM bandwidths from the
    [layout] IfmapSRAMBankBandwidth / FilterSRAMBankBandwidth settings and the OFMAP one
    from the first [architecture_presets] Bandwidth value (scalesim/single_layer_sim.py).
    """
    limits = {
        "Avg IFMAP DRAM BW": float(case.setting("layout", "IfmapSRAMBankBandwidth")),
        "Avg FILTER DRAM BW": float(case.setting("layout", "FilterSRAMBankBandwidth")),
        "Avg OFMAP DRAM BW": float(case.setting("architecture_presets", "Bandwidth")
                                   .split(",")[0]),
    }
    problems = {column: [] for column in limits}
    for row in result.records("BANDWIDTH_REPORT.csv"):
        for column, limit in limits.items():
            if row[column] > limit * (1 + 1e-9):
                problems[column].append(f"layer {row['LayerID']}: {column} is "
                                        f"{row[column]:.6g} words/cycle, above the configured "
                                        f"{limit:g}")
    check(problems["Avg IFMAP DRAM BW"] + problems["Avg FILTER DRAM BW"],
          "DRAM read bandwidth above the configured limit")
    check(problems["Avg OFMAP DRAM BW"], "DRAM write bandwidth above the configured limit",
          case, known_bug="ofmap_dram_bandwidth")


# ---- 6. Reports agree with each other -------------------------------------------------

@pytest.mark.parametrize("case", INVARIANT_CASES, ids=_ids(INVARIANT_CASES))
def test_reports_agree_with_each_other(case, result):
    """Derived columns match the counts and cycles they are computed from."""
    problems = []

    def expect(layer, column, reported, expected):
        if not close(reported, expected):
            problems.append(f"layer {layer}: {column} is {reported!r}, but the other "
                            f"reports give {expected!r}")

    times = result.records("TIME_REPORT.csv")
    sparse_rows = result.records("SPARSE_REPORT.csv") if case.sparse else None
    for index, row in enumerate(per_layer(result)):
        layer, total = row["LayerID"], row["Total Cycles"]
        for operand, sram_col in (("IFMAP", "SRAM IFMAP Reads"), ("FILTER", "SRAM Filter Reads"),
                                  ("OFMAP", "SRAM OFMAP Writes")):
            expect(layer, f"Avg {operand} SRAM BW", row[f"Avg {operand} SRAM BW"],
                   row[sram_col] / total)
        for operand, name, access in (("IFMAP", "IFMAP", "Reads"), ("FILTER", "Filter", "Reads"),
                                      ("OFMAP", "OFMAP", "Writes")):
            start, stop = row[f"DRAM {name} Start Cycle"], row[f"DRAM {name} Stop Cycle"]
            expect(layer, f"Avg {operand} DRAM BW", row[f"Avg {operand} DRAM BW"],
                   row[f"DRAM {name} {access}"] / (stop - start + 1))
        earliest_dram = min(row["DRAM IFMAP Start Cycle"], row["DRAM Filter Start Cycle"])
        expect(layer, "Total Cycles (incl. prefetch)", row["Total Cycles (incl. prefetch)"],
               row["DRAM OFMAP Stop Cycle"] - earliest_dram)
        time_us = times[index]["Time (us)"]
        if case.time_model in ("None", None):
            expect(layer, "Time (us) without a time model", time_us, total)
        elif not (math.isfinite(time_us) and time_us > 0):
            problems.append(f"layer {layer}: Time (us) is {time_us!r} with the "
                            f"{case.time_model} model")
        if sparse_rows is not None:
            expect(layer, "SPARSE_REPORT Avg FILTER Metadata SRAM BW",
                   sparse_rows[index]["Avg FILTER Metadata SRAM BW"],
                   row["Avg FILTER Metadata SRAM BW"])
    check(problems, "Reports disagree with each other")


# ---- 7. Traces agree with reports -----------------------------------------------------

@pytest.mark.parametrize("case", DENSE_CASES, ids=_ids(DENSE_CASES))
def test_sram_traces_match_reported_accesses(case, result):
    """Each SRAM trace holds as many accesses as DETAILED_ACCESS_REPORT counts.

    Dense cases only: with sparsity the report counts modeled re-reads (an input row read
    M/N times) and skew slots that the trace does not list, by design.
    """
    problems = {"read": [], "write": []}
    detail = result.records("DETAILED_ACCESS_REPORT.csv")
    for folder, row in zip(result.layer_dirs(), detail):
        for trace_name, column, kind in (("IFMAP_SRAM_TRACE.csv", "SRAM IFMAP Reads", "read"),
                                         ("FILTER_SRAM_TRACE.csv", "SRAM Filter Reads", "read"),
                                         ("OFMAP_SRAM_TRACE.csv", "SRAM OFMAP Writes", "write")):
            trace = harness.load_trace(folder / trace_name)
            accesses = int(np.count_nonzero(trace[:, 1:] != -1)) if trace.size else 0
            if accesses != row[column]:
                problems[kind].append(f"{folder.name}/{trace_name}: {accesses:,} accesses, "
                                      f"but DETAILED_ACCESS_REPORT {column} is {row[column]:,}")
    check(problems["read"], "SRAM read traces disagree with the report")
    check(problems["write"], "The SRAM write trace disagrees with the report", case,
          known_bug="ofmap_sram_trace_count")


@pytest.mark.parametrize("case", INVARIANT_CASES, ids=_ids(INVARIANT_CASES))
def test_trace_cycles_never_go_back(case, result):
    """The cycle column (column 0) of every trace never decreases."""
    problems = {"other": [], "ofmap_dram": []}
    for folder in result.layer_dirs():
        for trace_name in TRACE_NAMES:
            trace = harness.load_trace(folder / trace_name)
            if trace.shape[0] < 2:
                continue
            backwards = np.flatnonzero(np.diff(trace[:, 0]) < 0)
            if backwards.size:
                row = int(backwards[0]) + 1
                kind = "ofmap_dram" if trace_name == "OFMAP_DRAM_TRACE.csv" else "other"
                problems[kind].append(f"{folder.name}/{trace_name}: the cycle goes back from "
                                      f"{trace[row - 1, 0]:g} to {trace[row, 0]:g} at row {row:,}")
    check(problems["other"], "Trace cycles go back in time")
    check(problems["ofmap_dram"], "The OFMAP DRAM trace goes back in time", case,
          known_bug="ofmap_dram_trace_order")


# ---- 8. Determinism -------------------------------------------------------------------

DETERMINISM_CASES = [c for c in INVARIANT_CASES
                     if c.name in ("is-USER-conv", "sparse-ws-USER-conv")]


@pytest.mark.parametrize("case", DETERMINISM_CASES, ids=_ids(DETERMINISM_CASES))
def test_same_input_gives_identical_output(case, result, tmp_path):
    """A second run of the same case writes byte-identical reports and traces."""
    again = harness.run_case(case, tmp_path)
    first_files = harness.output_files(result.out_dir)
    problems = []
    if harness.output_files(again.out_dir) != first_files:
        problems.append(f"the runs wrote different files: {first_files} vs "
                        f"{harness.output_files(again.out_dir)}")
    for rel in first_files:
        diff = harness.compare_output_file(result.out_dir / rel, again.out_dir / rel)
        if diff or (rel.endswith("_REPORT.csv") and
                    (result.out_dir / rel).read_bytes() != (again.out_dir / rel).read_bytes()):
            problems.append(f"{rel} differs between two runs: " + " ".join(diff)[:300])
    check(problems, "The simulator is not deterministic")
