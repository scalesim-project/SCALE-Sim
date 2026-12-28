"""
General correctness rules that every SCALE-Sim run must satisfy, whatever the numbers.

Each rule is checked on every case in sim_cases.INVARIANT_CASES (all dataflows, both
bandwidth modes, conv and GEMM workloads, sparsity, custom layout, time model). A
failure names the rule, the case, the layer and the values that break the rule.
"""

import dataclasses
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
        for what in ("Start Cycle", "Stop Cycle", access)] + [
            # PE register action counts, used by the Accelergy flow
            f"{operand} {action} Count"
            for operand in ("IFMAP", "Filter", "OFMAP") for action in ("Write", "Read")],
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
# Bugs these rules find in the simulator can be listed here while a fix is pending:
#     KNOWN_BUGS["<key passed to check()>"] = {"<case name>": "<what is wrong and where>"}
# For the cases listed, that check is reported as an expected failure (xfail) naming the bug;
# every other case must pass it. When a fix lands, the check starts passing and the test
# fails with "known bug no longer reproduces": remove the entry in the same change.
#
# Fixed so far: the OS dataflow counting OFMAP SRAM writes twice (issue #166, reported by
# hxyyy1) and the final OFMAP drain overlapping the previous one, which made the OFMAP DRAM
# trace go back in time (issue #158, reported by chihyu-box).
KNOWN_BUGS = {}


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


def output_differences(first_dir, second_dir):
    """Files that differ between two output folders, with the first difference of each."""
    first_files = harness.output_files(first_dir)
    problems = []
    if harness.output_files(second_dir) != first_files:
        problems.append(f"the runs wrote different files: {first_files} vs "
                        f"{harness.output_files(second_dir)}")
    for rel in first_files:
        if not (second_dir / rel).is_file():
            continue
        if (first_dir / rel).read_bytes() != (second_dir / rel).read_bytes():
            detail = harness.compare_output_file(first_dir / rel, second_dir / rel)
            problems.append(f"{rel} differs: " + " ".join(detail)[:300])
    return problems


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


def _dram_bandwidth(case):
    """The DRAM interface bandwidth of a USER-mode case, in words per cycle."""
    return int(case.setting("architecture_presets", "Bandwidth").split(",")[0])


@pytest.mark.parametrize("case", USER_CASES, ids=_ids(USER_CASES))
def test_user_mode_respects_dram_bandwidth(case, result):
    """No operand's average DRAM bandwidth exceeds [architecture_presets] Bandwidth."""
    limit = _dram_bandwidth(case)
    problems = {"read": [], "write": []}
    for row in result.records("BANDWIDTH_REPORT.csv"):
        for column, kind in (("Avg IFMAP DRAM BW", "read"), ("Avg FILTER DRAM BW", "read"),
                             ("Avg OFMAP DRAM BW", "write")):
            if row[column] > limit * (1 + 1e-9):
                problems[kind].append(f"layer {row['LayerID']}: {column} is {row[column]:.6g} "
                                      f"words/cycle, above the configured Bandwidth {limit}")
    check(problems["read"], "DRAM read bandwidth above the configured limit")
    check(problems["write"], "DRAM write bandwidth above the configured limit",
          case, known_bug="ofmap_dram_bandwidth")


@pytest.mark.parametrize("case", USER_CASES, ids=_ids(USER_CASES))
def test_user_mode_dram_words_per_cycle(case, result):
    """In every cycle, each operand moves at most Bandwidth words to or from DRAM.

    Counted from the DRAM traces. The [layout] SRAM bank settings describe on-chip SRAM
    lines and must not change how fast the DRAM interface runs.
    """
    limit = _dram_bandwidth(case)
    problems = {"read": [], "write": []}
    for folder in result.layer_dirs():
        for trace_name, kind in (("IFMAP_DRAM_TRACE.csv", "read"),
                                 ("FILTER_DRAM_TRACE.csv", "read"),
                                 ("OFMAP_DRAM_TRACE.csv", "write")):
            trace = harness.load_trace(folder / trace_name)
            if not trace.size:
                continue
            cycles, row_cycle = np.unique(trace[:, 0], return_inverse=True)
            words = np.zeros(cycles.size)
            np.add.at(words, row_cycle, np.count_nonzero(trace[:, 1:] != -1, axis=1))
            if words.max() > limit:
                worst = int(np.argmax(words))
                problems[kind].append(f"{folder.name}/{trace_name}: {int(words[worst])} words "
                                      f"in cycle {cycles[worst]:g}, but Bandwidth is {limit} "
                                      f"({int((words > limit).sum()):,} cycles over the limit)")
    check(problems["read"], "DRAM reads exceed the configured Bandwidth")
    check(problems["write"], "DRAM writes exceed the configured Bandwidth",
          case, known_bug="ofmap_dram_words_per_cycle")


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
            if operand == "OFMAP" and case.bandwidth_mode == "CALC":
                # In CALC mode this column is the estimate of the bandwidth the layer needs,
                # not an average over the drains (checked in test_ofmap_bandwidth.py)
                continue
            start, stop = row[f"DRAM {name} Start Cycle"], row[f"DRAM {name} Stop Cycle"]
            expect(layer, f"Avg {operand} DRAM BW", row[f"Avg {operand} DRAM BW"],
                   row[f"DRAM {name} {access}"] / (stop - start + 1))
        earliest_dram = min(row["DRAM IFMAP Start Cycle"], row["DRAM Filter Start Cycle"])
        expect(layer, "Total Cycles (incl. prefetch)", row["Total Cycles (incl. prefetch)"],
               row["DRAM OFMAP Stop Cycle"] - earliest_dram + 1)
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

    With a stride that does not fit the input evenly (conv_b of conv_small.csv), the last windows
    reach over the edge of the input. The report used to count reads for the part outside.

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


@pytest.mark.parametrize("sparsity, ratio", [("2:4", 2), ("1:4", 4)])
def test_sparse_ifmap_reads_do_not_count_the_part_outside_the_input(sparsity, ratio, tmp_path):
    """Layer-wise sparsity with an uneven stride: M/N reads for each IFMAP read in the trace."""
    topology = tmp_path / "topology.csv"
    topology.write_text("Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, "
                        "Channels, Num Filter, Strides, Sparsity,\n"
                        f"conv, 8, 10, 3, 3, 4, 12, 2, {sparsity},\n", encoding="utf-8")
    case = harness.SimCase(name="uneven", config="test/data/base.cfg", topology=str(topology),
                           overrides=(("sparsity", "SparsitySupport", "true"),
                                      ("run_presets", "InterfaceBandwidth", "USER")))
    result = harness.run_case(case, tmp_path)
    trace = harness.load_trace(result.layer_dirs()[0] / "IFMAP_SRAM_TRACE.csv")
    in_trace = np.count_nonzero(trace[:, 1:] != -1)
    row = result.records("DETAILED_ACCESS_REPORT.csv")[0]
    assert row["SRAM IFMAP Reads"] == ratio * in_trace


@pytest.mark.parametrize("case", INVARIANT_CASES, ids=_ids(INVARIANT_CASES))
def test_every_ofmap_word_goes_to_dram_once(case, result):  # pylint: disable=unused-argument
    """The OFMAP words written to SRAM are the words written to DRAM, each once."""
    problems = []
    for folder in result.layer_dirs():
        sram = harness.load_trace(folder / "OFMAP_SRAM_TRACE.csv")
        dram = harness.load_trace(folder / "OFMAP_DRAM_TRACE.csv")
        sram_words = np.sort(sram[:, 1:][sram[:, 1:] != -1])
        dram_words = np.sort(dram[:, 1:][dram[:, 1:] != -1])
        if not np.array_equal(sram_words, dram_words):
            problems.append(f"{folder.name}: {sram_words.size:,} words written to SRAM, "
                            f"{dram_words.size:,} to DRAM, or not the same addresses")
    check(problems, "The OFMAP DRAM trace does not hold the words of the OFMAP SRAM trace")


@pytest.mark.parametrize("case", INVARIANT_CASES, ids=_ids(INVARIANT_CASES))
def test_total_cycles_include_the_last_cycle(case, result):  # pylint: disable=unused-argument
    """Cycles are numbered from 0, so Total Cycles is the last OFMAP SRAM cycle plus one."""
    problems = []
    for folder, row in zip(result.layer_dirs(), result.records("COMPUTE_REPORT.csv")):
        last_cycle = harness.load_trace(folder / "OFMAP_SRAM_TRACE.csv")[:, 0].max()
        if row["Total Cycles"] != last_cycle + 1:
            problems.append(f"layer {row['LayerID']}: Total Cycles is {row['Total Cycles']}, but "
                            f"the last OFMAP SRAM cycle is {last_cycle:g} (counting from 0)")
    check(problems, "Total Cycles does not count every cycle")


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
    problems = output_differences(result.out_dir, again.out_dir)
    check(problems, "The simulator is not deterministic")


@pytest.mark.parametrize("case", USER_CASES, ids=_ids(USER_CASES))
def test_dram_gives_every_word_before_the_array_reads_it(case, result):  # pylint: disable=unused-argument
    """The first DRAM read of a word comes before its first SRAM read, and the DRAM reads in the
    report are the ones in the trace."""
    problems = []
    for folder, row in zip(result.layer_dirs(), result.records("DETAILED_ACCESS_REPORT.csv")):
        for operand, name in (("IFMAP", "IFMAP"), ("FILTER", "Filter")):
            first_cycles, num_reads = [], []
            for mem in ("SRAM", "DRAM"):
                trace = harness.load_trace(folder / f"{operand}_{mem}_TRACE.csv")
                cycles = np.broadcast_to(trace[:, :1], trace[:, 1:].shape)[trace[:, 1:] != -1]
                words, positions = np.unique(trace[:, 1:][trace[:, 1:] != -1], return_index=True)
                first_cycles.append(dict(zip(words.tolist(), cycles[positions].tolist())))
                num_reads.append(cycles.size)
            sram, dram = first_cycles
            missing = sum(word not in dram for word in sram)
            late = sum(dram.get(word, cycle) > cycle for word, cycle in sram.items())
            if missing or late:
                problems.append(f"{folder.name}, {operand}: of {len(sram):,} words, {missing:,} are "
                                f"never read from DRAM, and {late:,} arrive after their first use")
            if row[f"DRAM {name} Reads"] != num_reads[1]:
                problems.append(f"{folder.name}, {operand}: {row[f'DRAM {name} Reads']:g} DRAM "
                                f"reads in the report, {num_reads[1]:,} in the trace")
    check(problems, "The DRAM reads do not match what the array uses")


# ---- 9. DRAM bandwidth and SRAM bank settings are independent ---------------------------

BANK_SETTING_CASES = [c for c in INVARIANT_CASES if c.name in ("ws-USER-conv", "os-USER-gemm")]


@pytest.mark.parametrize("case", BANK_SETTING_CASES, ids=_ids(BANK_SETTING_CASES))
def test_sram_bank_settings_need_a_custom_layout(case, result, tmp_path):
    """Without a custom layout, the [layout] SRAM bank settings change no output.

    They describe on-chip SRAM lines for the layout model. In particular they must not set
    the DRAM bandwidth, which is [architecture_presets] Bandwidth for every operand.
    """
    other_banks = dataclasses.replace(case, overrides=case.overrides + (
        ("layout", "IfmapSRAMBankBandwidth", "64"), ("layout", "IfmapSRAMBankNum", "8"),
        ("layout", "IfmapSRAMBankPort", "1"),
        ("layout", "FilterSRAMBankBandwidth", "6"), ("layout", "FilterSRAMBankNum", "2"),
        ("layout", "FilterSRAMBankPort", "4")))
    again = harness.run_case(other_banks, tmp_path)
    check(output_differences(result.out_dir, again.out_dir),
          "Changing only the SRAM bank settings changed the output of a run without a custom "
          "layout")


# ---- 10. Layers do not affect each other ------------------------------------------------

MULTI_LAYER_CASES = [c for c in INVARIANT_CASES if len(harness.topology_layers(c)) > 1]


@pytest.mark.parametrize("case", MULTI_LAYER_CASES, ids=_ids(MULTI_LAYER_CASES))
def test_layers_do_not_affect_each_other(case, result, tmp_path):
    """Every layer gives the same reports and traces when it is simulated on its own.

    With a custom layout, "on its own" means with that layer's own row of the layout file,
    so this also checks that each layer uses its own layout.
    """
    problems = []
    for index, layer in enumerate(harness.topology_layers(case)):
        alone = harness.run_case(harness.single_layer_case(case, index, tmp_path / f"in{index}"),
                                 tmp_path / f"out{index}")
        for name in harness.expected_reports(case):
            together_report, alone_report = result.report(name), alone.report(name)
            for column, together_value, alone_value in zip(
                    together_report.header, together_report.rows[index], alone_report.rows[0]):
                if column != "LayerID" and not harness.values_match(together_value, alone_value):
                    problems.append(f"layer {index} ({layer.name}) {name} '{column}': "
                                    f"{together_value} in the full run, {alone_value} alone")
        for trace_name in TRACE_NAMES:
            diff = harness.compare_traces(result.out_dir / f"layer{index}" / trace_name,
                                          alone.out_dir / "layer0" / trace_name)
            if diff:
                problems.append(f"layer {index} ({layer.name}) {trace_name} differs from the "
                                f"layer simulated alone: {diff[0]}")
    check(problems, "A layer's results depend on the other layers in the topology")


def test_custom_layout_needs_a_row_for_every_layer(tmp_path):
    """A layout file with fewer rows than the topology has layers is rejected up front."""
    case = next(c for c in INVARIANT_CASES if c.custom_layout)
    num_layers = len(harness.topology_layers(case))
    short_layout = harness.single_layer_case(case, 0, tmp_path / "in").layout
    with pytest.raises(harness.SimulationError) as failure:
        harness.run_case(dataclasses.replace(case, layout=short_layout), tmp_path / "out")
    message = str(failure.value)
    assert f"has 1 row(s) but the topology has {num_layers} layers" in message, message


def test_layout_rows_may_end_without_a_comma(simulate, tmp_path):
    """A layout row gives the same result with or without a comma at its end.

    The last value of a row without one (the filter's last interline order) used to be
    dropped; the shipped AlexNet layout files are written that way.
    """
    case = next(c for c in INVARIANT_CASES if c.custom_layout)
    rows = (harness.REPO_ROOT / case.layout).read_text(encoding="utf-8").splitlines()
    assert all(row.rstrip().endswith(",") for row in rows[1:])
    bare = tmp_path / "layout_without_trailing_commas.csv"
    bare.write_text("\n".join([rows[0]] + [row.rstrip().rstrip(",") for row in rows[1:]]) + "\n",
                    encoding="utf-8")
    again = harness.run_case(dataclasses.replace(case, layout=str(bare)), tmp_path / "out")
    check(output_differences(simulate(case).out_dir, again.out_dir),
          "Removing the comma at the end of the layout rows changed the output")


def test_layout_row_with_missing_values_is_rejected(tmp_path):
    """A layout row that does not have all 20 values is rejected up front, by name."""
    case = next(c for c in INVARIANT_CASES if c.custom_layout)
    rows = (harness.REPO_ROOT / case.layout).read_text(encoding="utf-8").splitlines()
    name = rows[2].split(",")[0].strip()
    rows[2] = ",".join(rows[2].rstrip().rstrip(",").split(",")[:-1]) + ","   # drop one value
    broken = tmp_path / "layout_missing_value.csv"
    broken.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(harness.SimulationError) as failure:
        harness.run_case(dataclasses.replace(case, layout=str(broken)), tmp_path / "out")
    message = str(failure.value)
    assert f"row '{name}' has 19 values after the layer name; a layout row has 20" in message, message


# ---- 11. Cycle count of a layer that exactly fills the array ----------------------------

def test_output_stationary_4x4_takes_10_cycles(simulate):
    """A 4x4 OS array running a layer that fills it exactly takes 10 cycles (issue #125).

    Reported by KelvinYang0320 against the RTL validation of the SCALE-Sim ISPASS paper:
    4 output pixels x 4 filters with a window of 4 writes OFMAPs in cycles 3 to 9, which is
    10 cycles. SCALE-Sim reported 9, the index of the last cycle.
    """
    case = harness.SimCase(
        name="validation-os-4x4", config="test/data/base.cfg",
        topology="test/data/validation_4x4.csv",
        overrides=(("architecture_presets", "ArrayHeight", "4"),
                   ("architecture_presets", "ArrayWidth", "4"),
                   ("architecture_presets", "Dataflow", "os"),
                   ("architecture_presets", "IfmapSramSzkB", "64"),
                   ("architecture_presets", "FilterSramSzkB", "64"),
                   ("architecture_presets", "OfmapSramSzkB", "64")))
    result = simulate(case)
    row = result.records("COMPUTE_REPORT.csv")[0]
    trace = harness.load_trace(result.out_dir / "layer0" / "OFMAP_SRAM_TRACE.csv")
    writes = np.count_nonzero(trace[:, 1:] != -1, axis=1)
    assert trace.shape[0] == 10 and list(np.flatnonzero(writes)) == [3, 4, 5, 6, 7, 8, 9]
    assert row["Stall Cycles"] == 0
    assert row["Total Cycles"] == 10

