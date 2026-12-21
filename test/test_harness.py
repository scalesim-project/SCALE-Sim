"""
Self-tests for the test harness: the comparisons must fail, with a useful message,
whenever outputs differ, and a crashed or incomplete run must never pass. (The old
shell-script tests passed when the simulator crashed, because they diffed files that
were never written.)
"""

import re

import pytest

import sim_harness as harness
from sim_cases import GOLDEN_CASES
from sim_harness import SimCase

COMPUTE_HEADER = ("LayerID, Total Cycles (incl. prefetch), Total Cycles, Stall Cycles, "
                  "Overall Util %, Mapping Efficiency %, Compute Util %,")
COMPUTE_ROW = "0, 59002, 52447, 41248, 15.619577859553454, 100.0, 67.19160104986877,"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def report(tmp_path, name, *rows, header=COMPUTE_HEADER):
    return harness.read_report(write(tmp_path / name, "\n".join((header,) + rows) + "\n"))


# ---- Reports ----------------------------------------------------------------------------

def test_reads_padded_cells_and_trailing_commas(tmp_path):
    parsed = report(tmp_path, "r.csv", COMPUTE_ROW)
    assert parsed.header[0] == "LayerID" and parsed.header[-1] == "Compute Util %"
    record = parsed.records()[0]
    assert record["Stall Cycles"] == 41248
    assert record["Overall Util %"] == pytest.approx(15.619577859553454)


def test_identical_reports_match(tmp_path):
    assert harness.compare_reports(report(tmp_path, "a.csv", COMPUTE_ROW),
                                   report(tmp_path, "b.csv", COMPUTE_ROW)) == []


def test_changed_count_is_reported_with_both_values(tmp_path):
    golden = report(tmp_path, "a.csv", COMPUTE_ROW)
    new = report(tmp_path, "b.csv", COMPUTE_ROW.replace("41248", "41300"))
    problems = "\n".join(harness.compare_reports(golden, new))
    assert "Stall Cycles" in problems
    assert "41248" in problems and "41300" in problems and "+52" in problems


def test_float_noise_is_tolerated(tmp_path):
    golden = report(tmp_path, "a.csv", COMPUTE_ROW)
    new = report(tmp_path, "b.csv", COMPUTE_ROW.replace("15.619577859553454",
                                                        "15.619577859553460"))
    assert harness.compare_reports(golden, new) == []


def test_real_float_change_is_reported(tmp_path):
    golden = report(tmp_path, "a.csv", COMPUTE_ROW)
    new = report(tmp_path, "b.csv", COMPUTE_ROW.replace("15.619577859553454", "15.62"))
    assert "Overall Util %" in "\n".join(harness.compare_reports(golden, new))


def test_whole_numbers_must_match_exactly_even_when_large():
    # A relative tolerance alone would accept this 1-cycle difference.
    assert not harness.values_match("123456789012.0", "123456789013.0")
    assert harness.values_match("52417.0", "52417")


def test_missing_layer_is_reported(tmp_path):
    golden = report(tmp_path, "a.csv", COMPUTE_ROW, COMPUTE_ROW.replace("0, ", "1, ", 1))
    new = report(tmp_path, "b.csv", COMPUTE_ROW)
    assert "golden has 2 rows (layers), new output has 1" in harness.compare_reports(golden,
                                                                                     new)


def test_renamed_column_is_reported(tmp_path):
    golden = report(tmp_path, "a.csv", COMPUTE_ROW)
    new = report(tmp_path, "b.csv", COMPUTE_ROW,
                 header=COMPUTE_HEADER.replace("Stall Cycles", "Stalls"))
    problems = "\n".join(harness.compare_reports(golden, new))
    assert "missing ['Stall Cycles']" in problems and "unexpected ['Stalls']" in problems


def test_missing_output_file_fails(tmp_path):
    golden = write(tmp_path / "golden" / "COMPUTE_REPORT.csv", COMPUTE_HEADER + "\n" +
                   COMPUTE_ROW + "\n")
    problems = harness.compare_output_file(golden, tmp_path / "new" / "COMPUTE_REPORT.csv")
    assert problems == ["the new run did not produce COMPUTE_REPORT.csv"]


# ---- Traces -----------------------------------------------------------------------------

TRACE = "0,-1,-1\n1,5,-1\n2,6,7\n3,8,9\n4,-1,10\n"


def test_identical_traces_match(tmp_path):
    assert harness.compare_traces(write(tmp_path / "a.csv", TRACE),
                                  write(tmp_path / "b.csv", TRACE)) == []


def test_trace_difference_names_first_row_and_cycle(tmp_path):
    changed = TRACE.replace("3,8,9", "3,8,99").replace("4,-1,10", "4,-1,11")
    problems = harness.compare_traces(write(tmp_path / "a.csv", TRACE),
                                      write(tmp_path / "b.csv", changed))
    text = "\n".join(problems)
    assert "first difference at row 3 (line 4 of the file), in column(s) 2" in text
    assert "golden: cycle 3 | columns 1-2: 8, 9" in text
    assert "new:    cycle 3 | columns 1-2: 8, 99" in text
    assert "2 of the 5 rows present in both files differ" in text


def test_trace_with_extra_rows_is_reported(tmp_path):
    problems = harness.compare_traces(write(tmp_path / "a.csv", TRACE),
                                      write(tmp_path / "b.csv", TRACE + "5,11,12\n"))
    assert problems[0] == "size: golden 5 rows x 3 columns, new 6 rows x 3 columns"


def test_trace_formatting_only_difference_is_reported(tmp_path):
    problems = harness.compare_traces(write(tmp_path / "a.csv", "1,-1\n"),
                                      write(tmp_path / "b.csv", "1.0,-1.0\n"))
    assert problems[0].startswith("same values, but the text differs: line 1")


# ---- Golden updates ---------------------------------------------------------------------

def test_update_golden_only_touches_changed_files(tmp_path):
    golden_dir, new_dir = tmp_path / "golden", tmp_path / "new"
    write(golden_dir / "COMPUTE_REPORT.csv", f"{COMPUTE_HEADER}\n{COMPUTE_ROW}\n")
    noise = COMPUTE_ROW.replace("15.619577859553454", "15.619577859553460")
    write(new_dir / "COMPUTE_REPORT.csv", f"{COMPUTE_HEADER}\n{noise}\n")
    assert harness.update_golden_file(golden_dir / "COMPUTE_REPORT.csv",
                                      new_dir / "COMPUTE_REPORT.csv") is None  # float noise
    assert COMPUTE_ROW in (golden_dir / "COMPUTE_REPORT.csv").read_text()

    write(golden_dir / "layer0/IFMAP_SRAM_TRACE.csv", TRACE)
    write(new_dir / "layer0/IFMAP_SRAM_TRACE.csv", TRACE.replace("3,8,9", "3,8,99"))
    assert harness.update_golden_file(golden_dir / "layer0/IFMAP_SRAM_TRACE.csv",
                                      new_dir / "layer0/IFMAP_SRAM_TRACE.csv") == "updated"
    write(new_dir / "TIME_REPORT.csv", "LayerID, Time (us),\n0, 5,\n")
    assert harness.update_golden_file(golden_dir / "TIME_REPORT.csv",
                                      new_dir / "TIME_REPORT.csv") == "added"
    write(golden_dir / "layer1/OFMAP_SRAM_TRACE.csv", TRACE)
    assert harness.update_golden_file(golden_dir / "layer1/OFMAP_SRAM_TRACE.csv",
                                      new_dir / "layer1/OFMAP_SRAM_TRACE.csv") == \
        "removed (no longer produced)"
    assert harness.output_files(golden_dir) == harness.output_files(new_dir)


# ---- Simulator runs and topologies -------------------------------------------------------

def test_simulator_exit_is_reported_not_ignored(tmp_path):
    case = SimCase(name="missing-topology", config="test/data/base.cfg",
                   topology="test/data/does_not_exist.csv")
    with pytest.raises(harness.SimulationError) as failure:
        harness.run_case(case, tmp_path)
    message = str(failure.value)
    assert "Simulating case 'missing-topology' failed" in message
    assert "Topology file not found" in message


def test_topology_layers_and_macs(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "REPO_ROOT", tmp_path)
    write(tmp_path / "conv.csv",
          "Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, Channels, "
          "Num Filter, Strides,\n"
          "c1, 14, 14, 3, 3, 6, 10, 1,\n"
          "c2, 13, 13, 3, 3, 4, 7, 2,\n"
          "DP_c3, 6, 6, 3, 3, 3, 1, 1,\n")
    layers = harness.topology_layers(SimCase("t", "unused.cfg", "conv.csv"))
    assert [layer.macs for layer in layers] == [12 * 12 * 54 * 10, 6 * 6 * 36 * 7] + [16 * 9] * 3
    write(tmp_path / "gemm.csv", "Layer Name, M, N, K,\ng1, 40, 12, 36,\n")
    assert harness.topology_layers(SimCase("t", "unused.cfg", "gemm.csv", gemm=True))[0].macs \
        == 40 * 12 * 36


# ---- Golden folders and the CI guard ------------------------------------------------------

def test_every_golden_folder_is_protected_by_ci():
    """CI stops pull requests from forks changing test/**/golden_trace*/ (the Golden files
    job in .github/workflows/ci.yml). Every golden folder must match that pattern."""
    workflow = (harness.REPO_ROOT / ".github/workflows/ci.yml").read_text()
    assert "':(glob)test/**/golden_trace*/**'" in workflow
    unprotected = [case.golden_dir for case in GOLDEN_CASES
                   if not re.fullmatch(r"test/(?:[^/]+/)*golden_trace[^/]*", case.golden_dir)]
    assert not unprotected, f"golden folders the CI guard does not cover: {unprotected}"


# ---- Optional features -------------------------------------------------------------------

def test_missing_feature_skips_locally_but_fails_where_required(monkeypatch):
    """A CI job that is meant to test a feature must not pass by skipping its tests."""
    monkeypatch.delenv("SCALESIM_REQUIRED_FEATURES", raising=False)
    harness.require_feature("ramulator", True, "nothing")  # available: no skip, no failure
    with pytest.raises(pytest.skip.Exception):
        harness.require_feature("ramulator", False, "the built submodule")
    monkeypatch.setenv("SCALESIM_REQUIRED_FEATURES", "tpu, ramulator")
    with pytest.raises(pytest.fail.Exception, match="lists 'ramulator'"):
        harness.require_feature("ramulator", False, "the built submodule")
    with pytest.raises(pytest.skip.Exception):
        harness.require_feature("accelergy", False, "accelergy on PATH")
