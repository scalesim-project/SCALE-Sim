"""
The multi-core simulator (Krittika, in multi-core/): matmul and vector cores for conv and
GEMM layers, SIMD cores for activation layers, and the partitioning of a layer across cores.
"""

import configparser
import contextlib
import io
import math
import os
import subprocess
import sys

import pytest

import sim_harness as harness
from krittika.simulator import Simulator

DATA = harness.REPO_ROOT / "test/data/multicore"
WORKLOAD = DATA / "workload.csv"  # conv 14x14x6 with 16 3x3 filters; GEMM 24x16x18; ReLU
CONV_MACS = 12 * 12 * 16 * (3 * 3 * 6)
GEMM_MACS = 24 * 16 * 18
RELU_ELEMENTS = 24 * 16  # the ReLU layer works on the GEMM layer's output
PARTITION_HEADER = "layer id, input parts, filter parts, unit, dataflow\n"
REPORTS = ("COMPUTE_REPORT", "BANDWIDTH_REPORT", "DETAILED_ACCESS_REPORT")


def partition(input_parts, filter_parts, unit="matmul", dataflow="ws"):
    return [f"{layer}, {input_parts}, {filter_parts}, {unit}, {dataflow}" for layer in range(3)]


def run_multicore(folder, overrides=(), parts=None, save_traces=False):
    """Run the test workload; returns {report name: rows} read from <folder>/traces/."""
    folder.mkdir(parents=True, exist_ok=True)
    config = configparser.ConfigParser()
    config.read(DATA / "base.cfg")
    for section, key, value in overrides:
        config.set(section, key, str(value))
    with open(folder / "config.cfg", "w", encoding="utf-8") as handle:
        config.write(handle)
    (folder / "partition.csv").write_text(PARTITION_HEADER + "\n".join(parts or []) + "\n")
    simulator = Simulator()
    with contextlib.redirect_stdout(io.StringIO()):
        simulator.set_params(config_filename=str(folder / "config.cfg"),
                             workload_filename=str(WORKLOAD),
                             custom_partition_filename=str(folder / "partition.csv"),
                             reports_dir_path=str(folder), verbose=False,
                             save_traces=save_traces)
        simulator.run()
    return {name: harness.read_report(folder / "traces" / f"{name}.csv").records()
            for name in REPORTS}


def cores(count):
    return ("COMPUTE", "num compute cores", count)


# ---- One core is the single-core simulator -----------------------------------------------

def single_core_reports(tmp_path, layer, mode):
    """The same layer on the same 8x8 array in the single-core simulator."""
    topology = tmp_path / f"{layer}.csv"
    if layer == "conv":
        topology.write_text("Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, "
                            "Channels, Num Filter, Strides,\nconv, 14, 14, 3, 3, 6, 16, 1,\n")
    else:
        topology.write_text("Layer Name, M, N, K,\ngemm, 24, 16, 18,\n")
    presets = "architecture_presets"
    case = harness.SimCase(
        name=f"single-{layer}-{mode}", config="test/data/base.cfg", topology=str(topology),
        gemm=(layer == "gemm"),
        overrides=((presets, "ArrayHeight", "8"), (presets, "ArrayWidth", "8"),
                   (presets, "IfmapSramSzkB", "4"), (presets, "FilterSramSzkB", "4"),
                   (presets, "OfmapSramSzkB", "4"), (presets, "Bandwidth", "8"),
                   ("run_presets", "InterfaceBandwidth", mode)))
    result = harness.run_case(case, tmp_path, save_traces=False)
    return {name: result.records(f"{name}.csv")[0] for name in REPORTS}


@pytest.mark.parametrize("mode", ["USER", "CALC"])
def test_one_core_matches_the_single_core_simulator(tmp_path, mode):
    """With one core and no partitioning, every shared report value equals SCALE-Sim's.

    In CALC mode SCALE-Sim estimates with fixed DRAM read bandwidths of 10 words/cycle and
    an OFMAP bandwidth of one array row; the multi-core config is set to the same values.
    """
    overrides = [cores(1), ("INTERFACE", "bandwidth mode", mode)]
    if mode == "CALC":
        interface = "per core user {} buf interface bw (words/cycle)"
        overrides += [("INTERFACE", interface.format("ifmap"), 10),
                      ("INTERFACE", interface.format("filter"), 10)]
    multi = run_multicore(tmp_path / "multi", overrides, partition(1, 1))
    problems = []
    for layer_id, layer in enumerate(("conv", "gemm")):
        single = single_core_reports(tmp_path, layer, mode)
        for name in REPORTS:
            for column, value in multi[name][layer_id].items():
                expected = single[name].get(column)
                if column == "LayerID" or expected is None:
                    continue
                if not harness.values_match(str(value), str(expected)):
                    problems.append(f"{layer} {name} '{column}': multi-core {value}, "
                                    f"single-core {expected}")
    assert not problems, "\n".join(problems)


# ---- Partitioning a layer across cores ----------------------------------------------------

@pytest.mark.parametrize("input_parts, filter_parts", [(1, 4), (2, 2), (4, 1), (1, 2)])
def test_work_is_conserved_across_cores(tmp_path, input_parts, filter_parts):
    """However a layer is split, the cores together do exactly the layer's MACs."""
    num_cores = input_parts * filter_parts
    reports = run_multicore(tmp_path, [cores(num_cores)], partition(input_parts, filter_parts))
    for layer_id, macs in ((0, CONV_MACS), (1, GEMM_MACS)):
        row = reports["COMPUTE_REPORT"][layer_id]
        done = row["Overall Util %"] / 100 * row["Total Cycles"] * (8 * 8) * num_cores
        assert done == pytest.approx(macs, rel=1e-9), f"layer {layer_id}: {row}"


def test_more_cores_shorten_every_layer(tmp_path):
    """Per-core cycles drop when a layer is spread over four cores instead of one."""
    one = run_multicore(tmp_path / "one", [cores(1)], partition(1, 1))["COMPUTE_REPORT"]
    four = run_multicore(tmp_path / "four", [cores(4)], partition(1, 4))["COMPUTE_REPORT"]
    for before, after in zip(one, four):
        assert after["Total Cycles"] < before["Total Cycles"], (before, after)


@pytest.mark.parametrize("strategy", ["AUTO", "FILTER", "IFMAP", "CONST_DF"])
def test_automatic_partition_strategies(tmp_path, strategy):
    """Each automatic strategy partitions all three layers and conserves the work."""
    reports = run_multicore(tmp_path, [("COMPUTE", "partition strategy", strategy)])
    compute = reports["COMPUTE_REPORT"]
    assert [row["LayerID"] for row in compute] == [0, 1, 2]
    for layer_id, macs in ((0, CONV_MACS), (1, GEMM_MACS)):
        row = compute[layer_id]
        done = row["Overall Util %"] / 100 * row["Total Cycles"] * (8 * 8) * 4
        assert done == pytest.approx(macs, rel=1e-9), f"{strategy} layer {layer_id}: {row}"


# ---- Core types ----------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["CALC", "USER"])
@pytest.mark.parametrize("unit, dataflow", [("matmul", "ws"), ("matmul", "os"), ("matmul", "is"),
                                            ("vector", "ws"), ("vector", "os")])
def test_core_types_and_dataflows(tmp_path, unit, dataflow, mode):
    """Matmul cores in all three dataflows and vector cores in WS and OS, in both modes."""
    reports = run_multicore(tmp_path, [("INTERFACE", "bandwidth mode", mode)],
                            partition(1, 4, unit, dataflow))
    units_per_core = 8 * 8 if unit == "matmul" else 8
    for layer_id, macs in ((0, CONV_MACS), (1, GEMM_MACS)):
        row = reports["COMPUTE_REPORT"][layer_id]
        assert 0 <= row["Stall Cycles"] <= row["Total Cycles"], row
        for column in ("Overall Util %", "Mapping Efficiency %", "Compute Util %"):
            assert 0 < row[column] <= 100 + 1e-9, row
        done = row["Overall Util %"] / 100 * row["Total Cycles"] * units_per_core * 4
        assert done == pytest.approx(macs, rel=1e-9), f"layer {layer_id}: {row}"


def test_vector_cores_reject_the_is_dataflow(tmp_path):
    with pytest.raises(NotImplementedError, match="does not support the 'is' dataflow"):
        run_multicore(tmp_path, [], partition(1, 4, "vector", "is"))


@pytest.mark.parametrize("num_cores, simd_length", [(1, 4), (4, 4), (4, 8), (2, 16)])
def test_relu_layer_runs_on_simd_cores(tmp_path, num_cores, simd_length):
    """An activation layer takes elements / (SIMD length x cores) cycles (issue #150).

    The workload's third layer is a ReLU over the GEMM layer's 24 x 16 outputs. Activation
    layers were asked for by nuaaceieyty.
    """
    reports = run_multicore(tmp_path, [cores(num_cores), ("COMPUTE", "simd length", simd_length)],
                            partition(1, num_cores))
    relu = reports["COMPUTE_REPORT"][2]
    assert relu["Total Cycles"] == math.ceil(RELU_ELEMENTS / (simd_length * num_cores))
    assert relu["Stall Cycles"] == 0


# ---- Settings that used to be ignored ------------------------------------------------------

def test_sram_size_and_user_bandwidth_are_used(tmp_path):
    """USER mode runs, and the per-core SRAM size from the config changes the result.

    USER mode used to stop with an AttributeError, and the SRAM sizes in the config file
    were read but not stored, so every run used 1 kB buffers.
    """
    user = [cores(1), ("INTERFACE", "bandwidth mode", "USER")]
    sizes = "per core {} sram size kb"
    small = [("MEMORY", sizes.format(operand), 1) for operand in ("ifmap", "filter", "ofmap")]
    tight = run_multicore(tmp_path / "small", user + small, partition(1, 1))["COMPUTE_REPORT"]
    roomy = run_multicore(tmp_path / "base", user, partition(1, 1))["COMPUTE_REPORT"]
    assert tight[0]["Stall Cycles"] > 0
    assert roomy[0]["Stall Cycles"] == 0
    assert tight[0]["Total Cycles"] > roomy[0]["Total Cycles"]


# ---- Command line ---------------------------------------------------------------------------

@pytest.mark.parametrize("launcher", [["-m", "krittika"], ["multi-core/krittika/krittika-sim.py"]],
                         ids=["module", "script"])
@pytest.mark.parametrize("save_traces", ["False", "True"])
def test_command_line_run(tmp_path, launcher, save_traces):
    """Both launchers run; --savetrace decides whether per-core traces are written."""
    (tmp_path / "partition.csv").write_text(PARTITION_HEADER + "\n".join(partition(1, 4)) + "\n")
    command = [sys.executable, *launcher, "-c", str(DATA / "base.cfg"), "-t", str(WORKLOAD),
               "-p", str(tmp_path / "partition.csv"), "-o", str(tmp_path / "out"),
               "--verbose", "False", "--savetrace", save_traces]
    completed = subprocess.run(command, cwd=harness.REPO_ROOT, capture_output=True, text=True,
                               timeout=600, check=False, env={**os.environ, "TQDM_DISABLE": "1"})
    output = (completed.stdout + completed.stderr).strip().splitlines()
    assert completed.returncode == 0, "\n".join(output[-25:])
    assert "Krittika Run Done" in completed.stdout
    traces = tmp_path / "out" / "traces"
    assert all((traces / f"{name}.csv").is_file() for name in REPORTS)
    core_traces = sorted(p.relative_to(traces).as_posix() for p in traces.glob("layer*/core*"))
    if save_traces == "True":
        assert core_traces == [f"layer{layer}/core{core}" for layer in (0, 1) for core in range(4)]
        assert (traces / "layer0/core0/IFMAP_SRAM_TRACE.csv").is_file()
    else:
        assert core_traces == []
