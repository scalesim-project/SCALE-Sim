"""
The multi-core simulator (Krittika, in multi-core/): matmul cores for conv and GEMM layers,
vector (SIMD) cores for activation layers, the partitioning of a layer across cores, and the
time of each layer from the TPU latency models.
"""

import configparser
import contextlib
import io
import math
import os
import subprocess
import sys

import numpy as np
import pytest

import sim_harness as harness
from krittika.simulator import Simulator
from scalesim.latency_model.linear_model.tpu import tpuv4_linear_model, tpuv6e_linear_model
from scalesim.latency_model.op_model import generation_model_dir, load_models

DATA = harness.REPO_ROOT / "test/data/multicore"
WORKLOAD = DATA / "workload.csv"  # conv 14x14x6 with 16 3x3 filters; GEMM 24x16x18; ReLU
CONV_MACS = 12 * 12 * 16 * (3 * 3 * 6)
GEMM_MACS = 24 * 16 * 18
DEPTHWISE = "DP_conv, 14, 14, 3, 3, 6, 2, 1"  # 6 channels with 2 filters each
DEPTHWISE_OUTPUTS = 12 * 12 * 6 * 2
RELU_ELEMENTS = 24 * 16  # the ReLU layer works on the GEMM layer's output
PARTITION_HEADER = "layer id, input parts, filter parts, unit, dataflow\n"
REPORTS = ("COMPUTE_REPORT", "BANDWIDTH_REPORT", "DETAILED_ACCESS_REPORT", "TIME_REPORT")
TIME_HEADER = ["LayerID", "Time (us)", "Compute Unit", "Cores Used", "Time Model"]


def partition(input_parts, filter_parts, unit="matmul", dataflow="ws", layers=3):
    return [f"{layer}, {input_parts}, {filter_parts}, {unit}, {dataflow}"
            for layer in range(layers)]


def simulate_multicore(folder, overrides=(), parts=None, save_traces=False, workload=WORKLOAD,
                       remove=()):
    """Run a workload; returns the Simulator, with its reports in <folder>/traces/.

    overrides: (section, key, value) settings on top of test/data/multicore/base.cfg.
    remove:    (section, key) settings to leave out of the config.
    """
    folder.mkdir(parents=True, exist_ok=True)
    config = configparser.ConfigParser()
    config.read(DATA / "base.cfg")
    for section, key, value in overrides:
        config.set(section, key, str(value))
    for section, key in remove:
        assert config.remove_option(section, key), f"base.cfg has no '{key}' to remove"
    with open(folder / "config.cfg", "w", encoding="utf-8") as handle:
        config.write(handle)
    (folder / "partition.csv").write_text(PARTITION_HEADER + "\n".join(parts or []) + "\n")
    simulator = Simulator()
    with contextlib.redirect_stdout(io.StringIO()):
        simulator.set_params(config_filename=str(folder / "config.cfg"),
                             workload_filename=str(workload),
                             custom_partition_filename=str(folder / "partition.csv"),
                             reports_dir_path=str(folder), verbose=False,
                             save_traces=save_traces)
        simulator.run()
    return simulator


def read_reports(folder):
    return {name: harness.read_report(folder / "traces" / f"{name}.csv").records()
            for name in REPORTS}


def run_multicore(folder, overrides=(), parts=None, save_traces=False, **kwargs):
    """Run the test workload; returns {report name: rows} read from <folder>/traces/."""
    simulate_multicore(folder, overrides, parts, save_traces, **kwargs)
    return read_reports(folder)


def write_workload(folder, *rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "workload.csv").write_text("\n".join(rows) + "\n")
    return folder / "workload.csv"


def cores(count):
    return ("COMPUTE", "num compute cores", count)


# ---- One core is the single-core simulator -----------------------------------------------

def single_core_reports(tmp_path, layer, mode, dataflow="ws"):
    """The same layer on the same 8x8 array in the single-core simulator."""
    topology = tmp_path / f"{layer}.csv"
    if layer != "gemm":
        row = "conv, 14, 14, 3, 3, 6, 16, 1" if layer == "conv" else DEPTHWISE
        topology.write_text("Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, "
                            f"Channels, Num Filter, Strides,\n{row},\n")
    else:
        topology.write_text("Layer Name, M, N, K,\ngemm, 24, 16, 18,\n")
    presets = "architecture_presets"
    case = harness.SimCase(
        name=f"single-{layer}-{mode}", config="test/data/base.cfg", topology=str(topology),
        gemm=(layer == "gemm"),
        overrides=((presets, "ArrayHeight", "8"), (presets, "ArrayWidth", "8"),
                   (presets, "IfmapSramSzkB", "4"), (presets, "FilterSramSzkB", "4"),
                   (presets, "OfmapSramSzkB", "4"), (presets, "Bandwidth", "8"),
                   (presets, "Dataflow", dataflow),
                   ("run_presets", "InterfaceBandwidth", mode),
                   ("run_presets", "TimeLinearModel", "TPUv4")))
    result = harness.run_case(case, tmp_path, save_traces=False)
    return {name: result.records(f"{name}.csv")[0] for name in REPORTS}


def one_core(mode):
    """Settings for one core that works like the single-core simulator."""
    overrides = [cores(1), ("INTERFACE", "bandwidth mode", mode)]
    if mode == "CALC":
        interface = "per core user {} buf interface bw (words/cycle)"
        overrides += [("INTERFACE", interface.format("ifmap"), 10),
                      ("INTERFACE", interface.format("filter"), 10)]
    return overrides


def report_differences(layer, multi, layer_id, single):
    problems = []
    for name in REPORTS:
        for column, value in multi[name][layer_id].items():
            expected = single[name].get(column)
            if column == "LayerID" or expected is None:
                continue
            if not harness.values_match(str(value), str(expected)):
                problems.append(f"{layer} {name} '{column}': multi-core {value}, "
                                f"single-core {expected}")
    return problems


@pytest.mark.parametrize("mode", ["USER", "CALC"])
def test_one_core_matches_the_single_core_simulator(tmp_path, mode):
    """With one core and no partitioning, every shared report value equals SCALE-Sim's.

    That covers the cycle, bandwidth and access reports and the time report: the multi-core
    simulator uses the TPUv4 time model by default, SCALE-Sim with TimeLinearModel = TPUv4.

    In CALC mode SCALE-Sim estimates with fixed DRAM read bandwidths of 10 words/cycle and
    an OFMAP bandwidth of one array row; the multi-core config is set to the same values.
    """
    multi = run_multicore(tmp_path / "multi", one_core(mode), partition(1, 1))
    problems = []
    for layer_id, layer in enumerate(("conv", "gemm")):
        single = single_core_reports(tmp_path, layer, mode)
        problems += report_differences(layer, multi, layer_id, single)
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


def slowest_core(folder, overrides, parts, workload):
    """Cycles of the first layer: those of the core that finishes last."""
    simulation = simulate_multicore(folder, overrides, parts, workload=workload)
    return max(simulation.single_layer_objects_list[0].total_cycles_list)


@pytest.mark.parametrize("num_cores, row", [
    (4, "gemm, 16, 64, 576"), (4, "gemm, 64, 64, 144"), (4, "gemm, 3, 75, 152"),
    (6, "gemm, 21, 22, 25"), (6, "gemm, 40, 9, 30"), (4, "gemm, 3, 2, 30"),
    (4, "conv, 10, 10, 3, 3, 16, 64, 1"), (6, "conv, 8, 10, 3, 3, 5, 25, 2"),
    (4, "DP_conv, 10, 9, 3, 3, 7, 2, 1")])
def test_auto_picks_the_fastest_partition_and_dataflow(tmp_path, num_cores, row):
    """AUTO finds the split and the dataflow with the fewest cycles without stalls.

    The test simulates all of them. For the first layer, AUTO used to pick one with 5,472 cycles,
    where 2,360 are possible.
    """
    workload = write_workload(tmp_path, row)
    cycles = [slowest_core(tmp_path / f"{parts}{dataflow}", [cores(num_cores)],
                           partition(parts, num_cores // parts, dataflow=dataflow)[:1], workload)
              for parts in range(1, num_cores + 1) if num_cores % parts == 0
              for dataflow in ("ws", "is", "os")]
    auto = slowest_core(tmp_path / "auto", [cores(num_cores),
                                            ("COMPUTE", "partition strategy", "AUTO")], [],
                        workload)
    assert auto == min(cycles)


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


def macs_done(reports, layer_id=0):
    row = reports["COMPUTE_REPORT"][layer_id]
    used = reports["TIME_REPORT"][layer_id]["Cores Used"]
    return row["Overall Util %"] / 100 * row["Total Cycles"] * (8 * 8) * used


@pytest.mark.parametrize("strategy", ["AUTO", "FILTER", "IFMAP", "CONST_DF"])
def test_automatic_partition_of_a_layer_smaller_than_the_array(tmp_path, strategy):
    """A layer with fewer filters than array columns can be partitioned.

    It used to stop with a ZeroDivisionError.
    """
    workload = write_workload(tmp_path, "conv, 14, 14, 3, 3, 6, 3, 1")
    reports = run_multicore(tmp_path, [("COMPUTE", "partition strategy", strategy)],
                            workload=workload)
    assert macs_done(reports) == pytest.approx(12 * 12 * 3 * 3 * 3 * 6, rel=1e-9)


@pytest.mark.parametrize("row, parts, used, macs", [
    ("conv, 14, 14, 3, 3, 6, 3, 1", "0, 1, 4, matmul, ws", 3, 12 * 12 * 3 * 3 * 3 * 6),
    ("gemm, 2, 16, 18", "0, 4, 1, matmul, os", 2, 2 * 16 * 18)])
def test_cores_without_work_are_left_out(tmp_path, row, parts, used, macs):
    """With more parts than filters or input rows, the remaining cores have no work."""
    reports = run_multicore(tmp_path, [], [parts], workload=write_workload(tmp_path, row))
    assert reports["TIME_REPORT"][0]["Cores Used"] == used
    assert macs_done(reports) == pytest.approx(macs, rel=1e-9)


# ---- Depth-wise convolutions (issue #9, requested by AnandS09) ------------------------------
# A 'DP_conv' layer. The filter parts share its channels, and a core runs its channels one
# after the other, as the single-core simulator does.

@pytest.mark.parametrize("mode", ["USER", "CALC"])
@pytest.mark.parametrize("dataflow", ["ws", "os", "is"])
def test_depthwise_layer_on_one_core_matches_the_single_core_simulator(tmp_path, dataflow, mode):
    multi = run_multicore(tmp_path / "multi", one_core(mode), partition(1, 1, dataflow=dataflow, layers=1),
                          workload=write_workload(tmp_path, DEPTHWISE))
    single = single_core_reports(tmp_path, "depthwise", mode, dataflow)
    problems = report_differences("depth-wise", multi, 0, single)
    assert not problems, "\n".join(problems)


def sram_trace(folder, core, operand):
    return harness.load_trace(folder / f"traces/layer0/core{core}/{operand}_SRAM_TRACE.csv")[:, 1:]


@pytest.mark.parametrize("dataflow", ["ws", "os", "is"])
def test_filter_parts_share_the_channels_of_a_depthwise_layer(tmp_path, dataflow):
    """Three cores with two channels each do what one core does for the six channels."""
    workload = write_workload(tmp_path, DEPTHWISE)
    for parts in (1, 3):
        simulate_multicore(tmp_path / str(parts), [cores(parts)],
                           partition(1, parts, dataflow=dataflow, layers=1), save_traces=True,
                           workload=workload)
    for operand in ("IFMAP", "FILTER", "OFMAP"):
        together = np.concatenate([sram_trace(tmp_path / "3", core, operand) for core in range(3)])
        assert np.array_equal(together, sram_trace(tmp_path / "1", 0, operand)), operand
    one, three = (read_reports(tmp_path / parts)["COMPUTE_REPORT"][0]["Total Cycles"]
                  for parts in "13")
    assert one == 3 * three


@pytest.mark.parametrize("mode", ["USER", "CALC"])
@pytest.mark.parametrize("parts, used", [((1, 4), 3), ((2, 2), 4), ((4, 1), 4), ((2, 3), 6)])
def test_every_output_of_a_depthwise_layer_is_computed_once(tmp_path, parts, used, mode):
    """However the layer is split, no output is missing and no two cores compute the same one."""
    overrides = [cores(parts[0] * parts[1]), ("INTERFACE", "bandwidth mode", mode)]
    simulate_multicore(tmp_path, overrides, partition(*parts, dataflow="os", layers=1),
                       save_traces=True, workload=write_workload(tmp_path, DEPTHWISE))
    reports = read_reports(tmp_path)
    assert reports["TIME_REPORT"][0]["Cores Used"] == used
    assert macs_done(reports) == pytest.approx(DEPTHWISE_OUTPUTS * 3 * 3, rel=1e-9)

    written = np.concatenate([sram_trace(tmp_path, core, "OFMAP").ravel() for core in range(used)])
    written = np.sort(written[written != -1])
    assert np.array_equal(written, 20000000 + np.arange(DEPTHWISE_OUTPUTS))


def test_cores_with_the_same_number_of_channels_take_the_same_time(tmp_path):
    """Each core prefetches its own channels, wherever they are, in USER mode as well."""
    overrides = [cores(3), ("INTERFACE", "bandwidth mode", "USER")]
    overrides += [("MEMORY", f"per core {operand} sram size kb", 1) for operand in ("ifmap", "filter")]
    layer = simulate_multicore(tmp_path, overrides, partition(1, 3, layers=1),
                               workload=write_workload(tmp_path, DEPTHWISE)
                               ).single_layer_objects_list[0]
    for values in (layer.total_cycles_list, layer.stall_cycles_list, layer.ifmap_dram_reads_list,
                   layer.filter_dram_reads_list, layer.core_time_list):
        assert len(values) == 3 and len(set(values)) == 1, values


@pytest.mark.parametrize("filters", [1, 2, 12])
def test_automatic_partition_of_a_depthwise_layer(tmp_path, filters):
    """AUTO finds the fastest split; the other strategies run as well."""
    workload = write_workload(tmp_path, f"DP_conv, 14, 14, 3, 3, 6, {filters}, 1")
    cycles = {}
    for strategy in ("AUTO", "FILTER", "IFMAP", "CONST_DF"):
        reports = run_multicore(tmp_path / strategy, [("COMPUTE", "partition strategy", strategy)],
                                workload=workload)
        assert macs_done(reports) == pytest.approx(12 * 12 * 6 * filters * 3 * 3, rel=1e-9)
        cycles[strategy] = reports["COMPUTE_REPORT"][0]["Total Cycles"]
    by_hand = [run_multicore(tmp_path / "USER", [], [f"0, {split}, matmul, {dataflow}"],
                             workload=workload)["COMPUTE_REPORT"][0]["Total Cycles"]
               for split in ("1, 4", "2, 2", "4, 1") for dataflow in ("ws", "os", "is")]
    assert cycles["AUTO"] == min(by_hand)
    assert all(value >= cycles["AUTO"] for value in cycles.values())


def test_activation_after_a_depthwise_layer(tmp_path):
    """The activation works on the output of all channels."""
    workload = write_workload(tmp_path, DEPTHWISE, "activation, relu")
    reports = run_multicore(tmp_path, [], partition(1, 4, layers=2), workload=workload)
    assert reports["COMPUTE_REPORT"][1]["Total Cycles"] == DEPTHWISE_OUTPUTS / (4 * 4)
    assert reports["TIME_REPORT"][1]["Time (us)"] == pytest.approx(
        operator_time("TPUv4", ["maximum"], (12 * 12 / 4, 6 * 2)))


def test_unknown_layer_type_is_an_error(tmp_path):
    with pytest.raises(AssertionError, match="Unsupported layer type 'dwconv', choose from conv, "
                                             "DP_conv, gemm, activation"):
        run_multicore(tmp_path, [], partition(1, 4),
                      workload=write_workload(tmp_path, "dwconv, 14, 14, 3, 3, 6, 2, 1"))


# ---- Core types ----------------------------------------------------------------------------
# Matmul cores and vector cores are separate hardware. A matmul core is a systolic array
# with a dataflow, for conv and GEMM layers. A vector core is a SIMD unit with no dataflow,
# for activation layers.

@pytest.mark.parametrize("mode", ["CALC", "USER"])
@pytest.mark.parametrize("dataflow", ["ws", "os", "is"])
def test_matmul_cores_in_every_dataflow(tmp_path, dataflow, mode):
    """Matmul cores run conv and GEMM layers in all three dataflows, in both modes."""
    reports = run_multicore(tmp_path, [("INTERFACE", "bandwidth mode", mode)],
                            partition(1, 4, "matmul", dataflow))
    for layer_id, macs in ((0, CONV_MACS), (1, GEMM_MACS)):
        row = reports["COMPUTE_REPORT"][layer_id]
        assert 0 <= row["Stall Cycles"] <= row["Total Cycles"], row
        for column in ("Overall Util %", "Mapping Efficiency %", "Compute Util %"):
            assert 0 < row[column] <= 100 + 1e-9, row
        done = row["Overall Util %"] / 100 * row["Total Cycles"] * (8 * 8) * 4
        assert done == pytest.approx(macs, rel=1e-9), f"layer {layer_id}: {row}"


@pytest.mark.parametrize("layer_id, layer_type", [(0, "conv"), (1, "gemm")])
def test_vector_cores_do_not_run_conv_or_gemm(tmp_path, layer_id, layer_type):
    """Assigning a conv or GEMM layer to vector cores is an error that says why."""
    parts = partition(1, 4)
    parts[layer_id] = f"{layer_id}, 1, 4, vector, ws"
    with pytest.raises(ValueError) as failure:
        run_multicore(tmp_path, [], parts)
    message = str(failure.value)
    assert f"layer {layer_id} is a {layer_type} layer but is assigned to vector cores" in message
    assert "Vector cores run activation layers only" in message


@pytest.mark.parametrize("relu_row", ["2, 1, 4, vector", "2, 1, 4, vector, ws",
                                      "2, 1, 4, matmul, ws"],
                         ids=["no-dataflow", "old-vector-row", "old-matmul-row"])
def test_activation_layers_run_on_vector_cores(tmp_path, relu_row):
    """An activation layer runs on the vector cores, which take no dataflow.

    The partition row of an activation layer needs no dataflow. Rows written for earlier
    versions, which named a unit and a dataflow, still load and give the same result.
    """
    simulator = simulate_multicore(tmp_path, [], partition(1, 4)[:2] + [relu_row])
    assert simulator.partition_obj.get_opt_compute_params(layer_id=2) == ("vector", "")
    reports = read_reports(tmp_path)
    assert [row["Compute Unit"] for row in reports["TIME_REPORT"]] == ["matmul", "matmul", "vector"]
    assert reports["COMPUTE_REPORT"][2]["Total Cycles"] == math.ceil(RELU_ELEMENTS / (4 * 4))


def test_vector_cores_need_only_a_simd_length(tmp_path):
    """A vector core is configured by 'SIMD Length' alone.

    Earlier configs also carry 'Vector Dim' and 'Vector Default Dataflow'. They are read
    without error and change nothing.
    """
    plain = run_multicore(tmp_path / "plain", [], partition(1, 4))
    old_keys = run_multicore(tmp_path / "old", [("COMPUTE", "vector dim", 32),
                                                ("COMPUTE", "vector default dataflow", "os")],
                             partition(1, 4))
    assert old_keys == plain


@pytest.mark.parametrize("missing, message", [
    ("vector core present", "Layer 2 is an activation layer and needs vector cores"),
    ("matmul core present", "Layer 0 is a conv or GEMM layer and needs matmul cores"),
])
def test_a_layer_needs_its_kind_of_core(tmp_path, missing, message):
    """A workload with a layer that the configured cores cannot run stops with the reason."""
    with pytest.raises(ValueError, match=message):
        run_multicore(tmp_path, [("COMPUTE", missing, "False"),
                                 ("COMPUTE", "partition strategy", "AUTO")])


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


def test_activation_layers_can_follow_each_other(tmp_path):
    """An activation keeps the shape of its input, so another activation can follow it."""
    workload = write_workload(tmp_path, "gemm, 24, 16, 18", "activation, relu", "activation, tanh")
    reports = run_multicore(tmp_path, [("COMPUTE", "partition strategy", "AUTO")],
                            workload=workload)
    cycles = [row["Total Cycles"] for row in reports["COMPUTE_REPORT"][1:]]
    assert cycles == [math.ceil(RELU_ELEMENTS / (4 * 4))] * 2


def test_activation_cannot_be_the_first_layer(tmp_path):
    workload = write_workload(tmp_path, "activation, relu", "gemm, 24, 16, 18")
    with pytest.raises(ValueError, match="has to start with a conv or GEMM layer"):
        run_multicore(tmp_path, [("COMPUTE", "partition strategy", "AUTO")], workload=workload)


# ---- Time on TPU hardware -------------------------------------------------------------------
# TIME_REPORT.csv is always written. It uses the TPU latency models that ship with scalesim:
# the linear model for matmul cores, the operator models for vector cores.

def operator_time(generation, operators, shape):
    models = load_models(generation_model_dir(generation))
    return sum(models[name].predict_shape(shape) for name in operators)


def test_time_report_uses_the_tpuv4_models_by_default(tmp_path):
    """Without a 'Time Model' in the config, every layer is timed with the TPUv4 models."""
    simulator = simulate_multicore(tmp_path, [], partition(1, 4),
                                   remove=[("GENERAL", "time model")])
    report = harness.read_report(tmp_path / "traces" / "TIME_REPORT.csv")
    assert report.header == TIME_HEADER
    rows = report.records()
    assert [row["LayerID"] for row in rows] == [0, 1, 2]
    assert [row["Time Model"] for row in rows] == [
        "TPUv4 linear model", "TPUv4 linear model", "TPUv4 operator models: maximum"]
    assert [row["Cores Used"] for row in rows] == [4, 4, 4]
    assert all(row["Time (us)"] > 0 for row in rows)
    assert simulator.config_obj.get_time_model() == "TPUv4"

    # ReLU: each of the 4 vector cores gets 6 of the 24 rows of the 24 x 16 tensor
    assert rows[2]["Time (us)"] == pytest.approx(operator_time("TPUv4", ["maximum"], (6, 16)))


@pytest.mark.parametrize("generation, linear_model", [("TPUv4", tpuv4_linear_model),
                                                      ("TPUv6e", tpuv6e_linear_model)])
def test_layer_time_is_the_time_of_its_slowest_core(tmp_path, generation, linear_model):
    """Each core is timed for its own part of the layer; the cores work in parallel.

    Three cores split 28 filters into parts of 10, 10 and 8. On the 8-column arrays the
    parts of 10 need a second pass, so those cores take longer than the third one.
    """
    workload = write_workload(tmp_path, "conv, 10, 10, 3, 3, 6, 28, 1", "gemm, 24, 28, 18",
                              "activation, relu")
    simulator = simulate_multicore(tmp_path, [cores(3), ("GENERAL", "time model", generation)],
                                   partition(1, 3), workload=workload)
    rows = read_reports(tmp_path)["TIME_REPORT"]

    for layer_id, (input_rows, window) in enumerate([(8 * 8, 3 * 3 * 6), (24, 18)]):
        layer = simulator.single_layer_objects_list[layer_id]
        cycles = layer.total_cycles_list
        assert cycles[0] == cycles[1] > cycles[2], cycles
        core_times = [linear_model(core_cycles, 1, 1, 1, input_rows, filters, window)
                      for core_cycles, filters in zip(cycles, (10, 10, 8))]
        assert layer.core_time_list == pytest.approx(core_times)
        assert core_times[0] > core_times[2]
        assert rows[layer_id]["Time (us)"] == pytest.approx(max(core_times))
        assert rows[layer_id]["Time Model"] == f"{generation} linear model"

    # ReLU: each core gets 8 of the 24 rows of the 24 x 28 tensor
    assert rows[2]["Time (us)"] == pytest.approx(operator_time(generation, ["maximum"], (8, 28)))


def test_time_model_generations_differ_and_unknown_ones_are_rejected(tmp_path):
    v4 = run_multicore(tmp_path / "v4", [("GENERAL", "time model", "TPUv4")], partition(1, 4))
    v6e = run_multicore(tmp_path / "v6e", [("GENERAL", "time model", "TPUv6e")], partition(1, 4))
    assert v4["COMPUTE_REPORT"] == v6e["COMPUTE_REPORT"], "the time model must not change cycles"
    for before, after in zip(v4["TIME_REPORT"], v6e["TIME_REPORT"]):
        assert before["Time (us)"] != after["Time (us)"]
    with pytest.raises(AssertionError, match="Invalid time model: TPUv9"):
        run_multicore(tmp_path / "bad", [("GENERAL", "time model", "TPUv9")], partition(1, 4))


@pytest.mark.parametrize("activation, operators", [
    ("relu", ["maximum"]),
    ("tanh", ["tanh"]),
    ("batch_norm", ["batch_norm_training"]),
    ("softmax", ["reduce", "subtract", "exponential", "reduce", "divide"]),
])
def test_every_activation_has_a_time(tmp_path, activation, operators):
    """Each supported activation is timed by the TPU operator models it is made of."""
    workload = write_workload(tmp_path, "gemm, 24, 16, 18", f"activation, {activation}")
    rows = run_multicore(tmp_path, [cores(2), ("COMPUTE", "partition strategy", "AUTO")],
                         workload=workload)["TIME_REPORT"]
    assert rows[1]["Compute Unit"] == "vector"
    assert rows[1]["Time Model"] == "TPUv4 operator models: " + " + ".join(operators)
    assert rows[1]["Time (us)"] == pytest.approx(operator_time("TPUv4", operators, (12, 16)))


# ---- Settings that used to be ignored ------------------------------------------------------

def test_sram_size_and_user_bandwidth_are_used(tmp_path):
    """USER mode runs, and the per-core SRAM size from the config changes the result.

    USER mode used to stop with an AttributeError, and the SRAM sizes in the config file
    were read but not stored, so every run used 1 kB buffers.
    """
    operands = ("ifmap", "filter", "ofmap")
    user = [cores(1), ("INTERFACE", "bandwidth mode", "USER")]
    user += [("INTERFACE", f"per core user {operand} buf interface bw (words/cycle)", 4)
             for operand in operands]
    tight, roomy = (run_multicore(tmp_path / f"{size}kB", user
                                  + [("MEMORY", f"per core {operand} sram size kb", size)
                                     for operand in operands], partition(1, 1))["COMPUTE_REPORT"]
                    for size in (1, 16))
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
