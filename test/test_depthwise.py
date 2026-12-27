"""
Depth-wise convolutions, requested by AnandS09 in issue #9. A row with "DP" in its name is one
layer whose channels run one after the other. Each channel has its own filters.

The general checks of test_invariants.py run on depth-wise layers as well (see sim_cases.py).
"""

import dataclasses

import numpy as np
import pytest

import sim_harness as harness
from scalesim.scale_config import scale_config
from scalesim.simulator import simulator
from scalesim.topology_utils import topologies
from sim_cases import INVARIANT_CASES

HEADER = ("Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, Channels, "
          "Num Filter, Strides,\n")
IFMAP_H, IFMAP_W, FILTER, CHANNELS, FILTERS = 11, 9, 3, 5, 2
OFMAP_PX = (IFMAP_H - FILTER + 1) * (IFMAP_W - FILTER + 1)

DATAFLOWS = ("ws", "os", "is")
TOPOLOGIES = harness.REPO_ROOT / "topologies/conv_nets"
MOBILENETS = ("mobilenet.csv", "mobilnet_paper.csv", "mobilnet_4k.csv")


def run_both(tmp_path, dataflow, mode, extra=()):
    """Results of a depth-wise layer, and of an ordinary layer that is one of its channels."""
    results = []
    for name, channels in (("DP_layer", CHANNELS), ("one_channel", 1)):
        topology = tmp_path / f"{name}.csv"
        topology.write_text(HEADER + f"{name}, {IFMAP_H}, {IFMAP_W}, {FILTER}, {FILTER}, "
                                     f"{channels}, {FILTERS}, 1,\n", encoding="utf-8")
        case = harness.SimCase(name=name, config="test/data/base.cfg", topology=str(topology),
                               overrides=(("architecture_presets", "Dataflow", dataflow),
                                          ("run_presets", "InterfaceBandwidth", mode)) + extra)
        results.append(harness.run_case(case, tmp_path))
    return results


def only_row(result, report):
    rows = result.records(report)
    assert len(rows) == 1, f"{report} has {len(rows)} rows for one layer"
    return rows[0]


@pytest.mark.parametrize("dataflow", DATAFLOWS)
def test_one_layer_takes_the_cycles_of_all_its_channels(tmp_path, dataflow):
    """Without stalls, cycles and SRAM accesses are those of one channel times the channels."""
    layer, channel = run_both(tmp_path, dataflow, "CALC")
    assert [folder.name for folder in layer.layer_dirs()] == ["layer0"]

    row, one = only_row(layer, "COMPUTE_REPORT.csv"), only_row(channel, "COMPUTE_REPORT.csv")
    assert row["Total Cycles"] == CHANNELS * one["Total Cycles"]
    for column in ("Overall Util %", "Mapping Efficiency %", "Compute Util %"):
        assert row[column] == pytest.approx(one[column], rel=1e-12), column

    row, one = (only_row(result, "DETAILED_ACCESS_REPORT.csv") for result in (layer, channel))
    for column in ("SRAM IFMAP Reads", "SRAM Filter Reads", "SRAM OFMAP Writes"):
        assert row[column] == CHANNELS * one[column], column


@pytest.mark.parametrize("dataflow", DATAFLOWS)
def test_channels_run_one_after_the_other_at_their_own_addresses(tmp_path, dataflow):
    """The SRAM traces repeat the ones of a single channel, at the addresses of each channel."""
    def address_in_layer(operand, addr, channel):
        if operand == "IFMAP":          # height, width, channel
            return addr * CHANNELS + channel
        if operand == "FILTER":         # filters of the first channel, of the second one, ...
            return addr + channel * FILTERS * FILTER * FILTER
        pixel, filt = np.divmod(addr, FILTERS)
        return pixel * CHANNELS * FILTERS + channel * FILTERS + filt

    layer, channel = run_both(tmp_path, dataflow, "CALC")
    cycles = only_row(channel, "COMPUTE_REPORT.csv")["Total Cycles"]
    offsets = {"IFMAP": 0, "FILTER": 10000000, "OFMAP": 20000000}       # as in base.cfg
    sizes = {"IFMAP": IFMAP_H * IFMAP_W * CHANNELS, "FILTER": FILTER ** 2 * CHANNELS * FILTERS,
             "OFMAP": OFMAP_PX * CHANNELS * FILTERS}

    for operand, offset in offsets.items():
        name = f"{operand}_SRAM_TRACE.csv"
        one = harness.load_trace(channel.out_dir / "layer0" / name)
        expected = []
        for index in range(CHANNELS):
            part = one.copy()
            part[:, 0] += index * cycles
            used = part[:, 1:] != -1
            part[:, 1:][used] = offset + address_in_layer(operand, one[:, 1:][used] - offset, index)
            expected.append(part)
        trace = harness.load_trace(layer.out_dir / "layer0" / name)
        assert np.array_equal(trace, np.concatenate(expected)), name
        # All elements of the operand are used, and nothing else
        addresses = np.unique(trace[:, 1:])
        assert np.array_equal(addresses[addresses != -1], offset + np.arange(sizes[operand])), name


@pytest.mark.parametrize("sram_kb", ["1", "64"])
@pytest.mark.parametrize("dataflow", DATAFLOWS)
def test_each_channel_is_prefetched_on_its_own(tmp_path, dataflow, sram_kb):
    """In USER mode, a channel reads the same from DRAM as if it were alone.

    A miss makes the prefetcher go around its list of addresses. With the addresses of all
    channels in one list, a miss would read the other channels from DRAM as well. The first data
    of a channel is read while the channel before is running, if the DRAM interface is free.
    """
    small = tuple(("architecture_presets", key, sram_kb) for key in ("IfmapSramSzkB",
                                                                     "FilterSramSzkB"))
    layer, channel = run_both(tmp_path, dataflow, "USER", small)
    row, one = (only_row(result, "DETAILED_ACCESS_REPORT.csv") for result in (layer, channel))
    for column in ("DRAM IFMAP Reads", "DRAM Filter Reads"):
        assert row[column] == CHANNELS * one[column], column

    row, one = only_row(layer, "COMPUTE_REPORT.csv"), only_row(channel, "COMPUTE_REPORT.csv")
    assert CHANNELS * one["Total Cycles"] <= row["Total Cycles"] \
        <= CHANNELS * one["Total Cycles (incl. prefetch)"]


def test_a_channel_waits_for_its_data(tmp_path):
    """With a slow DRAM interface, the layer is stalled at the start of each channel."""
    layer, channel = run_both(tmp_path, "ws", "USER",
                              (("architecture_presets", "Bandwidth", "1"),))
    row, one = only_row(layer, "COMPUTE_REPORT.csv"), only_row(channel, "COMPUTE_REPORT.csv")
    assert row["Stall Cycles"] > CHANNELS * one["Stall Cycles"]


def test_time_model_counts_the_layer_once(tmp_path):
    """The fixed part of the TPU time model applies to a layer, not to each channel."""
    layer, channel = run_both(tmp_path, "ws", "CALC",
                              (("run_presets", "TimeLinearModel", "TPUv4"),))
    time, one = (only_row(result, "TIME_REPORT.csv")["Time (us)"] for result in (layer, channel))
    assert one <= time < CHANNELS * one


def test_layer_dimensions(tmp_path):
    """The topology has the size of the whole layer. The mapping dimensions are per channel."""
    topology = tmp_path / "dw.csv"
    topology.write_text(HEADER + "conv, 11, 9, 3, 3, 5, 2, 1,\nDP_conv, 11, 9, 3, 3, 5, 2, 1,\n",
                        encoding="utf-8")
    topo = topologies()
    topo.load_arrays(str(topology))
    topo.topo_calc_hyperparams()
    assert topo.get_layer_names() == ["conv", "DP_conv"]
    assert [topo.get_layer_num_groups(layer) for layer in (0, 1)] == [1, 5]
    assert [topo.get_layer_window_size(layer) for layer in (0, 1)] == [45, 9]
    assert [topo.get_layer_num_ofmap_px(layer) for layer in (0, 1)] == [126, 630]
    assert [topo.get_layer_mac_ops(layer) for layer in (0, 1)] == [126 * 45, 630 * 9]
    assert topo.get_spatiotemporal_dims(layer_id=0, df="ws") == (45, 2, 63)
    assert topo.get_spatiotemporal_dims(layer_id=1, df="ws") == (9, 2, 63)

    # With several jobs, the longest layers start first
    config = scale_config()
    config.read_conf_file(str(harness.REPO_ROOT / "test/data/base.cfg"))
    sim = simulator()
    sim.conf, sim.topo = config, topo
    assert sim.estimate_cycles(1) == 5 * 2 * (63 + 2 * 8 + 4)       # 5 channels, 2 folds each


@pytest.mark.parametrize("dataflow", DATAFLOWS)
@pytest.mark.parametrize("mode", ["USER", "CALC"])
def test_depthwise_layer_in_a_gemm_file(tmp_path, dataflow, mode):
    """In a GEMM file, a depth-wise layer is a batch of GEMMs, one per channel.

    Such a row comes from StableHLO models that have dense layers as well.
    """
    reports = []
    for name, row, gemm, header in (
            ("gemm", f"DP_layer, 1, {FILTERS}, 9, {CHANNELS},\n", True, "Layer, M, N, K, batch,\n"),
            ("conv", f"DP_layer, 3, 3, 3, 3, {CHANNELS}, {FILTERS}, 1,\n", False, HEADER)):
        topology = tmp_path / f"{name}.csv"
        topology.write_text(header + row, encoding="utf-8")
        case = harness.SimCase(name=name, config="test/data/base.cfg", topology=str(topology),
                               gemm=gemm, overrides=(
                                   ("architecture_presets", "Dataflow", dataflow),
                                   ("run_presets", "InterfaceBandwidth", mode)))
        result = harness.run_case(case, tmp_path)
        reports.append([result.records(f"{report}.csv") for report in (
            "COMPUTE_REPORT", "BANDWIDTH_REPORT", "DETAILED_ACCESS_REPORT")])
    assert reports[0] == reports[1]


def test_custom_layout_has_one_row_per_layer(tmp_path):
    """A depth-wise layer needs one row of the layout file, like any other layer."""
    case = next(c for c in INVARIANT_CASES if c.name == "layout-os-USER-depthwise")
    rows = harness.run_case(case, tmp_path).records("COMPUTE_REPORT.csv")
    default = harness.run_case(dataclasses.replace(case, name="default", overrides=tuple(
        entry for entry in case.overrides if entry[0] != "layout")), tmp_path)
    for row, plain in zip(rows, default.records("COMPUTE_REPORT.csv")):
        compute_cycles = row["Total Cycles"] - row["Stall Cycles"]
        assert compute_cycles == plain["Total Cycles"] - plain["Stall Cycles"]


@pytest.mark.parametrize("name", MOBILENETS)
def test_mobilenet_files(name):
    """All 13 depth-wise layers are marked, and each layer reads the channels that the one before
    has written. The depth-wise layers have about 3% of the MACs, as in the MobileNet paper."""
    topo = topologies()
    topo.load_arrays(str(TOPOLOGIES / name))
    topo.topo_calc_hyperparams()
    layers = range(topo.get_num_layers())
    depthwise = [layer for layer in layers if topo.get_layer_num_groups(layer) > 1]
    assert depthwise == list(range(1, 27, 2))
    written = 3
    for layer in layers:
        assert topo.get_layer_num_channels(layer) == written, topo.get_layer_name(layer)
        written = topo.get_layer_num_filters(layer) * topo.get_layer_num_groups(layer)
    share = sum(topo.get_layer_mac_ops(layer) for layer in depthwise) / topo.get_all_mac_ops()
    assert 0.02 < share < 0.04
