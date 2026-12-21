"""
Helper APIs around a run: the report loader and the totals of the scalesim object.
"""

import contextlib
import io

import pytest

import sim_harness as harness
from scalesim.scale_config import scale_config
from scalesim.scale_sim import scalesim
from scalesim.utilities.scalesim_report import ScalesimReport
from sim_cases import INVARIANT_CASES

CASE = next(c for c in INVARIANT_CASES if c.name == "ws-USER-conv")


@pytest.mark.parametrize("case", [CASE], ids=[CASE.name])
def test_report_loader_reads_all_three_reports(case, simulate):
    """ScalesimReport keeps the detail report in details_df (issue #145).

    Reported by codingMMax: load_detail_report_data() stored it in bandwidths_df, so the
    detail getters had nothing to read and the bandwidth report was overwritten.
    """
    result = simulate(case)
    compute = result.records("COMPUTE_REPORT.csv")
    detail = result.records("DETAILED_ACCESS_REPORT.csv")
    report = ScalesimReport()
    report.load_data(data_dir=str(result.out_dir.parent), run_name=case.name)
    assert "Avg IFMAP SRAM BW" in report.bandwidths_df.columns
    assert "SRAM IFMAP Reads" in report.details_df.columns
    assert report.get_sram_ifmap_reads_all_layer() == [row["SRAM IFMAP Reads"] for row in detail]
    assert report.get_sram_ifmap_reads_single_layer(1) == detail[1]["SRAM IFMAP Reads"]
    assert report.get_compute_cycles_all_layer() == [row["Total Cycles"] for row in compute]
    assert report.get_total_cycles_single_layer(2) == compute[2]["Total Cycles"]


def test_get_total_cycles_adds_up_the_layers(tmp_path):
    """scalesim.get_total_cycles() returns the sum of the layers' Total Cycles."""
    config_path = tmp_path / "config.cfg"
    with open(config_path, "w", encoding="utf-8") as handle:
        CASE.effective_config().write(handle)
    with contextlib.redirect_stdout(io.StringIO()):
        sim = scalesim(save_disk_space=True, verbose=False, config=str(config_path),
                       topology=str(harness.REPO_ROOT / CASE.topology),
                       layout=str(harness.REPO_ROOT / CASE.layout))
        sim.run_scale(top_path=str(tmp_path / "out"))
    compute = harness.read_report(tmp_path / "out" / CASE.name / "COMPUTE_REPORT.csv").records()
    assert sim.get_total_cycles() == sum(row["Total Cycles"] for row in compute)


SHIPPED_CONFIGS = sorted(p.name for p in (harness.REPO_ROOT / "configs").glob("*.cfg"))


@pytest.mark.parametrize("name", SHIPPED_CONFIGS)
def test_every_shipped_config_loads(name):
    """Each file in configs/ is read without error.

    configs/eyeriss.cfg has no [layout] section (it predates the layout feature) and used to
    stop with "No section: 'layout'". The section is optional: without it there is no custom
    layout.
    """
    config = scale_config()
    with contextlib.redirect_stdout(io.StringIO()):
        config.read_conf_file(str(harness.REPO_ROOT / "configs" / name))
    assert config.valid_conf_flag
    if name == "eyeriss.cfg":
        assert not config.using_ifmap_custom_layout and not config.using_filter_custom_layout


# ---- Layers given as a list of values (issue #40) ---------------------------------------

CONV_VALUES = [16, 8, 3, 3, 4, 6, 1, 1, 1, 1]   # IFMAP h, w; filter h, w; channels; filters;
                                                 # stride h, w; sparsity ratio N, M


def test_layer_from_a_list_of_values_keeps_every_value():
    """load_layer_params_from_list(name, values) stores the values as given (issue #40).

    Reported by AnandS09: append_topo_arrays() started at the second element, because callers
    were expected to repeat the layer name at the front of the list. A list of values alone
    lost its first value, the IFMAP height, and every other value moved one place.
    """
    from scalesim.topology_utils import topologies
    topo = topologies()
    topo.load_layer_params_from_list("conv1", CONV_VALUES)
    assert topo.topo_arrays == [["conv1", *CONV_VALUES]]
    assert topo.get_num_layers() == 1
    topo.topo_calc_hyperparams()
    assert topo.layers_calculated_hyperparams[0][:3] == [14, 6, 14 * 6 * 3 * 3 * 4 * 6]


def test_layer_list_that_starts_with_the_name_still_loads():
    """Callers written for the earlier convention, name first, get the same layer."""
    from scalesim.topology_utils import topologies
    topo = topologies()
    topo.load_layer_params_from_list("conv1", ["conv1", *CONV_VALUES])
    assert topo.topo_arrays == [["conv1", *CONV_VALUES]]


@pytest.mark.parametrize("topology, gemm", [("test/data/conv_small.csv", False),
                                            ("test/data/gemm_small.csv", True)])
def test_topology_files_load_as_before(topology, gemm):
    """Reading a topology file gives each row's own values, in the file's order."""
    from scalesim.topology_utils import topologies
    path = harness.REPO_ROOT / topology
    topo = topologies()
    topo.load_arrays(topofile=str(path), mnk_inputs=gemm)
    rows = [line.strip().rstrip(",").split(",") for line in path.read_text().splitlines()[1:]
            if line.strip()]
    assert [entry[0] for entry in topo.topo_arrays] == [row[0].strip() for row in rows]
    for entry, row in zip(topo.topo_arrays, rows):
        values = [int(value) for value in row[1:]]
        if gemm:       # M, N, K -> IFMAP M x K, filter 1 x K, 1 channel, N filters
            m, n, k = values[:3]
            assert entry[1:9] == [m, k, 1, k, 1, n, 1, 1]
        else:          # the single stride applies to both directions
            assert entry[1:9] == values[:7] + [values[6]]
