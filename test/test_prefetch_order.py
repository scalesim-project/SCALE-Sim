"""
The order in which the read buffers fetch an operand from the DRAM in USER mode.

A read buffer fetches ahead, so it has to fetch the addresses in the order in which the array uses
them. If the two orders differ, an address that the array needs is not in the buffer, and the buffer
goes through the rest of the operand to find it. This gives stalls and DRAM reads that the layer
does not need.
"""

import numpy as np
import pytest

import sim_harness as harness

CONV_HEADER = ("Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, Channels, "
               "Num Filter, Strides, Sparsity,\n")
GEMM_HEADER = "Layer Name, M, N, K,\n"
SPARSE = (("sparsity", "SparsitySupport", "true"),)
SPARSE_ROWS = SPARSE + (("sparsity", "OptimizedMapping", "true"),)

# name -> (row, settings). Every operand takes several folds in every dataflow, and some folds do
# not use the whole array.
LAYERS = {
    "gemm": ("gemm, 21, 27, 19,", ()),
    "conv": ("conv, 9, 9, 3, 3, 3, 12, 1, 1:1,", ()),
    "uneven_stride": ("conv, 8, 10, 3, 3, 4, 12, 2, 1:1,", ()),
    "depthwise": ("DP_conv, 8, 9, 3, 3, 3, 10, 1, 1:1,", ()),
    "sparse": ("conv, 9, 9, 3, 3, 8, 12, 1, 2:4,", SPARSE),
    "sparse_rows": ("conv, 9, 9, 3, 3, 8, 12, 1, 1:4,", SPARSE_ROWS),
}
RUNS = [(layer, dataflow) for layer in LAYERS for dataflow in ("ws", "is", "os")
        if dataflow == "ws" or not layer.startswith("sparse")]     # sparsity is ws only


def run(tmp_path, row, dataflow, sram_kb, settings=(), bandwidth=10):
    topology = tmp_path / "topology.csv"
    gemm = row.startswith("gemm")
    topology.write_text((GEMM_HEADER if gemm else CONV_HEADER) + row + "\n", encoding="utf-8")
    presets = "architecture_presets"
    case = harness.SimCase(
        name=f"{dataflow}-{sram_kb}kB", config="test/data/base.cfg", topology=str(topology),
        gemm=gemm, overrides=((presets, "Dataflow", dataflow), (presets, "ArrayHeight", "8"),
                              (presets, "ArrayWidth", "8"),
                              (presets, "IfmapSramSzkB", str(sram_kb)),
                              (presets, "FilterSramSzkB", str(sram_kb)),
                              (presets, "Bandwidth", str(bandwidth)),
                              ("run_presets", "InterfaceBandwidth", "USER")) + settings)
    return harness.run_case(case, tmp_path)


def addresses(result, trace_name):
    """All the addresses in a trace file, in the order of the trace."""
    trace = harness.load_trace(result.layer_dirs()[0] / trace_name)[:, 1:].ravel()
    return trace[trace != -1]


def first_uses(trace):
    """The different addresses, in the order in which each of them appears first."""
    _, positions = np.unique(trace, return_index=True)
    return trace[np.sort(positions)]


@pytest.mark.parametrize("layer, dataflow", RUNS)
def test_operands_are_fetched_in_the_order_of_their_use(tmp_path, layer, dataflow):
    """With an SRAM that holds the whole operand, the DRAM trace is the fetch order itself."""
    row, settings = LAYERS[layer]
    result = run(tmp_path, row, dataflow, 64, settings)
    for operand in ("IFMAP", "FILTER"):
        used = first_uses(addresses(result, f"{operand}_SRAM_TRACE.csv"))
        fetched = first_uses(addresses(result, f"{operand}_DRAM_TRACE.csv"))
        np.testing.assert_array_equal(fetched, used, err_msg=f"{operand} is fetched in another "
                                                             "order than it is used")


@pytest.mark.parametrize("row, settings, dataflow", [
    ("gemm, 64, 64, 64,", (), "ws"), ("gemm, 64, 64, 64,", (), "is"),
    ("gemm, 64, 64, 64,", (), "os"), ("gemm, 200, 20, 20,", (), "is"),
    ("conv, 12, 12, 3, 3, 16, 24, 1, 1:1,", (), "ws"),
    ("conv, 12, 12, 3, 3, 16, 24, 1, 1:1,", (), "is"),
    ("conv, 12, 12, 3, 3, 16, 24, 1, 1:1,", (), "os"),
    ("conv, 12, 12, 3, 3, 16, 24, 1, 2:4,", SPARSE, "ws"),
    ("conv, 12, 12, 3, 3, 16, 24, 1, 1:4,", SPARSE_ROWS, "ws")])
def test_a_small_sram_does_not_fetch_data_more_often_than_it_is_used(tmp_path, row, settings,
                                                                     dataflow):
    """The operands do not fit in the 1 kB SRAMs, so the buffers fetch parts of them again. But
    each use of an address needs one fetch at most.

    With the wrong order, the 64x64x64 GEMM read its filter 57 times in the os dataflow, where 8
    times are enough.
    """
    result = run(tmp_path, row, dataflow, 1, settings)
    for operand in ("IFMAP", "FILTER"):
        num_used = addresses(result, f"{operand}_SRAM_TRACE.csv").size
        num_fetched = addresses(result, f"{operand}_DRAM_TRACE.csv").size
        assert num_fetched <= num_used + 1024, operand      # + what is left in the SRAM at the end


@pytest.mark.parametrize("dataflow", ["ws", "os"])
def test_a_larger_sram_does_not_need_more_dram_reads(tmp_path, dataflow):
    """The IFMAP has 4096 words. It is larger than half of these SRAMs, but smaller than the whole
    SRAM. The buffer has to replace only the rest of it (reported in issue #26).

    When it fetched half an SRAM each time, 7 kB needed 211,456 reads and 4 kB only 32,768.
    """
    reads = {}
    for sram_kb in (4, 5, 6, 7):
        result = run(tmp_path, "gemm, 64, 64, 64,", dataflow, sram_kb, bandwidth=4)
        reads[sram_kb] = result.records("DETAILED_ACCESS_REPORT.csv")[0]["DRAM IFMAP Reads"]
    # + one refill at most, because the refills do not end with the operand
    assert max(reads.values()) <= reads[4] + 2048, reads


@pytest.mark.parametrize("dataflow", ["ws", "is", "os"])
def test_enough_bandwidth_gives_no_stalls(tmp_path, dataflow):
    """The array uses 8 IFMAP and 8 filter words per cycle at most, and the DRAM gives 10."""
    result = run(tmp_path, "gemm, 64, 64, 64,", dataflow, 1)
    assert result.records("COMPUTE_REPORT.csv")[0]["Stall Cycles"] == 0
