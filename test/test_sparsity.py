"""
The weights that a sparse layer reads. The expected weights come from the sparsity pattern
(sim_harness.stored_weights), not from the traces.

0 is the address of a weight if FilterOffset is 0, so the simulator must not take it for a weight that
sparsity removes.
"""

import pytest

import sim_harness as harness
from sim_cases import BASE_CONFIG, CUSTOM_LAYOUTS

LAYOUT_HEADER = (harness.REPO_ROOT / harness.DEFAULT_LAYOUT).read_text(encoding="utf-8").splitlines()[0]
LAYOUT = "2,2,1,1,4,2,1,2,0,4,5,3,3,2,1,0,4,5,6,7"
BLOCK_SIZE, SEED = 4, 1
SETUP = (("run_presets", "InterfaceBandwidth", "USER"),
         ("architecture_presets", "Dataflow", "ws"),
         ("architecture_presets", "Bandwidth", "3"),
         ("architecture_presets", "IfmapOffset", "7000000"),
         ("sparsity", "SparsitySupport", "True"),
         ("sparsity", "BlockSize", str(BLOCK_SIZE)),
         ("sparsity", "RandomNumberGeneratorSeed", str(SEED)))


def run_layer(folder, layer, filter_offset, row_wise, custom_layout):
    """Simulate one layer. Returns its reports, and its traces with addresses from the start of the filter."""
    folder.mkdir()
    (folder / "topology.csv").write_text(
        f"Layer,IH,IW,FH,FW,C,N,S,Sparsity,\n{','.join(map(str, layer))},\n", encoding="utf-8")
    (folder / "layout.csv").write_text(f"{LAYOUT_HEADER}\n{layer[0]},{LAYOUT},\n", encoding="utf-8")
    result = harness.run_case(harness.SimCase(
        name="sparse", config=BASE_CONFIG, topology=str(folder / "topology.csv"),
        layout=str(folder / "layout.csv"),
        overrides=(CUSTOM_LAYOUTS if custom_layout else ()) + SETUP + (
            ("architecture_presets", "FilterOffset", str(filter_offset)),
            ("sparsity", "OptimizedMapping", str(row_wise)))), folder)
    reports = {path.name: path.read_text(encoding="utf-8") for path in result.out_dir.glob("*.csv")}
    traces = {}
    for path in sorted(result.layer_dirs()[0].glob("*.csv")):
        trace = harness.load_trace(path)
        if path.name.startswith("FILTER"):
            addresses = trace[:, 1:]
            addresses[addresses != -1] -= filter_offset
        traces[path.name] = trace.tolist()
    return result, reports, traces


@pytest.mark.parametrize("custom_layout", [False, True], ids=["no-layout", "layout"])
@pytest.mark.parametrize("row_wise", [False, True], ids=["layer-wise", "row-wise"])
@pytest.mark.parametrize("layer", [
    # name, IFMAP height and width, filter height and width, channels, filters, stride, sparsity
    ("conv", 9, 9, 3, 3, 8, 8, 1, "2:4"),
    ("DP_layer", 9, 9, 3, 3, 8, 8, 1, "2:4"),
    # The weight at address 0 is the only one in the last row of the compressed filter
    ("one-filter", 6, 6, 2, 2, 1, 1, 1, "2:4"),
    ("DP_one-filter", 6, 6, 2, 2, 5, 1, 1, "2:4"),
    ("DP_one-weight", 6, 6, 1, 1, 5, 1, 1, "1:2"),
], ids=lambda layer: layer[0])
def test_sparse_layer_reads_the_weights_that_are_kept(tmp_path, layer, row_wise, custom_layout):
    """All of them, no others, and the filter offset changes nothing but the addresses."""
    name, _, _, height, width, channels, filters, _, ratio = layer
    depthwise = name.startswith("DP")
    expected = harness.stored_weights(
        height * width * (1 if depthwise else channels), filters, channels if depthwise else 1,
        tuple(map(int, ratio.split(":"))), BLOCK_SIZE if row_wise else None, SEED)
    assert 0 in expected

    runs = {}
    for offset in (10000000, 0):
        result, reports, traces = run_layer(tmp_path / str(offset), layer, offset, row_wise, custom_layout)
        for memory in ("SRAM", "DRAM"):
            words = [word for row in traces[f"FILTER_{memory}_TRACE.csv"] for word in row[1:] if word != -1]
            assert set(words) == expected, f"{memory}, FilterOffset {offset}"
        assert result.records("DETAILED_ACCESS_REPORT.csv")[0]["DRAM Filter Reads"] == len(expected)
        runs[offset] = (reports, traces)
    assert runs[0] == runs[10000000]
