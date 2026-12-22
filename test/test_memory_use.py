"""
Memory use of a run (issues #53 and #69).

The operand, demand and trace matrices of a large layer take tens of gigabytes, and they used to be
kept until the end of the run. Now the demand is generated in windows of consecutive cycles, the
traces are written to their files window by window, and a layer frees its matrices when it is done.
These tests check that

- the outputs do not depend on where one window ends and the next one starts,
- the traces reach the files while the layer is still running,
- the peak memory does not grow with the number of cycles or the number of layers.
"""

import filecmp
import io
import tracemalloc

import numpy as np
import pytest

import sim_harness as harness
from scalesim.compute import demand_stream as demand_module
from scalesim.compute.demand_stream import address_matrix, demand_fold, prefetch_order
from scalesim.memory import trace_store as trace_module
from scalesim.memory.trace_store import trace_store
from sim_cases import INVARIANT_CASES

PRESETS = "architecture_presets"


def use_small_windows(monkeypatch, elems):
    monkeypatch.setattr(demand_module, "WINDOW_ELEMS", elems)
    monkeypatch.setattr(trace_module, "BLOCK_ELEMS", elems)


# ---- Outputs ------------------------------------------------------------------------------

@pytest.mark.parametrize("case", INVARIANT_CASES, ids=lambda case: case.name)
def test_outputs_do_not_depend_on_the_window_size(case, tmp_path, monkeypatch):
    """Reports and traces are the same, byte by byte, with windows of a few cycles."""
    whole = harness.run_case(case, tmp_path / "whole").out_dir
    use_small_windows(monkeypatch, 40)
    windows = harness.run_case(case, tmp_path / "windows").out_dir

    names = sorted(str(path.relative_to(whole)) for path in whole.rglob("*.csv"))
    assert any("TRACE" in name for name in names)
    assert names == sorted(str(path.relative_to(windows)) for path in windows.rglob("*.csv"))
    _, different, errors = filecmp.cmpfiles(whole, windows, names, shallow=False)
    assert not different and not errors, f"differ: {different}, not readable: {errors}"


def naive_demand(block, width, prefix, suffix, skew, flip):
    """The demand of a fold as one matrix, built entry by entry."""
    block = block[::-1] if flip else block
    rows = prefix + block.shape[0] + suffix
    out = np.full((rows + (width - 1 if skew else 0), width), -1)
    for row in range(block.shape[0]):
        for col in range(block.shape[1]):
            out[prefix + row + (col if skew else 0), col] = block[row, col]
    return out


def test_every_window_of_a_fold():
    """demand_fold gives the right rows for every start and stop."""
    block = np.arange(1, 13).reshape(4, 3)
    for skew in (False, True):
        for flip in (False, True):
            for prefix, suffix, width in ((0, 0, 3), (2, 1, 3), (1, 4, 5)):
                expected = naive_demand(block, width, prefix, suffix, skew, flip)
                fold = demand_fold(block, width, prefix, suffix, skew, flip)
                assert fold.num_rows == expected.shape[0]
                for start in range(fold.num_rows):
                    for stop in range(start + 1, fold.num_rows + 1):
                        np.testing.assert_array_equal(fold.rows(start, stop), expected[start:stop])


@pytest.mark.parametrize("window_elems", [1, 7, 1000])
@pytest.mark.parametrize("shapes, width", [([(5, 3), (5, 2)], 3), ([(2, 6)], 8), ([(4, 1)], 1),
                                           ([(1, 4), (2, 4), (1, 1)], 4)])
def test_prefetch_order(shapes, width, window_elems, monkeypatch):
    """prefetch_order lists all the entries of the folds in the documented order."""
    use_small_windows(monkeypatch, window_elems)
    blocks = [np.arange(rows * cols).reshape(rows, cols) + 100 * i
              for i, (rows, cols) in enumerate(shapes)]
    stacked = np.concatenate([naive_demand(block, width, 0, 0, False, False) for block in blocks])
    rows, cols = stacked.shape
    diagonals = np.array([stacked[diag - col, col] for diag in range(rows + cols)
                          for col in range(cols) if 0 <= diag - col < rows])

    for diagonal, expected in ((False, stacked.ravel()), (True, diagonals)):
        order = prefetch_order(blocks, width, diagonal)
        assert order.size == expected.size
        for start in range(order.size):
            for stop in range(start, order.size + 1):
                np.testing.assert_array_equal(order.read(start, stop), expected[start:stop])
        assert order.matrix().shape == ((1, rows * cols) if diagonal else (rows, cols))


def test_address_matrix_slices_and_transposes_like_an_array():
    """An operand matrix that computes its addresses gives what a numpy array would."""
    array = np.arange(60).reshape(10, 6)
    lazy = address_matrix(lambda i, j: 6 * i + j, range(10), range(6))
    for matrix in (lazy, np.transpose(lazy)):
        expected = array if matrix is lazy else array.T
        assert matrix.shape == expected.shape
        np.testing.assert_array_equal(np.asarray(matrix), expected)
        part = matrix[2:5, 1:][1:, :3]
        assert part.shape == expected[2:5, 1:][1:, :3].shape
        np.testing.assert_array_equal(np.asarray(part), expected[2:5, 1:][1:, :3])


# ---- Traces -------------------------------------------------------------------------------

@pytest.mark.parametrize("as_int, pad_value, min_width", [(True, -1, 0), (False, 1, 0),
                                                          (False, -1, 6)])
@pytest.mark.parametrize("block_elems", [3, 1000])
def test_trace_file_equals_savetxt_of_the_whole_trace(as_int, pad_value, min_width, block_elems,
                                                      tmp_path, monkeypatch):
    """Rows of different widths end up as the padded matrix that np.savetxt would write."""
    use_small_windows(monkeypatch, block_elems)
    parts = [np.arange(rows * cols).reshape(rows, cols) + 7 for rows, cols in
             ((3, 2), (1, 2), (2, 5), (4, 1))]
    in_file = trace_store(as_int, pad_value, min_width)
    in_file.set_file(str(tmp_path / "trace.csv"))
    in_memory = trace_store(as_int, pad_value, min_width)
    width = max(min_width, 5)
    expected, cycle = [], -4
    for part in parts:
        cycles = np.arange(part.shape[0]) + cycle
        cycle += part.shape[0] + 2
        in_file.append(cycles, part)
        in_memory.append(cycles, part)
        padding = np.full((part.shape[0], width - part.shape[1]), pad_value)
        expected.append(np.column_stack((cycles, part, padding)).astype(float))
    expected = np.concatenate(expected)

    text = io.StringIO()
    np.savetxt(text, expected, fmt="%i" if as_int else "%s", delimiter=",")
    for name, store in (("trace.csv", in_file), ("copy.csv", in_file), ("memory.csv", in_memory)):
        store.save(str(tmp_path / name))
        assert (tmp_path / name).read_text() == text.getvalue(), name
        np.testing.assert_array_equal(store.matrix(), expected)
        assert store.num_rows == expected.shape[0]
        assert (store.first_cycle, store.last_cycle) == (expected[0, 0], expected[-1, 0])
        assert (store.min_cycle, store.max_cycle) == (min(expected[:, 0]), max(expected[:, 0]))
    assert not list(tmp_path.glob("*.tmp"))


def test_a_trace_that_was_not_stored_says_so():
    store = trace_store()
    store.set_discard()
    store.append([1, 2], np.ones((2, 2)))
    assert store.num_rows == 2 and store.last_cycle == 2
    with pytest.raises(RuntimeError, match="was not stored"):
        store.matrix()


# ---- Memory -------------------------------------------------------------------------------

def large_case(tmp_path, name, size, layers, mode):
    """`layers` layers with a size x size IFMAP on a 32x32 array with small SRAMs."""
    topology = tmp_path / f"{name}.csv"
    topology.write_text("Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, "
                        "Channels, Num Filter, Strides,\n" +
                        f"conv, {size}, {size}, 3, 3, 4, 8, 1,\n" * layers)
    return harness.SimCase(name=name, config="test/data/base.cfg", topology=str(topology),
                           overrides=((PRESETS, "ArrayHeight", "32"), (PRESETS, "ArrayWidth", "32"),
                                      ("run_presets", "InterfaceBandwidth", mode)))


def peak_memory(case, tmp_path, save_traces):
    tracemalloc.start()
    try:
        harness.run_case(case, tmp_path, save_traces=save_traces)
        return tracemalloc.get_traced_memory()[1] / 2 ** 20
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("mode", ["CALC", "USER"])
@pytest.mark.parametrize("save_traces", [True, False], ids=["traces", "no-traces"])
def test_memory_does_not_grow_with_the_layer(tmp_path, monkeypatch, save_traces, mode):
    """Issues #53 and #69: a layer with 4 times the cycles, or 3 layers, need no more memory.

    The larger layer has 8 thousand cycles on a 32x32 array. Its three demand matrices would
    take 6 MB, and the SRAM traces as much again.
    """
    use_small_windows(monkeypatch, 2 ** 11)
    peaks = {name: peak_memory(large_case(tmp_path, name, size, layers, mode), tmp_path,
                               save_traces)
             for name, size, layers in (("warm-up", 10, 1), ("small", 33, 1), ("large", 64, 1),
                                        ("three", 64, 3))}
    assert peaks["large"] < 3, f"peak memory in MB: {peaks}"
    assert peaks["large"] < 1.5 * peaks["small"], f"peak memory in MB: {peaks}"
    assert peaks["three"] < 1.5 * peaks["large"], f"peak memory in MB: {peaks}"


@pytest.mark.parametrize("mode", ["CALC", "USER"])
def test_traces_are_written_while_the_layer_runs(tmp_path, monkeypatch, mode):
    """Each window finds the SRAM traces of the windows before it in the files."""
    use_small_windows(monkeypatch, 2 ** 11)
    case = large_case(tmp_path, f"dump-{mode}", 40, 1, mode)
    traces = tmp_path / case.name / "outputs" / case.name / "layer0"
    sizes = []
    windows = demand_module.demand_stream.windows

    def watched_windows(self):
        for window in windows(self):
            yield window
            sizes.append((traces / "OFMAP_SRAM_TRACE.csv").stat().st_size)

    monkeypatch.setattr(demand_module.demand_stream, "windows", watched_windows)
    result = harness.run_case(case, tmp_path)
    final = (result.out_dir / "layer0" / "OFMAP_SRAM_TRACE.csv").stat().st_size
    assert len(sizes) > 10 and sizes == sorted(sizes)
    assert sizes[len(sizes) // 2] > 0.3 * final, f"file sizes {sizes}, {final} at the end"
