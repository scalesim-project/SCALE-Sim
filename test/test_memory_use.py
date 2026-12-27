"""
Memory use of a run (issues #53 and #69).

The operand, demand and trace matrices of a large layer take tens of gigabytes, and they used to be
kept until the end of the run. Now the demand is generated in windows of consecutive cycles, the
traces are written to their files window by window, and a layer frees its matrices when it is done.
These tests check that

- the outputs do not depend on where one window ends and the next one starts,
- the traces reach the files while the layer is still running,
- the matrices, and numbers for every cycle, are never in memory for a whole layer, and a finished
  layer keeps nothing but its metrics.
"""

from array import array
import contextlib
from dataclasses import replace
import filecmp
import io
import tracemalloc

import numpy as np
import pytest

import sim_harness as harness
from scalesim.compute import demand_stream as demand_module
from scalesim.compute.demand_stream import (address_matrix, demand_fold, demand_stream,
                                            fold_list, layout_order, prefetch_order)
from scalesim.memory import trace_store as trace_module
from scalesim.memory.double_buffered_scratchpad_mem import double_buffered_scratchpad
from scalesim.memory.read_buffer_estimate_bw import ReadBufferEstimateBw
from scalesim.memory.read_port import read_port
from scalesim.memory.trace_store import trace_store
from scalesim.memory.write_buffer_estimate_bw import (WriteBufferEstimateBw, is_stall_free,
                                                      writes_per_cycle)
from scalesim.memory.write_port import write_port
from scalesim.scale_sim import scalesim
from scalesim.single_layer_sim import single_layer_sim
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
                                           ([(1, 4), (2, 4), (1, 1)], 4),
                                           ([(9, 3), (3, 3), (2, 1)], 3)])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("diagonal", [False, True])
def test_prefetch_order(diagonal, flip, shapes, width, window_elems, monkeypatch):
    """prefetch_order lists all the entries, fold after fold, in the documented order."""
    use_small_windows(monkeypatch, window_elems)
    blocks = [np.arange(rows * cols).reshape(rows, cols) + 100 * i
              for i, (rows, cols) in enumerate(shapes)]
    folds = [naive_demand(block, width, 0, 0, False, flip) for block in blocks]
    if diagonal:
        folds = [np.array([fold[diag - col, col] for diag in range(sum(fold.shape))
                           for col in range(width) if 0 <= diag - col < fold.shape[0]])
                 for fold in folds]
    expected = np.concatenate([fold.ravel() for fold in folds])

    order = prefetch_order(blocks, width, diagonal, flip)
    assert order.size == expected.size
    for start in range(order.size):
        for stop in range(start, order.size + 1):
            np.testing.assert_array_equal(order.read(start, stop), expected[start:stop])
    assert order.matrix().shape == ((1, order.size) if diagonal else (order.size // width, width))


def fetches_of_a_small_buffer(uses, active_words, prefetch_words):
    """The words that a buffer has to fetch, one word at a time, to serve these uses in order."""
    fetched, places, active_start = [], {}, 0
    for word in uses:
        if places.get(word, -1) < active_start:
            if len(fetched) == active_start + active_words:
                active_start += prefetch_words
            places[word] = len(fetched)
            fetched.append(word)
    return fetched


@pytest.mark.parametrize("active_words, prefetch_words", [(100, 100), (24, 24), (13, 13), (12, 12),
                                                          (8, 8), (12, 7), (9, 4)])
@pytest.mark.parametrize("diagonal, flip", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("repeats", [1, 2, 5])
def test_prefetch_order_of_folds_that_are_used_again(active_words, prefetch_words, diagonal, flip,
                                                     repeats):
    """If a fold is used several times in a row, only the words that are not in the buffer any more
    are fetched again."""
    blocks = [np.arange(rows * cols).reshape(rows, cols) + 100 * i
              for i, (rows, cols) in enumerate(((5, 3), (4, 2), (1, 1), (6, 3), (3, 3)))]
    uses = []
    for block in blocks:
        fold = prefetch_order([block], 3, diagonal, flip)
        fold = fold.read(0, fold.size)
        uses.extend(fold[fold != -1].tolist() * repeats)

    order = prefetch_order(blocks, 3, diagonal, flip, repeats)
    size = order.size
    for_buffer = order.for_buffer(active_words, prefetch_words)
    fetched = for_buffer.read(0, for_buffer.size)
    if repeats > 1:
        uses = fetches_of_a_small_buffer(uses, active_words, prefetch_words)
    assert fetched[fetched != -1].tolist() == uses
    assert order.size == size       # the list itself does not change


@pytest.mark.parametrize("active_lines, prefetch_lines", [(1, 1), (3, 3), (5, 2), (7, 7), (8, 8)])
def test_lines_of_a_custom_layout_are_fetched_when_they_are_needed(active_lines, prefetch_lines):
    """If the operand does not fit in the buffer, its lines are fetched in the order in which the
    array needs them. The last line of this layout is not full."""
    layout = np.random.default_rng(1).permutation(30) + 500
    layout = np.insert(layout, [4, 9, 9], -1)               # null requests take no space
    line_of = {word: i // 4 for i, word in enumerate(layout[layout != -1].tolist())}
    demand = np.random.default_rng(2).integers(499, 530, (60, 3))
    demand[demand == 499] = -1

    order = layout_order(layout, 4, demand_stream.from_matrices(np.zeros((60, 1)), demand, demand),
                         operand=1).for_buffer(4 * active_lines, 4 * prefetch_lines)
    fetched = order.read(0, order.size)
    if active_lines == 8:           # all the 8 lines fit: the order of the layout
        assert fetched.tolist() == layout.tolist()
        return
    lines = fetched.reshape(-1, 4)
    expected = fetches_of_a_small_buffer([line_of[word] for word in demand[demand != -1].tolist()],
                                         active_lines, prefetch_lines)
    assert [line_of[line[0]] for line in lines.tolist()] == expected
    for line in lines:              # whole lines, in the order of the layout
        words = layout[layout != -1][4 * line_of[line[0]]:][:4]
        assert line.tolist() == words.tolist() + [-1] * (4 - words.size)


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

    def peak(name, size, layers):
        return peak_memory(large_case(tmp_path, name, size, layers, mode), tmp_path, save_traces)

    def peak_below(limit, *layer):
        """Python's own table of interned strings can grow by some MB during a run. That happens
        once, so a peak above the limit has to show up in a second run as well."""
        first = peak(*layer)
        return first if first < limit else min(first, peak(*layer))

    peak("warm-up", 10, 1)
    small = peak_below(1, "small", 33, 1)
    large = peak_below(1.5 * small, "large", 64, 1)
    three = peak_below(1.5 * large, "three", 64, 3)
    peaks = f"peak memory in MB: {small} (small), {large} (large), {three} (three layers)"
    assert large < 3, peaks
    assert large < 1.5 * small, peaks
    assert three < 1.5 * large, peaks


@pytest.mark.parametrize("mode", ["CALC", "USER"])
def test_traces_are_written_while_the_layer_runs(tmp_path, monkeypatch, mode):
    """Each window finds the SRAM traces of the windows before it in the files.

    A file object keeps its last rows in a buffer, of 128 kB since Python 3.14. The trace has to
    be much larger than that.
    """
    use_small_windows(monkeypatch, 2 ** 11)
    case = large_case(tmp_path, f"dump-{mode}", 64, 1, mode)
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


@pytest.mark.parametrize("window_elems", [16, 2 ** 20])
def test_writes_per_cycle_of_a_stream(window_elems, monkeypatch):
    """The CALC estimate sees the same writes as in the demand matrix, more than once."""
    use_small_windows(monkeypatch, window_elems)
    shapes = ((5, 4), (5, 4), (5, 2), (3, 4))
    folds = [demand_fold(np.arange(rows * cols).reshape(rows, cols), 4, 2, 1, True)
             for rows, cols in shapes]
    counts = demand_stream(folds, folds, folds).ofmap_writes_per_cycle()
    matrix = np.concatenate([fold.rows(0, fold.num_rows) for fold in folds])
    for _ in range(2):
        assert list(counts) == writes_per_cycle(matrix).tolist()


def test_calc_estimate_keeps_no_number_per_cycle():
    """The estimate goes through 1 million cycles with far less than 8 bytes for each."""
    fold = demand_fold(np.arange(5000 * 4).reshape(5000, 4), 4, 2, 1, True)
    stream = demand_stream([fold] * 200, [fold] * 200, [fold] * 200)
    buffer = WriteBufferEstimateBw()
    buffer.set_params(backing_buf_obj=write_port(), total_size_bytes=4096, word_size=1,
                      active_buf_frac=0.5, backing_buf_bw=10)
    tracemalloc.start()
    try:
        buffer.estimate_bandwidth_of_writes(stream.ofmap_writes_per_cycle())
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert stream.num_rows >= 10 ** 6
    assert peak < stream.num_rows, f"{peak / stream.num_rows:.1f} bytes per cycle"


@pytest.mark.parametrize("mode", ["CALC", "USER"])
@pytest.mark.parametrize("dataflow", ["ws", "os", "is"])
def test_a_finished_layer_keeps_no_folds(tmp_path, dataflow, mode):
    """The folds of a finished layer are freed while the simulator is still there."""
    topology = tmp_path / "fc.csv"
    topology.write_text("Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, "
                        "Channels, Num Filter, Strides,\nfc, 20, 1, 1, 1, 32, 16, 1,\n")
    case = harness.SimCase(name="fc", config="test/data/base.cfg", topology=str(topology),
                           overrides=((PRESETS, "ArrayHeight", "8"), (PRESETS, "ArrayWidth", "8"),
                                      (PRESETS, "Dataflow", dataflow),
                                      ("run_presets", "InterfaceBandwidth", mode)))
    config = tmp_path / "fc.cfg"
    with open(config, "w", encoding="utf-8") as handle:
        case.effective_config().write(handle)
    sim = scalesim(save_disk_space=True, verbose=False, config=str(config),
                   topology=str(topology), layout=str(harness.REPO_ROOT / case.layout))
    with contextlib.redirect_stdout(io.StringIO()):
        sim.run_scale(top_path=str(tmp_path / "outputs"))
    layer = sim.runner.single_layer_sim_object_list[0]
    compute = layer.compute_system

    assert compute.ifmap_demand_folds is None and compute.filter_demand_folds is None \
           and compute.ofmap_demand_folds is None
    # The metrics are still there, and the demand can be made again without counting twice
    metrics = compute.get_ifmap_requests(), compute.get_filter_requests(), \
              compute.get_ofmap_requests(), compute.get_avg_mapping_efficiency()
    assert min(metrics) > 0
    compute.get_demand_matrices()
    assert metrics == (compute.get_ifmap_requests(), compute.get_filter_requests(),
                       compute.get_ofmap_requests(), compute.get_avg_mapping_efficiency())


def traced_peak(function):
    """The most memory, in bytes, that Python and numpy use while the function runs."""
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_fold_list_gives_the_same_folds():
    """A fold that is read from the list has the same rows as the one that was added."""
    matrix = address_matrix(lambda i, j: 100 * i + j, range(12), range(9))
    other = address_matrix(lambda i, j: i + 7 * j, range(12), range(9))
    folds = [demand_fold(block, 9, prefix, suffix, skew, flip)
             for block in (matrix[0:5, 3:9], matrix.transpose()[2:9, 4:12], other[1:4, 0:9],
                           np.arange(12).reshape(3, 4))
             for prefix, suffix in ((0, 0), (2, 3))
             for skew in (False, True) for flip in (False, True)]
    stored = fold_list()
    for fold in folds:
        stored.append(fold)
    assert len(stored) == len(folds)
    for before, after in zip(folds, stored):
        assert before.num_rows == after.num_rows and before.width == after.width
        assert np.array_equal(before.rows(0, before.num_rows), after.rows(0, after.num_rows))


def test_fold_list_takes_little_memory():
    """A layer can have hundreds of thousands of folds (measured: 1500 bytes for each before)."""
    matrix = address_matrix(lambda i, j: i + j, range(10 ** 7), range(8))
    folds = fold_list()

    def add_folds():
        for start in range(0, 80000, 8):
            folds.append(demand_fold(matrix[start:start + 8, 0:8], 8, 1, 2, True))

    assert traced_peak(add_folds) / 10 ** 4 < 300


def test_a_wide_trace_with_few_requests_is_written_in_parts(tmp_path):
    """The columns that a row is filled up with count for the size of a part."""
    store = trace_store(min_width=512)
    store.set_file(str(tmp_path / "trace.csv"))
    cycles = np.arange(20000)

    peak = traced_peak(lambda: store.append(cycles, cycles.reshape(-1, 1)))
    store.finish()
    size = (tmp_path / "trace.csv").stat().st_size
    assert size > 40 * 2 ** 20
    assert peak < size / 2, f"{peak / 2 ** 20:.0f} MB for a file of {size / 2 ** 20:.0f} MB"


def fetch_after(cycles, ramulator):
    """
    A CALC read buffer that fetches its last addresses in an interval of so many cycles. Returns
    the calls of its DRAM port, the trace and the peak memory.
    """
    port = read_port()
    port.ramulator_trace = ramulator
    calls = []

    def service_reads(incoming_requests_arr_np, incoming_cycles_arr):
        calls.append(incoming_requests_arr_np.shape[0])
        return incoming_cycles_arr + 1

    port.service_reads = service_reads
    buffer = ReadBufferEstimateBw()
    buffer.set_params(backing_buf_obj=port, total_size_bytes=100, word_size=1,
                      active_buf_frac=0.5, hit_latency=1, backing_buf_default_bw=10)
    buffer.trace.set_discard()

    def run():
        for address in range(120):
            buffer.service_read_line(0 if address < 99 else cycles, [address])
        buffer.complete_all_prefetches()

    peak = traced_peak(run)
    return calls, buffer.trace, peak


def test_calc_fetch_does_not_keep_a_row_per_cycle():
    """A fetch lasts as long as the interval since the last one, which can be most of a layer."""
    cycles = 5 * 10 ** 6
    calls, trace, peak = fetch_after(cycles, ramulator=False)
    assert sum(calls) == trace.num_rows > cycles
    assert max(calls) <= demand_module.WINDOW_ELEMS
    assert peak < 16 * cycles, f"{peak / cycles:.0f} bytes per cycle"


def test_calc_fetch_reaches_ramulator_in_one_call():
    """The port sums up the stalls of each call, so parts would change the result."""
    whole = fetch_after(2 * 10 ** 6, ramulator=True)
    parts = fetch_after(2 * 10 ** 6, ramulator=False)
    assert sum(whole[0]) == sum(parts[0])
    assert max(whole[0]) >= 2 * 10 ** 6 > max(parts[0])


def test_a_finished_sparse_layer_keeps_no_matrix(tmp_path):
    """Every matrix of a layer with sparsity is freed, also the pattern of its filter."""
    case = next(case for case in INVARIANT_CASES if case.name.startswith("sparse"))
    config = tmp_path / "sparse.cfg"
    with open(config, "w", encoding="utf-8") as handle:
        case.effective_config().write(handle)
    sim = scalesim(save_disk_space=True, verbose=False, config=str(config),
                   topology=str(harness.REPO_ROOT / case.topology),
                   layout=str(harness.REPO_ROOT / case.layout))
    with contextlib.redirect_stdout(io.StringIO()):
        sim.run_scale(top_path=str(tmp_path / "outputs"))
    for layer in sim.runner.single_layer_sim_object_list:
        for part in (layer.op_mat_obj, layer.compute_system):
            for name, value in vars(part).items():
                if isinstance(value, np.ndarray):
                    # A placeholder has the shape of the matrix, but repeats one number
                    assert value.size == 1 or not any(value.strides), name


def test_a_finished_layer_keeps_no_dram_latencies():
    """In Ramulator mode the ports hold a latency for every DRAM request of the layer."""
    memory = double_buffered_scratchpad()
    ports = (memory.ifmap_port, memory.filter_port, memory.ofmap_port)
    for port in ports:
        port.latency_matrix = np.ones(1000)
    memory.release_buffers()
    assert not any(len(port.latency_matrix) for port in ports)


def layer_sim(tmp_path, mode, dataflow="ws", sparse=False):
    """A single_layer_sim, as a script that uses SCALE-Sim as a library creates it."""
    case = large_case(tmp_path, "small", 9, 1, mode)
    if sparse:
        case = next(case for case in INVARIANT_CASES if case.name.startswith("sparse"))
    case = replace(case, overrides=case.overrides + ((PRESETS, "Dataflow", dataflow),))
    config = tmp_path / "library.cfg"
    with open(config, "w", encoding="utf-8") as handle:
        case.effective_config().write(handle)
    sim = scalesim(save_disk_space=True, verbose=False, config=str(config),
                   topology=str(harness.REPO_ROOT / case.topology))
    layer = single_layer_sim()
    layer.set_params(layer_id=0, config_obj=sim.config, topology_obj=sim.topo,
                     layout_obj=sim.layout, verbose=False)
    return layer


def saved_files(layer, directory):
    """The trace files of a layer, by name."""
    directory.mkdir()
    layer.save_traces(str(directory))
    return {path.name: path.read_bytes() for path in directory.rglob("*.csv")}


@pytest.mark.parametrize("released", [False, True], ids=["kept", "released"])
@pytest.mark.parametrize("mode", ["CALC", "USER"])
def test_a_second_run_has_only_its_own_traces(tmp_path, mode, released):
    """The objects of a layer can be used again. The SRAM requests of both runs are the same."""
    layer = layer_sim(tmp_path, mode)
    layer.run()
    first = saved_files(layer, tmp_path / "first")
    start_stop = layer.memory_system.get_ifmap_sram_start_stop_cycles()
    if released:
        layer.release_matrices()
    layer.run()
    second = saved_files(layer, tmp_path / "second")
    assert len(first) == 6
    assert all(second[name] == first[name] for name in first if "SRAM" in name)
    assert layer.memory_system.get_ifmap_sram_start_stop_cycles() == start_stop


def test_a_sparse_layer_runs_again_after_it_was_released(tmp_path):
    """Its operands are arrays that were freed. They are created again."""
    layer = layer_sim(tmp_path, "USER", sparse=True)
    num_rows = []
    for _ in range(2):
        layer.run()
        num_rows.append([len(trace) for trace in layer.memory_system.get_sram_trace_matrices()])
        layer.release_matrices()
    assert num_rows[0] == num_rows[1] and num_rows[0][0] > 0


@pytest.mark.parametrize("new_params", [True, False])
def test_one_memory_system_services_two_demands(new_params):
    """The SRAM traces and their start cycles are the ones of the last demand."""
    memory = double_buffered_scratchpad()
    for first_row, num_rows in ((2, 60), (31, 90)):
        demand = np.full((num_rows, 2), -1)
        demand[first_row:] = np.arange(2 * (num_rows - first_row)).reshape(-1, 2)
        if new_params or first_row == 2:
            memory.set_params(verbose=False, ifmap_buf_size_bytes=512, filter_buf_size_bytes=512,
                              ofmap_buf_size_bytes=512)
            addresses = np.arange(256).reshape(1, -1)
            memory.set_read_buf_prefetch_matrices(addresses, addresses)
        memory.service_memory_requests(demand, demand, demand)
        for trace in memory.get_sram_trace_matrices():
            assert trace.shape[0] == num_rows
        assert memory.get_ofmap_sram_start_stop_cycles()[0] >= first_row


def test_trace_file_takes_rows_after_it_was_finished(tmp_path):
    """finish() completes the file, but a buffer that is used again adds more rows."""
    in_file, in_memory = trace_store(), trace_store()
    in_file.set_file(str(tmp_path / "trace.csv"))
    for width in (2, 3, 1):
        for store in (in_file, in_memory):
            store.append(np.arange(4), np.arange(4 * width).reshape(4, width))
            store.finish()
    in_memory.save(str(tmp_path / "whole.csv"))
    assert (tmp_path / "trace.csv").read_bytes() == (tmp_path / "whole.csv").read_bytes()
    in_file.clear()
    assert in_file.num_rows == 0 and in_file.width == 0


def test_released_operands_give_no_prefetch_order(tmp_path):
    """With sparsity the operands are arrays. Without them there is no prefetch matrix."""
    layer = layer_sim(tmp_path, "USER", sparse=True)
    layer.run()
    layer.release_matrices()
    with pytest.raises(AssertionError, match="have been released"):
        layer.compute_system.get_ifmap_prefetch_mat()
    with pytest.raises(AssertionError, match="have been released"):
        layer.compute_system.get_filter_prefetch_mat()


@pytest.mark.parametrize("dataflow", ["ws", "os", "is"])
def test_metrics_of_a_fold_are_plain_numbers(tmp_path, dataflow):
    """They stay until the end of the run, for every fold of every layer (96 bytes before)."""
    layer = layer_sim(tmp_path, "CALC", dataflow)
    layer.run()
    system = layer.compute_system
    names = ("mapping_efficiency_per_fold", "compute_utility_per_fold", "row_used_fold",
             "col_used_fold")
    assert all(isinstance(getattr(system, name), array) for name in names)
    assert len(system.row_used_fold) == len(system.get_demand_stream().ofmap_folds)


def test_calc_estimate_forgets_lines_that_were_drained():
    """With a small OFMAP SRAM, a line is closed early every few cycles."""
    writes = [100] * 10 ** 5
    result = []
    peak = traced_peak(lambda: result.append(is_stall_free(writes, 256, 1024, 100)))
    assert result == [True]
    assert peak < 10 ** 5, f"{peak / len(writes):.0f} bytes per cycle"      # 107 before
