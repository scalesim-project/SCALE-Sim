"""
Custom on-chip layouts, compared with the formulas of the SCALE-Sim v3 paper (arXiv 2504.15377, section
"Data Layout in Memory"):

- The tile of a word gives its line, and the place in the tile gives its column. The intraline factors are
  the size of a tile.
- The interline order gives the order of the tiles, and the intraline order the order in a tile.
- The bank is the column divided by the words that a bank gives per line.
- If the array needs words from several lines of one bank in a cycle, each port of the bank gives one line
  per cycle. The bank with the most lines decides.

If an operand does not fit in one half of its SRAM, whole lines are refilled, as in test_buffer_model.py.

This model shares no code with the simulator. It takes the addresses that the array reads from the SRAM
traces.
"""

import math
from collections import Counter

import pytest

import sim_harness as harness
from sim_cases import BASE_CONFIG, CUSTOM_LAYOUTS

LAYOUT_HEADER = (harness.REPO_ROOT / harness.DEFAULT_LAYOUT).read_text(encoding="utf-8").splitlines()[0]
FILTER_OFFSET = 10000000
BANDWIDTH = 3
IFMAP_LINE, FILTER_LINE = 16, 8     # words in a line, as set in base.cfg
WORDS_PER_BANK = 4
SETUP = (("layout", "IfmapSRAMBankNum", str(IFMAP_LINE // WORDS_PER_BANK)),
         ("layout", "FilterSRAMBankNum", str(FILTER_LINE // WORDS_PER_BANK)),
         ("architecture_presets", "Bandwidth", str(BANDWIDTH)),
         ("architecture_presets", "FilterOffset", str(FILTER_OFFSET)),
         ("architecture_presets", "OfmapSramSzkB", "2000"))
LAYER_SPARSITY = (("sparsity", "SparsitySupport", "true"), ("sparsity", "OptimizedMapping", "false"))
ROW_SPARSITY = (("sparsity", "SparsitySupport", "true"), ("sparsity", "OptimizedMapping", "true"))
IFMAP_LINE_OF_12 = (("layout", "IfmapSRAMBankNum", "3"), ("layout", "IfmapSRAMBankBandwidth", "12"))
FILTER_LINE_OF_12 = (("layout", "FilterSRAMBankNum", "3"), ("layout", "FilterSRAMBankBandwidth", "12"))


def place_of(index, size, tile, intraline_order, interline_order):
    """The line and the column of a word. All arguments have one value for each dimension. The orders have
    the place of each dimension in the nested loops: the smallest value is the outermost loop."""
    dims = range(len(index))
    line = column = 0
    for dim in sorted(dims, key=lambda dim: interline_order[dim]):
        line = line * math.ceil(size[dim] / tile[dim]) + index[dim] // tile[dim]
    for dim in sorted(dims, key=lambda dim: intraline_order[dim]):
        column = column * tile[dim] + index[dim] % tile[dim]
    return line, column


class LayoutBuffer:
    """One SRAM. Its active half has place for `half` lines of the layout."""

    def __init__(self, trace, place, operand, half, ports):
        rows = harness.load_trace(trace)[:, 1:].astype(int).tolist()
        self.reads = [[place(word) for word in row if word != -1] for row in rows]
        self.words_in_line = Counter(place(word)[0] for word in operand)
        self.half = half
        self.ports = ports
        self.order = sorted(self.words_in_line)
        if len(self.order) > half:
            self.order = self.lines_in_order_of_use()
        self.refill = min(half, len(self.order) - half)     # lines that a refill replaces
        self.active_start = 0
        self.arrival = -1                   # cycle in which the last refill is complete: before cycle 0
        self.num_conflicts = 0

    def lines_in_order_of_use(self):
        """A line is fetched when the array needs it and it is not in the active half."""
        order, places, active_start = [], {}, 0
        for line in (line for row in self.reads for line, _ in row):
            if places.get(line, -1) < active_start:
                if len(order) == active_start + self.half:
                    active_start += self.half
                places[line] = len(order)
                order.append(line)
        return order

    def lines(self, start, number):
        """These lines of the order. After the last one, it starts again."""
        return [self.order[place % len(self.order)] for place in range(start, start + number)]

    def extra_cycles(self, cycle, now):
        """The cycles that the array waits for refills and for bank conflicts in this cycle of the layer."""
        wait = 0
        lines_of_bank = {}
        for line, column in self.reads[cycle]:
            while line not in self.lines(self.active_start, min(self.half, len(self.order))):
                new_lines = self.lines(self.active_start + self.half, self.refill)
                self.active_start += self.refill
                num_words = sum(self.words_in_line[new_line] for new_line in new_lines)
                self.arrival += math.ceil(num_words / BANDWIDTH) + 1    # + the DRAM latency
                wait = max(wait, self.arrival - (now + 1))              # + the SRAM latency
            lines_of_bank.setdefault(column // WORDS_PER_BANK, set()).add(line)
        most_lines = max((len(lines) for lines in lines_of_bank.values()), default=1)
        conflicts = math.ceil(most_lines / self.ports) - 1
        self.num_conflicts += conflicts
        return wait + conflicts


def run_layer(folder, layer, layout, overrides=()):
    """Simulate one layer with this row of the topology file and this row of the layout file."""
    (folder / "topology.csv").write_text(
        f"Layer,IH,IW,FH,FW,C,N,S,Sparsity,\n{','.join(map(str, layer))},\n", encoding="utf-8")
    (folder / "layout.csv").write_text(
        f"{LAYOUT_HEADER}\n{layer[0]},{','.join(map(str, layout))},\n", encoding="utf-8")
    return harness.run_case(harness.SimCase(
        name="layout", config=BASE_CONFIG, topology=str(folder / "topology.csv"),
        layout=str(folder / "layout.csv"), overrides=CUSTOM_LAYOUTS + SETUP + overrides), folder)


@pytest.mark.parametrize("sram_kb, ports", [(64, 1), (1, 2), (1, 1)],
                         ids=["conflicts", "refills", "both"])
@pytest.mark.parametrize("dataflow, layer, layout, extra", [
    # layer: name, IFMAP height and width, filter height and width, channels, filters, stride
    # layout: factors (IFMAP height and width, filter height and width, channel, filter), then the intraline
    # and the interline order of the IFMAP, and the intraline and the interline order of the filter
    ("os", ("conv", 9, 9, 3, 3, 12, 8, 1),
     (2, 2, 1, 1, 4, 2, 0, 1, 2, 4, 5, 3, 3, 2, 1, 0, 4, 5, 6, 7), ()),
    ("ws", ("conv", 9, 9, 3, 3, 12, 8, 1),
     (2, 2, 1, 1, 4, 2, 1, 2, 0, 5, 3, 4, 3, 0, 1, 2, 7, 4, 5, 6), ()),
    ("is", ("conv", 9, 9, 3, 3, 12, 8, 1),
     (4, 2, 2, 1, 2, 2, 1, 2, 0, 4, 5, 3, 2, 0, 1, 3, 6, 4, 5, 7), ()),
    # The tiles do not divide the operands, and a tile has fewer words than an IFMAP line
    ("ws", ("uneven", 11, 9, 3, 2, 5, 7, 1),
     (2, 3, 1, 2, 2, 2, 2, 0, 1, 5, 3, 4, 1, 3, 0, 2, 5, 7, 4, 6), ()),
    # Half of the SRAM with 1 kB has room for 42 lines of 12 words, and 8 words stay empty
    ("ws", ("ifmap-line", 12, 12, 3, 3, 12, 8, 1),
     (1, 3, 1, 1, 4, 2, 0, 1, 2, 4, 5, 3, 3, 2, 1, 0, 4, 5, 6, 7), IFMAP_LINE_OF_12),
    ("is", ("filter-line", 9, 9, 3, 3, 12, 12, 1),
     (2, 2, 3, 1, 2, 2, 0, 1, 2, 4, 5, 3, 3, 2, 1, 0, 4, 5, 6, 7), FILTER_LINE_OF_12),
    ("ws", ("gemm", 30, 48, 1, 48, 1, 20, 1),
     (2, 8, 1, 8, 1, 1, 1, 2, 0, 4, 5, 3, 3, 0, 1, 2, 7, 4, 5, 6), ()),
    ("ws", ("sparse", 9, 9, 3, 3, 8, 8, 1, "1:2"),
     (2, 2, 1, 1, 4, 2, 1, 2, 0, 4, 5, 3, 3, 2, 1, 0, 4, 5, 6, 7), LAYER_SPARSITY),
    ("ws", ("sparse", 9, 9, 3, 3, 8, 8, 1, "1:2"),
     (2, 2, 1, 1, 4, 2, 1, 2, 0, 4, 5, 3, 3, 2, 1, 0, 4, 5, 6, 7), ROW_SPARSITY),
    ("os", ("DP_conv", 9, 9, 3, 3, 9, 2, 1),
     (4, 4, 1, 1, 1, 8, 2, 0, 1, 4, 5, 3, 0, 1, 2, 3, 7, 4, 5, 6), ()),
    ("ws", ("DP_sparse", 9, 9, 3, 3, 9, 4, 1, "1:2"),
     (4, 4, 2, 4, 1, 1, 2, 0, 1, 4, 5, 3, 0, 1, 2, 3, 7, 4, 5, 6), LAYER_SPARSITY),
], ids=["os", "ws", "is", "uneven", "ifmap-line-of-12", "filter-line-of-12", "gemm",
        "layer-sparsity", "row-sparsity", "depthwise", "sparse-depthwise"])
def test_stall_cycles_match_the_paper(tmp_path, dataflow, layer, layout, extra, sram_kb, ports):
    """With 64 kB, all the lines fit in the SRAMs, so the only stalls are the ones of the bank conflicts. With
    1 kB, the array also waits for refills. The second port keeps the conflicts from hiding that."""
    result = run_layer(tmp_path, layer, layout, extra + (
        ("architecture_presets", "Dataflow", dataflow),
        ("architecture_presets", "IfmapSramSzkB", str(sram_kb)),
        ("architecture_presets", "FilterSramSzkB", str(sram_kb)),
        ("layout", "IfmapSRAMBankPort", str(ports)), ("layout", "FilterSRAMBankPort", str(ports))))

    name, height, width, filter_height, filter_width, channels, filters = layer[:7]
    depthwise = name.startswith("DP")
    all_filters = filters * channels if depthwise else filters
    filter_channels = 1 if depthwise else channels
    filter_words = filter_height * filter_width * filter_channels

    def place_in_ifmap(word):
        index = (word // (width * channels), word // channels % width, word % channels)
        return place_of(index, (height, width, channels), (layout[0], layout[1], layout[4]),
                        layout[6:9], layout[9:12])

    def place_in_filter(word):
        filter_id, word = divmod(word - FILTER_OFFSET, filter_words)
        index = (filter_id, word % filter_channels, word // (filter_width * filter_channels),
                 word // filter_channels % filter_width)
        return place_of(index, (all_filters, filter_channels, filter_height, filter_width),
                        (layout[5], layout[4], layout[2], layout[3]), layout[12:16], layout[16:20])

    folder = result.layer_dirs()[0]
    stored_filter = range(FILTER_OFFSET, FILTER_OFFSET + all_filters * filter_words)
    if len(layer) > 8:          # sparsity: the other weights are not stored, and the array does not use them
        stored_filter = {FILTER_OFFSET + weight for weight in harness.stored_weights(
            filter_words, filters, channels if depthwise else 1, ratio=(1, 2),
            block_size=4 if extra == ROW_SPARSITY else None)}
        used = set(harness.load_trace(folder / "FILTER_SRAM_TRACE.csv")[:, 1:].astype(int).ravel())
        assert used - {-1} == stored_filter
    ifmap_line = 12 if extra == IFMAP_LINE_OF_12 else IFMAP_LINE
    filter_line = 12 if extra == FILTER_LINE_OF_12 else FILTER_LINE
    ifmap = LayoutBuffer(folder / "IFMAP_SRAM_TRACE.csv", place_in_ifmap,
                         range(height * width * channels), sram_kb * 512 // ifmap_line, ports)
    filter_ = LayoutBuffer(folder / "FILTER_SRAM_TRACE.csv", place_in_filter,
                           stored_filter, sram_kb * 512 // filter_line, ports)
    stalls = 0
    for cycle in range(len(ifmap.reads)):
        stalls += max(buffer.extra_cycles(cycle, cycle + stalls) for buffer in (ifmap, filter_))

    if sram_kb == 64:
        assert ifmap.num_conflicts > 0 and filter_.num_conflicts > 0, "The test needs conflicts for both"
        reads = result.records("DETAILED_ACCESS_REPORT.csv")[0]
        assert reads["DRAM IFMAP Reads"] == height * width * channels
        assert reads["DRAM Filter Reads"] == len(stored_filter)
    else:
        assert ifmap.active_start > 0, "The test needs an IFMAP that does not fit"
        assert filter_.active_start > 0 or filter_line == FILTER_LINE, "The test needs a filter that does not fit"
    assert result.records("COMPUTE_REPORT.csv")[0]["Stall Cycles"] == stalls


@pytest.mark.parametrize("position, value, message", [
    (6, 2, "must have each of the values"),         # an order that has a dimension twice
    (9, 0, "must have each of the values"),         # an interline order with a value of the intraline order
    (15, 1, "must have each of the values"),
    (16, 0, "must have each of the values"),
    (0, 8, "IFMAP intraline factors is 64, but a line has only 16 words"),
    (5, 1, "filter intraline factors is 4, but a line has 8 words"),
    (0, 0, r"IFMAP intraline factors \[0, 2, 4\] must be 1 or more"),
    (5, 0, "filter intraline factors .* must be 1 or more"),
])
def test_wrong_layouts_stop_with_an_error(tmp_path, position, value, message):
    """The message says what is wrong in the row of the layout file."""
    layout = [2, 2, 1, 1, 4, 2, 0, 1, 2, 4, 5, 3, 3, 2, 1, 0, 4, 5, 6, 7]
    layout[position] = value
    with pytest.raises(Exception, match=message):
        run_layer(tmp_path, ("layer", 5, 5, 3, 3, 4, 4, 1), layout)


@pytest.mark.parametrize("line, words", [(16, 512), (12, 504)])
def test_half_of_the_sram_is_filled_with_whole_lines(tmp_path, line, words):
    """Half of an SRAM with 1 kB has 512 words: 32 lines of 16 words, or 42 lines of 12 words."""
    banks, tile = str(line // WORDS_PER_BANK), line // 4
    result = run_layer(tmp_path, ("layer", 12, 12, 3, 3, 12, 12, 1),
                       (1, tile, 1, 1, 4, tile, 0, 1, 2, 4, 5, 3, 3, 2, 1, 0, 4, 5, 6, 7), (
        ("architecture_presets", "IfmapSramSzkB", "1"), ("architecture_presets", "FilterSramSzkB", "1"),
        ("layout", "IfmapSRAMBankNum", banks), ("layout", "IfmapSRAMBankBandwidth", str(line)),
        ("layout", "FilterSRAMBankNum", banks), ("layout", "FilterSRAMBankBandwidth", str(line))))
    for operand in ("IFMAP", "FILTER"):
        trace = harness.load_trace(result.layer_dirs()[0] / f"{operand}_DRAM_TRACE.csv")
        first_fill = trace[trace[:, 0] < 0][:, 1:]
        assert (first_fill != -1).sum() == words, operand


def test_sram_without_room_for_a_line_stops_with_an_error(tmp_path):
    """Half of the SRAM must hold a line of the layout."""
    layout = (2, 2, 1, 1, 4, 2, 0, 1, 2, 4, 5, 3, 3, 2, 1, 0, 4, 5, 6, 7)
    with pytest.raises(Exception, match="has 512 words. It must hold a line, which has 1024 words"):
        run_layer(tmp_path, ("layer", 5, 5, 3, 3, 4, 4, 1), layout, (
            ("architecture_presets", "IfmapSramSzkB", "1"), ("layout", "IfmapSRAMBankBandwidth", "1024")))


def test_lines_are_fetched_in_the_order_of_the_layout(tmp_path):
    """The example of README_layout.md. The number of conflicts does not depend on the order of the lines, but
    if all of them fit in the SRAM, they are fetched in this order."""
    layout = (2, 2, 1, 1, 4, 2, 1, 2, 0, 4, 5, 3, 2, 0, 3, 1, 6, 4, 7, 5)
    result = run_layer(tmp_path, ("layer", 4, 4, 3, 3, 8, 4, 1), layout, (
        ("architecture_presets", "IfmapOffset", "0"), ("architecture_presets", "Bandwidth", "16")))
    folder = result.layer_dirs()[0]

    ifmap = harness.load_trace(folder / "IFMAP_DRAM_TRACE.csv")[:, 1:].astype(int).tolist()
    assert ifmap[0] == [0, 8, 32, 40, 1, 9, 33, 41, 2, 10, 34, 42, 3, 11, 35, 43]
    assert [line[0] for line in ifmap] == [0, 16, 64, 80, 4, 20, 68, 84]
    assert ifmap == [[line[0] + word for word in ifmap[0]] for line in ifmap]

    words = harness.load_trace(folder / "FILTER_DRAM_TRACE.csv")[:, 1:].astype(int).ravel() - FILTER_OFFSET
    places = {row * 24 + col * 8 + channel + 72 * filter_id:
              place_of((filter_id, channel, row, col), (4, 8, 3, 3), (2, 4, 1, 1), layout[12:16], layout[16:20])
              for filter_id in range(4) for channel in range(8) for row in range(3) for col in range(3)}
    assert words.tolist() == sorted(places, key=places.get)
