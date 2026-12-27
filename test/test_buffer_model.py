"""
The stall cycles of USER mode, compared with a small model of the double buffered SRAMs.

The model shares no code with the simulator. It only takes the addresses that the array reads in each
cycle, from the traces of a CALC run, which has no stalls:

- One half of an SRAM serves the array while the other half is filled from the DRAM.
- The words are fetched in the order in which the array reads them, without a pause.
- When the array needs a word that is not in the active half, the other half takes its place. The
  array waits until all the words of this half have arrived.

The golden tests only show that a result has changed. This test shows that it is wrong.
"""

import math

import pytest

import sim_harness as harness


class HalfBuffer:
    """One SRAM. Its active half has place for `half` words, and the DRAM gives `bandwidth` words
    per cycle."""

    def __init__(self, reads, half, bandwidth):
        self.reads = reads                  # for each cycle, the addresses that the array reads
        num_words = len({word for row in reads for word in row})
        self.half = half
        # If the operand nearly fits, only the rest of it has to be replaced
        self.refill = min(half, num_words - half)
        self.cycles_per_refill = math.ceil(self.refill / bandwidth) + 1     # + the DRAM latency
        self.places = {}                    # word -> its last place in the list of fetched words
        self.num_fetched = 0
        self.active_start = 0               # the words before this place are not in the SRAM now
        self.arrival = 0                    # cycle in which the last refill is complete

    def wait_cycles(self, cycle, now):
        """The cycles that the array waits for the words of this cycle of the layer."""
        wait = 0
        for word in self.reads[cycle]:
            if self.places.get(word, -1) >= self.active_start:
                continue
            if self.num_fetched == self.active_start + self.half:
                self.active_start += self.refill
                self.arrival += self.cycles_per_refill
                wait = max(wait, self.arrival - now)
            self.places[word] = self.num_fetched
            self.num_fetched += 1
        return wait


def model_stall_cycles(ifmap_reads, filter_reads, ifmap_kb, filter_kb, bandwidth):
    """The stall cycles of a layer. The operand that takes longer decides in each cycle."""
    buffers = [HalfBuffer(ifmap_reads, ifmap_kb * 512, bandwidth),
               HalfBuffer(filter_reads, filter_kb * 512, bandwidth)]
    stalls = 0
    for cycle in range(len(ifmap_reads)):
        stalls += max(buffer.wait_cycles(cycle, cycle + stalls) for buffer in buffers)
    return stalls


def run(tmp_path, mode, dataflow, mnk, ifmap_kb, filter_kb, bandwidth):
    """One GEMM on an 8x8 array. The large OFMAP SRAM gives no stalls of its own."""
    topology = tmp_path / "topology.csv"
    topology.write_text("Layer Name, M, N, K,\ngemm, {}, {}, {},\n".format(*mnk), encoding="utf-8")
    presets = {"Dataflow": dataflow, "ArrayHeight": 8, "ArrayWidth": 8, "IfmapSramSzkB": ifmap_kb,
               "FilterSramSzkB": filter_kb, "OfmapSramSzkB": 1024, "Bandwidth": bandwidth}
    overrides = tuple(("architecture_presets", key, str(value)) for key, value in presets.items())
    case = harness.SimCase(name=mode, config="test/data/base.cfg", topology=str(topology), gemm=True,
                           overrides=overrides + (("run_presets", "InterfaceBandwidth", mode),))
    return harness.run_case(case, tmp_path)


def reads_per_cycle(result, operand):
    """For each cycle of the layer, the addresses that the array reads."""
    trace = harness.load_trace(result.layer_dirs()[0] / f"{operand}_SRAM_TRACE.csv")
    return [[word for word in row if word != -1] for row in trace[:, 1:].tolist()]


@pytest.mark.parametrize("dataflow", ["ws", "is", "os"])
@pytest.mark.parametrize("mnk, ifmap_kb, filter_kb, bandwidth", [
    ((64, 64, 64), 1, 1, 4),        # both operands are much larger than their SRAMs
    ((64, 64, 64), 7, 64, 4),       # the IFMAP is larger than half of its SRAM, but not than all
    ((48, 40, 60), 3, 3, 3),
    ((32, 80, 61), 4, 2, 2),        # some folds do not use the whole array
    ((90, 35, 44), 2, 1, 5)])
def test_stall_cycles_match_the_buffer_model(tmp_path, dataflow, mnk, ifmap_kb, filter_kb,
                                             bandwidth):
    """The stall cycles differ by at most 2% of the cycles of the layer. The SRAMs of the simulator
    hold whole lines, so a small difference is expected."""
    settings = (dataflow, mnk, ifmap_kb, filter_kb, bandwidth)
    no_stalls = run(tmp_path, "CALC", *settings)
    expected = model_stall_cycles(reads_per_cycle(no_stalls, "IFMAP"),
                                  reads_per_cycle(no_stalls, "FILTER"),
                                  ifmap_kb, filter_kb, bandwidth)
    total = no_stalls.records("COMPUTE_REPORT.csv")[0]["Total Cycles"] + expected
    stalls = run(tmp_path, "USER", *settings).records("COMPUTE_REPORT.csv")[0]["Stall Cycles"]
    assert abs(stalls - expected) <= 0.02 * total, \
        f"{stalls:g} stall cycles, but the model gives {expected} ({total:g} cycles in total)"
