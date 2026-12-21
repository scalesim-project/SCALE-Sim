"""
The OFMAP DRAM bandwidth in estimate bandwidth (CALC) mode.

Issue #107, reported by Oliverwang11: "Estimated ofmap bandwidth is quite high". In CALC
mode the IFMAP and FILTER DRAM bandwidths were estimated, but the OFMAP DRAM interface ran
at one array row per cycle whatever the layer needed, and that number was reported. A
fully connected layer with 72 outputs and a 4 kB OFMAP buffer got 72 words per cycle,
although it runs without a stall at any bandwidth.

CALC mode now uses its own OFMAP write buffer (scalesim/memory/write_buffer_estimate_bw.py),
as it does for reads:

- While the layer runs, the OFMAP DRAM interface works at the smallest bandwidth at which
  the writes do not stall the array. BANDWIDTH_REPORT.csv gives it in the column
  "Min OFMAP DRAM BW (stall free)".
- What is left in the buffer after the layer is drained at the default bandwidth, one array
  row per cycle, as before.

USER mode is not touched: it keeps scalesim/memory/write_buffer.py and its report format.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

import sim_harness as harness
from scalesim.memory.write_buffer import write_buffer
from scalesim.memory.write_buffer_estimate_bw import (estimate_bandwidth, is_stall_free,
                                                      writes_per_cycle)
from scalesim.memory.write_port import write_port
from sim_cases import INVARIANT_CASES

CALC_CASES = [c for c in INVARIANT_CASES if c.bandwidth_mode == "CALC"]
PRESETS = "architecture_presets"


def new_buffer(size_bytes, active_frac, bandwidth):
    buffer = write_buffer()
    buffer.set_params(backing_buf_obj=write_port(), total_size_bytes=size_bytes, word_size=1,
                      active_buf_frac=active_frac, backing_buf_bw=bandwidth)
    return buffer


def write_buffer_stalls(demand, bandwidth, size_bytes, active_frac):
    """Whether the real write buffer stalls: row i of `demand` is written in cycle i."""
    buffer = new_buffer(size_bytes, active_frac, bandwidth)
    for cycle in range(demand.shape[0]):
        served = buffer.service_writes(demand[cycle:cycle + 1, :], np.zeros((1, 1)) + cycle)
        if served[0][0] != cycle:
            return True
    return False


def random_workloads(count, seed):
    """(demand matrix, buffer size in bytes, active fraction): dense and sparse writes,
    with and without idle stretches, on buffers from a few words to a few lines."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        cols, rows = int(rng.integers(1, 9)), int(rng.integers(5, 160))
        density = rng.uniform(0.2, 1.0)
        demand = np.where(rng.random((rows, cols)) < density,
                          rng.integers(0, 1000, (rows, cols)), -1).astype(float)
        if rng.random() < 0.3:
            demand[rng.random(rows) < 0.4, :] = -1
        yield demand, int(rng.choice([4, 6, 8, 12, 16, 32, 64])), float(rng.choice([0.5, 0.75]))


# ---- The estimate against the write buffer itself -------------------------------------------

def test_stall_check_agrees_with_the_write_buffer():
    """The quick stall check gives the write buffer's own answer.

    The estimate does not run the write buffer for every candidate bandwidth; it follows
    the buffer's bookkeeping with the number of writes per cycle. Both are run here on
    random workloads, for every bandwidth from 1 to past the row width.
    """
    checked, stalling, wrong = 0, 0, []
    for demand, size, frac in random_workloads(150, seed=3):
        buffer = new_buffer(size, frac, 1)
        writes = writes_per_cycle(demand)
        for bandwidth in range(1, demand.shape[1] + 3):
            real = not write_buffer_stalls(demand, bandwidth, size, frac)
            quick = is_stall_free(writes, bandwidth, buffer.total_size_elems,
                                  buffer.drain_buf_size)
            checked += 1
            stalling += not real
            if quick != real:
                wrong.append(f"{demand.shape} rows x cols, {size} byte buffer, active fraction "
                             f"{frac}, bandwidth {bandwidth}: write buffer stall free = {real}, "
                             f"quick check = {quick}")
    assert not wrong, f"{len(wrong)} of {checked} differ:\n" + "\n".join(wrong[:10])
    assert 0 < stalling < checked, "the workloads should include stalling and stall free runs"


def test_estimate_is_the_smallest_stall_free_bandwidth():
    """At the estimate the write buffer does not stall; one word per cycle less, it does."""
    problems, above_one = [], 0
    for demand, size, frac in random_workloads(120, seed=11):
        limit = demand.shape[1] + 2
        buffer = new_buffer(size, frac, 1)
        estimate = estimate_bandwidth(writes_per_cycle(demand), buffer.total_size_elems,
                                      buffer.drain_buf_size, max_bandwidth=limit)
        if write_buffer_stalls(demand, limit, size, frac):
            if estimate != limit:
                problems.append(f"stalls at the limit {limit}, but the estimate is {estimate}")
            continue
        if write_buffer_stalls(demand, estimate, size, frac):
            problems.append(f"the write buffer stalls at the estimate {estimate}")
        if estimate > 1:
            above_one += 1
            if not write_buffer_stalls(demand, estimate - 1, size, frac):
                problems.append(f"estimate {estimate}, but {estimate - 1} is stall free too")
    assert not problems, "\n".join(problems[:10])
    assert above_one > 10, "the workloads should include layers that need more than 1"


def test_writes_that_fit_in_the_buffer_need_one_word_per_cycle():
    writes = [8] * 10                                    # 80 words, buffer of 256
    assert estimate_bandwidth(writes, 256, 128, max_bandwidth=8) == 1
    assert estimate_bandwidth([], 256, 128, max_bandwidth=8) == 1


# ---- In a simulation ------------------------------------------------------------------------

ESTIMATE_COLUMN = "Min OFMAP DRAM BW (stall free)"


def words_per_cycle(trace):
    return np.count_nonzero(trace[:, 1:] != -1, axis=1)


def test_layer_of_issue_107_needs_one_word_per_cycle(tmp_path):
    """The reported layer: 72 outputs, output stationary, a 4 kB OFMAP buffer, 72 columns.

    The 72 outputs fit in the buffer, so the smallest stall free bandwidth is 1. They are
    drained after the layer, at the default bandwidth of one array row (72 words) per
    cycle, so the cycle counts of the layer are what they were.
    """
    topology = tmp_path / "fc.csv"
    topology.write_text("Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, "
                        "Channels, Num Filter, Strides,\nFC, 1, 1, 1, 1, 256, 72, 1,\n")
    case = harness.SimCase(
        name="issue-107", config="test/data/base.cfg", topology=str(topology),
        overrides=((PRESETS, "ArrayHeight", "32"), (PRESETS, "ArrayWidth", "72"),
                   (PRESETS, "Dataflow", "os"), (PRESETS, "IfmapSramSzkB", "64"),
                   (PRESETS, "FilterSramSzkB", "64"), (PRESETS, "OfmapSramSzkB", "4"),
                   ("run_presets", "InterfaceBandwidth", "CALC")))
    result = harness.run_case(case, tmp_path / "run")
    compute = result.records("COMPUTE_REPORT.csv")[0]
    bandwidth = result.records("BANDWIDTH_REPORT.csv")[0]
    detail = result.records("DETAILED_ACCESS_REPORT.csv")[0]

    assert bandwidth[ESTIMATE_COLUMN] == 1
    assert detail["DRAM OFMAP Writes"] == 72
    # As on main before the estimate: no stall, 358 cycles, 2258 with prefetch and drain
    assert (compute["Stall Cycles"], compute["Total Cycles"]) == (0, 358)
    assert compute["Total Cycles (incl. prefetch)"] == 2258
    assert bandwidth["Avg OFMAP DRAM BW"] == 72


@pytest.mark.parametrize("mode, printed", [("CALC", True), ("USER", False)])
def test_command_line_prints_the_estimate_in_calc_mode(tmp_path, mode, printed):
    """A CALC run prints each layer's estimate; a USER run, which has none, does not."""
    config = tmp_path / "run.cfg"
    config.write_text((harness.REPO_ROOT / "test/data/base.cfg").read_text()
                      .replace("InterfaceBandwidth: CALC", f"InterfaceBandwidth: {mode}"))
    command = [sys.executable, "-m", "scalesim.scale", "-c", str(config), "-i", "gemm",
               "-t", str(harness.REPO_ROOT / "test/data/gemm_small.csv"),
               "-p", str(tmp_path / "out"), "-s", "N"]
    completed = subprocess.run(command, cwd=harness.REPO_ROOT, capture_output=True, text=True,
                               timeout=600, check=False, env={**os.environ, "TQDM_DISABLE": "1"})
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert f"InterfaceBandwidth: {mode}" in config.read_text()
    lines = [line for line in completed.stdout.splitlines()
             if line.startswith("Min OFMAP DRAM BW (stall free): ")]
    assert (len(lines) > 0) == printed, completed.stdout[-1500:]
    assert all(line.endswith(" words/cycle") for line in lines)


@pytest.mark.parametrize("case", CALC_CASES, ids=[c.name for c in CALC_CASES])
def test_calc_mode_reports_the_smallest_stall_free_ofmap_bandwidth(case, simulate):
    """In every CALC case, each layer's estimate is the smallest stall free bandwidth.

    The writes per cycle are read back from the OFMAP SRAM trace. With them, the reported
    bandwidth is stall free and one word per cycle less is not. It does not exceed one
    array row, the default. While the layer runs, no cycle of the OFMAP DRAM trace moves
    more words than the estimate; after it, none moves more than the default.
    """
    result = simulate(case)
    array_width = int(case.setting(PRESETS, "ArrayWidth"))
    size = int(case.setting(PRESETS, "OfmapSramSzkB")) * 1024
    buffer = new_buffer(size, 0.5, 1)
    sizes = (buffer.total_size_elems, buffer.drain_buf_size)

    problems = []
    for layer, row in enumerate(result.records("BANDWIDTH_REPORT.csv")):
        folder = result.out_dir / f"layer{layer}"
        sram = harness.load_trace(folder / "OFMAP_SRAM_TRACE.csv")
        dram = harness.load_trace(folder / "OFMAP_DRAM_TRACE.csv")
        writes = writes_per_cycle(sram[:, 1:])
        estimate = row[ESTIMATE_COLUMN]
        if not 1 <= estimate <= array_width:
            problems.append(f"layer {layer}: estimate {estimate}, outside 1 to {array_width}")
            continue
        if not is_stall_free(writes, estimate, *sizes):
            problems.append(f"layer {layer}: {estimate} words/cycle would stall")
        if estimate > 1 and is_stall_free(writes, estimate - 1, *sizes):
            problems.append(f"layer {layer}: estimate {estimate}, but {estimate - 1} is enough")

        # The drain of what is left starts in the cycle of the last write
        last_write = sram[:, 0].max()
        moved = words_per_cycle(dram)
        during, after = moved[dram[:, 0] < last_write], moved[dram[:, 0] >= last_write]
        if during.size and during.max() > estimate:
            problems.append(f"layer {layer}: {during.max()} words in a cycle while the layer "
                            f"runs, more than the estimate {estimate}")
        if after.size and after.max() > array_width:
            problems.append(f"layer {layer}: {after.max()} words in a cycle after the layer, "
                            f"more than the default {array_width}")
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("case", CALC_CASES, ids=[c.name for c in CALC_CASES])
def test_calc_mode_counts_the_ofmap_words_written_to_dram(case, simulate):
    """In CALC mode DRAM OFMAP Writes is the number of OFMAP words of the layer."""
    result = simulate(case)
    problems = []
    for layer, row in enumerate(result.records("DETAILED_ACCESS_REPORT.csv")):
        sram = harness.load_trace(result.out_dir / f"layer{layer}" / "OFMAP_SRAM_TRACE.csv")
        words = int(np.count_nonzero(sram[:, 1:] != -1))
        if row["DRAM OFMAP Writes"] != words:
            problems.append(f"layer {layer}: {words:,} OFMAP words, but DRAM OFMAP Writes is "
                            f"{row['DRAM OFMAP Writes']:,}")
    assert not problems, "\n".join(problems)
