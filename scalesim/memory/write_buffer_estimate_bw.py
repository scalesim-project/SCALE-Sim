"""
Estimate of the OFMAP DRAM bandwidth for the estimate bandwidth (CALC) mode.

In this mode the read buffers estimate the IFMAP and FILTER DRAM bandwidths
(read_buffer_estimate_bw.py). This file does the same for the write side: it finds the
smallest bandwidth, in words per cycle, at which the OFMAP write buffer takes all the
writes of a layer without stalling the array. The simulation of the layer then runs the
OFMAP DRAM interface at that bandwidth.

The search does not run the write buffer itself for every candidate bandwidth, which
would multiply the run time. It follows the buffer's bookkeeping with one number per
cycle, the count of writes in that cycle. The bookkeeping is that of write_buffer.py
(service_writes and empty_drain_buf); test/test_ofmap_bandwidth.py checks that the two
agree.
"""
import math

import numpy as np


def writes_per_cycle(ofmap_demand_mat):
    """Number of OFMAP writes in each cycle: the entries of each row that are not -1."""
    return np.count_nonzero(np.asarray(ofmap_demand_mat) != -1, axis=1)


def is_stall_free(writes, bandwidth, total_size_elems, drain_buf_size, latency=0):
    """
    Whether a write buffer with a DRAM interface of `bandwidth` words per cycle takes the
    writes without stalling.

    Args:
        writes: number of writes in cycle 0, 1, 2, ... (see writes_per_cycle).
        bandwidth: words that one cycle of a drain moves to DRAM (one trace line).
        total_size_elems: size of the write buffer in words.
        drain_buf_size: words of the buffer that one drain moves out.
        latency: latency of the DRAM write port in cycles.
    """
    free_space = total_size_elems
    trigger_level = total_size_elems - drain_buf_size  # a drain starts below this free space
    lines_per_drain = int(math.ceil(drain_buf_size / bandwidth))

    line_fill = 0          # words in the line that is being filled
    closed_lines = 0       # lines that are complete or were closed early by a drain
    short_lines = {}       # line id -> words, for the lines that were closed early
    next_line_to_drain = 0
    drain_end_cycle = 0

    for cycle, count in enumerate(writes):
        count = int(count)
        while count > 0:
            if cycle < drain_end_cycle:
                # A drain is running: the buffer may fill up, but must not get full
                if count >= free_space:
                    return False
                stored = count
            else:
                # No drain is running: one starts with the write that takes the free
                # space below the trigger level
                stored = min(count, max(1, free_space - trigger_level + 1))

            count -= stored
            free_space -= stored
            closed_lines += (line_fill + stored) // bandwidth
            line_fill = (line_fill + stored) % bandwidth

            if cycle >= drain_end_cycle and free_space < trigger_level:
                # Start a drain. The line being filled is closed as it is.
                if line_fill > 0:
                    short_lines[closed_lines] = line_fill
                    closed_lines += 1
                    line_fill = 0
                last_line = min(next_line_to_drain + lines_per_drain, closed_lines)
                num_lines = last_line - next_line_to_drain
                drained = num_lines * bandwidth
                if last_line - 1 in short_lines:    # only the last line's gap is counted
                    drained -= bandwidth - short_lines[last_line - 1]
                free_space += drained
                next_line_to_drain = last_line
                drain_end_cycle = cycle + num_lines - 1 + latency

    return True


def estimate_bandwidth(writes, total_size_elems, drain_buf_size, max_bandwidth, latency=0):
    """
    The smallest bandwidth, from 1 to `max_bandwidth` words per cycle, at which the write
    buffer takes the writes without stalling.

    It is found by bisection, so the result is stall free and one word per cycle less is
    not. If even `max_bandwidth` stalls, `max_bandwidth` is returned.
    """
    max_bandwidth = int(max_bandwidth)
    if max_bandwidth <= 1 or not is_stall_free(writes, max_bandwidth, total_size_elems,
                                               drain_buf_size, latency):
        return max(max_bandwidth, 1)

    stalls, stall_free = 0, max_bandwidth
    while stall_free - stalls > 1:
        middle = (stalls + stall_free) // 2
        if is_stall_free(writes, middle, total_size_elems, drain_buf_size, latency):
            stall_free = middle
        else:
            stalls = middle
    return stall_free
