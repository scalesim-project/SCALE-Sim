"""
The 'WriteBufferEstimateBw' class is the OFMAP write buffer of the estimate bandwidth
(CALC) mode. It is used in that mode only; write_buffer.py serves the USER mode.

In this mode the read buffers estimate the IFMAP and FILTER DRAM bandwidths
(read_buffer_estimate_bw.py). This buffer does the same for the write side (issue #107):

- While the layer runs, the DRAM interface works at the smallest bandwidth, in words per
  cycle, at which the buffer takes all the writes of the layer without stalling the array.
  That bandwidth is the estimate.
- What is left in the buffer when the layer has finished is drained at the default
  bandwidth. Nothing can stall then, so this is a convention, as the first fill of a
  read buffer at its default bandwidth is.

The estimate is found without running the buffer for every candidate bandwidth, which
would multiply the run time: is_stall_free follows the buffer's bookkeeping
(service_writes and empty_drain_buf of write_buffer.py) with one number per cycle, the
count of writes in that cycle. test/test_ofmap_bandwidth.py checks that the two agree.
"""
import math

import numpy as np

from scalesim.memory.write_buffer import write_buffer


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


class WriteBufferEstimateBw(write_buffer):
    """
    Class which services the OFMAP writes in the estimate bandwidth mode.
    """
    #
    def __init__(self):
        """
        __init__ method.
        """
        super().__init__()
        # Bandwidth given by set_params: the upper limit of the estimate, and the
        # bandwidth at which the buffer is emptied after the layer
        self.default_bandwidth = self.req_gen_bandwidth
        # Smallest bandwidth at which the writes of the layer do not stall the array
        self.estimated_bandwidth = self.req_gen_bandwidth

    #
    def set_params(self, backing_buf_obj,
                   total_size_bytes=128, word_size=1, active_buf_frac=0.9,
                   backing_buf_bw=100
                   ):
        """
        Method to set the ofmap memory simulation parameters for housekeeping.
        `backing_buf_bw` is the default bandwidth.
        """
        super().set_params(backing_buf_obj=backing_buf_obj, total_size_bytes=total_size_bytes,
                           word_size=word_size, active_buf_frac=active_buf_frac,
                           backing_buf_bw=backing_buf_bw)
        self.default_bandwidth = backing_buf_bw
        self.estimated_bandwidth = backing_buf_bw

    #
    def estimate_bandwidth(self, ofmap_demand_mat):
        """
        Method to find the smallest stall free bandwidth for the writes of a layer and to
        run the DRAM interface at it while the layer is served. To be called before the
        first write is serviced. In this mode the reads never stall, so the array writes
        row i of the demand matrix in cycle i.
        """
        assert self.trace_matrix_empty and self.trace_matrix_cache_empty and self.line_idx == 0, \
               'The bandwidth has to be estimated before writes are serviced'
        self.estimated_bandwidth = estimate_bandwidth(
            writes=writes_per_cycle(ofmap_demand_mat),
            total_size_elems=self.total_size_elems,
            drain_buf_size=self.drain_buf_size,
            max_bandwidth=self.default_bandwidth,
            latency=self.backing_buffer.latency)
        self.req_gen_bandwidth = self.estimated_bandwidth
        return self.estimated_bandwidth

    #
    def get_estimated_bandwidth(self):
        """
        Method to get the smallest bandwidth, in words per cycle, at which the writes of
        the layer do not stall the array.
        """
        return self.estimated_bandwidth

    #
    def empty_all_buffers(self, cycle):
        """
        Method to drain what is left in the buffer after the last write of the layer, at
        the default bandwidth.
        """
        self.append_to_trace_mat(force=True)

        if self.trace_matrix_empty:
            return

        # 'cycle' is the last SRAM write. An earlier drain may still be running then, and the
        # DRAM interface cannot carry two drains at once: wait for it to finish.
        cycle = float(np.max(cycle))
        if self.trace_valid and cycle <= self.drain_end_cycle:
            cycle = float(self.drain_end_cycle) + 1

        width = max(self.default_bandwidth, self.trace_matrix.shape[1])
        drained = self.trace_matrix[:self.drain_buf_start_line_id, :]
        left = self.trace_matrix[self.drain_buf_start_line_id:, :]
        words = left[left != -1]

        # The lines drained while the layer ran keep their words; the trace gets as many
        # columns as the default bandwidth, with empty (-1) entries after them.
        if drained.shape[1] < width:
            padding = np.ones((drained.shape[0], width - drained.shape[1])) * -1
            drained = np.concatenate((drained, padding), axis=1)

        if words.size == 0:
            self.trace_matrix = drained
            return

        num_lines = int(math.ceil(words.size / width))
        lines = np.ones(num_lines * width) * -1
        lines[:words.size] = words
        lines = lines.reshape((num_lines, width))
        self.trace_matrix = np.concatenate((drained, lines), axis=0)

        cycles_arr_np = (np.arange(num_lines) + cycle).reshape((num_lines, 1))
        serviced_cycles_arr = self.backing_buffer.service_writes(lines, cycles_arr_np)
        serviced_cycles_arr = np.asarray(serviced_cycles_arr).reshape((num_lines, 1))
        if not self.trace_valid:
            self.cycles_vec = serviced_cycles_arr
            self.trace_valid = True
        else:
            self.cycles_vec = np.concatenate((self.cycles_vec, serviced_cycles_arr), axis=0)

        self.drain_end_cycle = np.amax(serviced_cycles_arr)
        self.free_space += words.size
        self.drain_buf_start_line_id = self.trace_matrix.shape[0]

    #
    def get_num_accesses(self):
        """
        Method to get the number of words written to DRAM: the entries of the trace that
        hold an address.
        """
        assert self.trace_valid, 'Traces not ready yet'
        return int(np.count_nonzero(self.trace_matrix != -1))
