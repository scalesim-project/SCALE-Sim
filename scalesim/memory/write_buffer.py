"""
The `write_buffer` class simulates the memory operations of the OFMAP SRAM for a double-buffered
write system in systolic array-based computations.
"""
# TODO: Verification Pending
import math
from array import array

import numpy as np

from scalesim.memory.trace_store import trace_store
from scalesim.memory.write_port import write_port


class write_buffer:
    """
    Class which runs the memory simulation of the OFMAP SRAM.
    """
    #
    def __init__(self):
        """
        __init__ method.
        """
        # Buffer properties: User specified
        self.total_size_bytes = 128
        self.word_size = 1
        self.active_buf_frac = 0.9

        # Buffer properties: Calculated
        self.total_size_elems = math.floor(self.total_size_bytes / self.word_size)
        self.active_buf_size = int(math.ceil(self.total_size_elems * self.active_buf_frac))
        self.drain_buf_size = self.total_size_elems - self.active_buf_size

        # Backing interface properties
        self.backing_buffer = write_port()
        self.req_gen_bandwidth = 100

        # Status of the buffer
        self.free_space = self.total_size_elems

        # Contents of the buffer: the words in the order in which they were written. They are
        # arranged in lines of req_gen_bandwidth words, which is what one cycle of a drain moves.
        # A drain closes the line that is being filled, so a line can be shorter.
        self.words = array('d')
        self.line_idx = 0                   # words in the line that is being filled
        self.closed_line_id = 0             # number of lines closed so far
        self.short_lines = {}               # line id -> words, of the lines closed early
        self.drain_buf_start_line_id = 0    # first line that is not drained yet

        # Access counts
        self.num_access = 0

        # Trace of the DRAM requests
        self.trace = trace_store()

        # Flags
        # This variable determines where the new requests should be buffered
        # 0: Directly in the drain buffer
        # 1: In the active buffer, while the drain buffer is flushed
        self.state = 0
        self.drain_end_cycle = 0

        self.trace_valid = False

    #
    def set_params(self, backing_buf_obj,
                   total_size_bytes=128, word_size=1, active_buf_frac=0.9,
                   backing_buf_bw=100
                   ):
        """
        Method to set the ofmap memory simulation parameters for housekeeping.
        """
        self.total_size_bytes = total_size_bytes
        self.word_size = word_size

        assert 0.5 <= active_buf_frac < 1, "Valid active buf frac [0.5,1)"
        self.active_buf_frac = active_buf_frac

        self.backing_buffer = backing_buf_obj
        self.req_gen_bandwidth = backing_buf_bw

        self.total_size_elems = math.floor(self.total_size_bytes / self.word_size)
        self.active_buf_size = int(math.ceil(self.total_size_elems * self.active_buf_frac))
        self.drain_buf_size = self.total_size_elems - self.active_buf_size
        self.free_space = self.total_size_elems

    #
    def reset(self):
        """
        Method to reset the write buffer parameters.
        """
        self.total_size_bytes = 128
        self.word_size = 1
        self.active_buf_frac = 0.9

        self.backing_buffer = write_buffer()
        self.req_gen_bandwidth = 100

        self.free_space = self.total_size_elems
        self.drain_end_cycle = 0

        self.words = array('d')
        self.line_idx = 0
        self.closed_line_id = 0
        self.short_lines = {}
        self.drain_buf_start_line_id = 0

        self.trace = trace_store()

        self.num_access = 0
        self.state = 0

        self.trace_valid = False

    #
    def store_words(self, words):
        """
        Method to add a list of words to the buffer.
        """
        self.words.fromlist(words)
        self.free_space -= len(words)
        num_lines, self.line_idx = divmod(self.line_idx + len(words), self.req_gen_bandwidth)
        self.closed_line_id += num_lines

    #
    def close_line(self):
        """
        Method to close the line that is being filled, if there is one, so that it can be drained.
        """
        if self.line_idx > 0:
            self.short_lines[self.closed_line_id] = self.line_idx
            self.closed_line_id += 1
            self.line_idx = 0

    #
    def service_writes(self, incoming_requests_arr_np, incoming_cycles_arr_np):
        """
        Method to service write requests coming from systolic array. Logic: Assuming no miss, keep
        adding to the active buffer. Once the active buffer is full, drain a part of it to the DRAM.
        """
        assert incoming_cycles_arr_np.shape[0] == incoming_requests_arr_np.shape[0], \
                                                  'Cycles and requests do not match'
        out_cycles_arr = []
        offset = 0

        for cycle, row in zip(np.asarray(incoming_cycles_arr_np).reshape(-1).tolist(),
                              incoming_requests_arr_np):
            current_cycle = self.service_write_line(cycle + offset, row[row != -1].tolist())
            offset = current_cycle - cycle
            out_cycles_arr.append(current_cycle)

        num_lines = incoming_requests_arr_np.shape[0]
        out_cycles_arr_np = np.asarray(out_cycles_arr).reshape((num_lines, 1))

        return out_cycles_arr_np

    #
    def service_write_line(self, current_cycle, words):
        """
        Method to service the write requests of one cycle, given as the list of addresses without
        null requests. It returns the cycle in which they are served.
        """
        trigger_level = self.total_size_elems - self.drain_buf_size
        idx = 0
        while idx < len(words):
            if current_cycle < self.drain_end_cycle:
                # A drain is running. The array has to wait for it if the buffer gets full
                stop = idx + max(1, self.free_space)
                self.store_words(words[idx:stop])
                if not self.free_space > 0:
                    current_cycle = self.drain_end_cycle
            else:
                # No drain is running. One starts with the write that takes the free space below
                # the trigger level
                stop = idx + max(1, self.free_space - trigger_level + 1)
                self.store_words(words[idx:stop])
                if self.free_space < trigger_level:
                    self.close_line()
                    self.drain_end_cycle = self.empty_drain_buf(empty_start_cycle=current_cycle)
            idx = stop

        return current_cycle

    #
    def empty_drain_buf(self, empty_start_cycle=0):
        """
        Method to drain the drain buffer once the active buffer is full.
        """
        lines_to_fill_dbuf = int(math.ceil(self.drain_buf_size / self.req_gen_bandwidth))
        start_line_id = self.drain_buf_start_line_id
        end_line_id = min(start_line_id + lines_to_fill_dbuf, self.closed_line_id)
        num_lines = end_line_id - start_line_id

        # Take the words of these lines out of the buffer. Short lines are filled up with -1
        line_sizes = np.full(num_lines, self.req_gen_bandwidth)
        for line_id in [x for x in self.short_lines if x < end_line_id]:
            line_sizes[line_id - start_line_id] = self.short_lines.pop(line_id)
        num_words = int(np.sum(line_sizes))
        requests_arr_np = np.full((num_lines, self.req_gen_bandwidth), -1.0)
        requests_arr_np[np.arange(self.req_gen_bandwidth) < line_sizes[:, np.newaxis]] = \
            np.array(self.words[:num_words])
        del self.words[:num_words]

        # Adjust for -1
        data_sz_to_drain = num_lines * self.req_gen_bandwidth - \
                           (self.req_gen_bandwidth - int(line_sizes[-1]))
        self.count_accesses(data_sz_to_drain, num_words)

        cycles_arr_np = (np.arange(num_lines) + empty_start_cycle).reshape((num_lines, 1))
        serviced_cycles_arr = self.backing_buffer.service_writes(requests_arr_np, cycles_arr_np)
        self.trace.append(serviced_cycles_arr, requests_arr_np)
        self.trace_valid = True

        service_end_cycle = np.amax(serviced_cycles_arr)
        self.free_space += data_sz_to_drain

        self.drain_buf_start_line_id = end_line_id
        return float(service_end_cycle)

    #
    def count_accesses(self, data_sz_to_drain, num_words):
        """
        Method to count the DRAM accesses of a drain. 'data_sz_to_drain' is the space that the
        drain frees, 'num_words' the number of addresses that it writes.
        """
        del num_words   # only WriteBufferEstimateBw counts the addresses
        self.num_access += data_sz_to_drain

    #
    def empty_all_buffers(self, cycle):
        """
        Method to drain all of the active buffer.
        """
        self.close_line()

        if self.closed_line_id == 0:
            return

        # 'cycle' is the last SRAM write. An earlier drain may still be running then, and the
        # DRAM interface cannot carry two drains at once: wait for it to finish.
        cycle = float(np.max(cycle))
        if self.trace_valid and cycle <= self.drain_end_cycle:
            cycle = float(self.drain_end_cycle) + 1

        while self.drain_buf_start_line_id < self.closed_line_id:
            self.drain_end_cycle = self.empty_drain_buf(empty_start_cycle=cycle)
            cycle = self.drain_end_cycle + 1

    #
    def release(self):
        """
        Method to free the memory that is only needed while requests are serviced.
        """
        self.words = array('d')

    #
    def get_trace_matrix(self):
        """
        Method to get the write buffer trace matrix. It contains addresses requsted by the systolic
        array and the cycles (first column) at which the requests are made.
        """
        if not self.trace_valid:
            print('No trace has been generated yet')
            return

        return self.trace.matrix()

    #
    def get_free_space(self):
        """
        Method to get free space of the write buffer.
        """
        return self.free_space

    #
    def get_num_accesses(self):
        """
        Method to get number of accesses of the write buffer if trace_valid flag is set.
        """
        assert self.trace_valid, 'Traces not ready yet'
        return self.num_access

    #
    def get_external_access_start_stop_cycles(self):
        """
        Method to get start and stop cycles of the write buffer if trace_valid flag is set.
        """
        assert self.trace_valid, 'Traces not ready yet'
        return self.trace.min_cycle, self.trace.max_cycle

    #
    def print_trace(self, filename):
        """
        Method to write the write buffer trace matrix to a file.
        """
        if not self.trace_valid:
            print('No trace has been generated yet')
            return
        self.trace.save(filename)
