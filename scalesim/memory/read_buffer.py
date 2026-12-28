"""
Double buffer read memory implementation
"""
# TODO: Verification Pending
import math
import numpy as np

from scalesim.compute.demand_stream import array_order, group_order, line_order, order_windows
from scalesim.memory.read_port import read_port
from scalesim.memory.trace_store import trace_store


class read_buffer:
    """
    Class which runs the memory simulation of double buffered ifmap/filter SRAM. The double
    buffering helps to hide the DRAM latency when the SRAM is servicing requests from the systolic
    array using one of the buffers while the other buffer prefetches from the DRAM.
    """
    #
    def __init__(self):
        """
        __init__ method.
        """
        # Buffer properties: User specified
        self.total_size_bytes = 128
        self.word_size = 1    # Bytes
        self.active_buf_frac = 0.9
        self.hit_latency = 1  # Cycles after which a request is served if already in the buffer

        # Buffer properties: Calculated
        self.total_size_elems = math.floor(self.total_size_bytes / self.word_size)
        self.active_buf_size = int(math.ceil(self.total_size_elems * 0.9))
        self.prefetch_buf_size = self.total_size_elems - self.active_buf_size

        # Backing interface properties
        self.backing_buffer = read_port()
        self.req_gen_bandwidth = 100            # words per cycle
        self.sram_bandwidth = 100               # words per SRAM line (layout modeling)

        # Status of the buffer
        self.line_starts = np.zeros(1, dtype=np.int64)  # where each line starts in fetch_order
        self.hashed_buffer = {}                 # layout modeling: contents of the active lines
        self.active_places = {}                 # layout modeling: address -> (line, position)
        self.active_addresses = {-1}            # addresses in the active buffer
        self.num_lines = 0
        self.num_words = 0                      # number of addresses in fetch_order
        self.has_layout_lines = False           # the lines are the ones of a custom layout
        self.num_active_buf_lines = 1
        self.num_prefetch_buf_lines = 1
        self.active_buffer_set_limits = []
        self.prefetch_buffer_set_limits = []

        # Variables to enable prefetching
        self.fetch_order = array_order(np.ones((1, 1)))
        self.last_prefetch_cycle = -1

        # Access counts
        self.num_access = 0

        # Trace of the DRAM requests
        self.trace = trace_store()

        # Flags
        self.active_buf_full_flag = False
        self.hashed_buffer_valid = False
        self.trace_valid = False
        self.use_ramulator_trace = False
        self.enable_layout_evaluation = False

    #
    def set_params(self, backing_buf_obj,
                   total_size_bytes=1, word_size=1, active_buf_frac=0.9,
                   hit_latency=1, backing_buf_bw=1, num_bank=1, num_port=2,
                   enable_layout_evaluation=False, use_ramulator_trace = False,
                   sram_bandwidth=None
                   ):
        """
        Method to set the ifmap/filter double buffered memory simulation parameters for
        housekeeping.
        """

        self.total_size_bytes = total_size_bytes
        self.word_size = word_size

        assert 0.5 <= active_buf_frac < 1, "Valid active buf frac [0.5,1)"
        self.active_buf_frac = round(active_buf_frac, 2)
        self.hit_latency = hit_latency

        # Calculate these based on the values provided
        self.total_size_elems = math.floor(self.total_size_bytes / self.word_size)
        self.active_buf_size = int(math.ceil(self.total_size_elems * self.active_buf_frac))
        self.prefetch_buf_size = self.total_size_elems - self.active_buf_size

        self.backing_buffer = backing_buf_obj
        self.req_gen_bandwidth = backing_buf_bw # words per cycle on the DRAM interface

        # Layout modeling
        # sram_bandwidth is the number of words in one SRAM line, across all banks. It is kept
        # separate from the DRAM bandwidth above; a caller that passes none gets one value for
        # both, as before.
        self.sram_bandwidth = backing_buf_bw if sram_bandwidth is None else sram_bandwidth
        self.num_bank = num_bank
        self.num_port = num_port # number of ports per bank
        self.bw_per_bank = self.sram_bandwidth // self.num_bank # bandwidth per bank
        self.enable_layout_evaluation = enable_layout_evaluation
        assert self.bw_per_bank * self.num_bank == self.sram_bandwidth, f"overall SRAM bandwidth must be divisible by total number of banks, number of banks = {self.num_bank}, bandwidth of each as {self.bw_per_bank}, total SRAM bandwidth = {self.sram_bandwidth}"

        # Ramulator trace
        self.use_ramulator_trace = use_ramulator_trace

    #
    def reset(self): # TODO: check if all resets are working propoerly
        """
        Method to reset the read buffer parameters.
        """
        # Buffer properties: User specified
        self.total_size_bytes = 128
        self.word_size = 1  # Bytes
        self.active_buf_frac = 0.9
        self.hit_latency = 1  # Cycles after which a request is served if already in the buffer

        # Buffer properties: Calculated
        self.total_size_elems = math.floor(self.total_size_bytes / self.word_size)
        self.active_buf_size = int(math.ceil(self.total_size_elems * 0.9))
        self.prefetch_buf_size = self.total_size_elems - self.active_buf_size

        # Backing interface properties
        self.backing_buffer = read_port()
        self.req_gen_bandwidth = 100  # words per cycle
        self.sram_bandwidth = 100  # words per SRAM line (layout modeling)

        # Status of the buffer
        self.line_starts = np.zeros(1, dtype=np.int64)
        self.hashed_buffer = {}
        self.active_addresses = {-1}
        self.active_buffer_set_limits = []
        self.prefetch_buffer_set_limits = []

        # Variables to enable prefetching
        self.fetch_order = array_order(np.ones((1, 1)))
        self.last_prefetch_cycle = -1

        # Access counts
        self.num_access = 0

        # Trace of the DRAM requests
        self.trace = trace_store()

        # Flags
        self.active_buf_full_flag = False
        self.hashed_buffer_valid = False
        self.trace_valid = False
        self.use_ramulator_trace = False

    #
    def set_fetch_matrix(self, fetch_matrix_np):
        """
        Method to set the fetch matrix responsible for prefetching from the DRAM.
        """
        # The operand matrix determines what to pre-fetch into both active and prefetch buffers
        # In 'user' mode, this will be set in the set_params

        self.set_fetch_order(array_order(fetch_matrix_np))

    #
    def set_fetch_order(self, fetch_order):
        """
        Method to set the addresses to prefetch from the DRAM, in this order. This is a
        'prefetch_order' or an 'array_order'.
        """
        elems_per_line, active_lines, prefetch_lines = self._line_numbers()
        self.fetch_order = fetch_order.for_buffer(active_lines * elems_per_line,
                                                  prefetch_lines * elems_per_line)

        # Once the fetch order is set, populate the data structure for faster lookups and
        # servicing
        self.prepare_hashed_buffer()

    #
    @property
    def fetch_matrix(self):
        """
        The addresses to prefetch, with the words of one cycle of the DRAM interface in each row.
        The last row is filled up with null requests (-1).
        """
        num_lines = int(math.ceil(self.fetch_order.size / self.req_gen_bandwidth))
        return self._read_fetch_order(0, num_lines * self.req_gen_bandwidth).reshape(
            (num_lines, self.req_gen_bandwidth))

    #
    def _read_fetch_order(self, start, stop):
        """
        Method to get the addresses at indices start to stop - 1 of the fetch order. There are
        null requests (-1) after its end.
        """
        addresses = self.fetch_order.read(start, min(stop, self.fetch_order.size))
        missing = stop - start - addresses.size
        return np.concatenate((addresses, np.full(missing, -1, dtype=addresses.dtype)))

    #
    def _line_numbers(self):
        """
        Method to get the number of addresses in a line, and the maximum number of lines that are
        in the active buffer and in the prefetch buffer.
        """
        elems_per_set = math.ceil(self.total_size_elems / 100)
        if self.enable_layout_evaluation:
            # Each half of the SRAM holds whole lines of the layout only
            elems_per_set = self.sram_bandwidth
            if self.prefetch_buf_size < elems_per_set:
                raise ValueError(f"Half of an SRAM with a custom layout has {self.prefetch_buf_size} words. "
                                 f"It must hold a line, which has {elems_per_set} words")
            return elems_per_set, self.active_buf_size // elems_per_set, \
                   self.prefetch_buf_size // elems_per_set

        return elems_per_set, int(math.ceil(self.active_buf_size / elems_per_set)), \
               int(math.ceil(self.prefetch_buf_size / elems_per_set))

    #
    def prepare_hashed_buffer(self):
        # layout modeling: hashed_buffer is being modified to serve as on-chip buffer.
        """
        Method to divide the fetch order into lines for fast lookups. A line has a fixed number
        of addresses; null requests (-1) do not count. A custom layout has its own lines. Only the
        start of each line is stored here: the contents of a line are looked up when it enters the
        active buffer.
        """
        elems_per_set, max_num_active_buf_lines, max_num_prefetch_buf_lines = self._line_numbers()

        line_starts = [np.zeros(1, dtype=np.int64)]
        num_seen = 0
        self.has_layout_lines = isinstance(self.fetch_order, line_order)
        for start, addresses in () if self.has_layout_lines else order_windows(self.fetch_order):
            positions = np.flatnonzero(addresses != -1) + start
            # A line ends with every elems_per_set-th address
            first_end = elems_per_set - 1 - num_seen % elems_per_set
            # (the sum is a new array, so 'positions' is not kept)
            line_starts.append(positions[first_end::elems_per_set] + 1)
            num_seen += positions.size
        # The addresses after the last full line are a line as well
        self.line_starts = np.concatenate(line_starts)
        if num_seen > 0 and num_seen % elems_per_set == 0:
            self.line_starts = self.line_starts[:-1]    # There are none
        if self.has_layout_lines:
            self.line_starts = self.fetch_order.line_starts
            num_seen = self.fetch_order.num_words
        num_lines = self.line_starts.size

        if num_lines > max_num_active_buf_lines:
            self.num_active_buf_lines = max_num_active_buf_lines
        else:
            self.num_active_buf_lines = num_lines

        remaining_lines = num_lines - self.num_active_buf_lines

        if remaining_lines > max_num_prefetch_buf_lines:
            self.num_prefetch_buf_lines = max_num_prefetch_buf_lines
        else:
            self.num_prefetch_buf_lines = remaining_lines

        self.num_lines = num_lines
        self.num_words = num_seen
        self.hashed_buffer_valid = True

    #
    def _addresses_in_lines(self, start_id, end_id):
        """
        Method to get the addresses in lines start_id to end_id - 1 of the fetch order, without
        the null requests (-1).
        """
        addresses = self._read_lines(start_id, end_id)
        return addresses[addresses != -1]

    #
    def _read_lines(self, start_id, end_id):
        """
        Method to get the addresses in lines start_id to end_id - 1 of the fetch order.
        """
        if start_id >= end_id:
            return np.zeros(0, dtype=np.int64)
        start = int(self.line_starts[start_id])
        end = int(self.line_starts[end_id]) if end_id < self.num_lines else self.fetch_order.size
        return self.fetch_order.read(start, end)

    #
    def _columns_in_line(self, line_id):
        """
        Method to get the column of each address in a line. In a custom layout, a place without data
        (-1) takes a column as well.
        """
        if self.has_layout_lines:
            addresses = self._read_lines(line_id, line_id + 1)
        else:
            addresses = self._addresses_in_lines(line_id, line_id + 1)
        columns = {}
        for column, addr in enumerate(addresses.tolist()):
            if addr != -1:
                columns.setdefault(addr, column)
        return columns

    #
    def load_active_buffer(self):
        """
        Method to look up the contents of the lines that are in the active buffer now.
        """
        start_id, end_id = self.active_buffer_set_limits
        if start_id < end_id:
            line_ranges = [(start_id, end_id)]
        else:
            line_ranges = [(start_id, self.num_lines), (0, end_id)]

        if not self.enable_layout_evaluation:
            # A null request (-1) always counts as served
            self.active_addresses = {-1}
            for first, last in line_ranges:
                self.active_addresses.update(self._addresses_in_lines(first, last).tolist())
            return

        # Layout modeling needs the place of each address: the first active line that has it, and
        # its column in this line. A line of a custom layout stays the same if it is fetched again
        lines = {}
        for first, last in line_ranges:
            for line_id in range(first, last):
                if line_id in self.hashed_buffer:
                    lines[line_id] = self.hashed_buffer[line_id]
                else:
                    line = self.fetch_order.layout_lines[line_id] if self.has_layout_lines else line_id
                    lines[line_id] = {addr: (line, column) for addr, column
                                      in self._columns_in_line(line_id).items()}
        self.hashed_buffer = lines
        self.active_places = {}
        for line_id in reversed(lines):
            self.active_places.update(lines[line_id])

    #
    def active_buffer_hit(self, addr):
        """
        Method to check if the address is hit or miss in the active read buffer. With layout
        modeling, it returns the line and the position of the address, or (-1, -1) for a miss.
        """
        assert self.active_buf_full_flag, 'Active buffer is not ready yet'

        if self.enable_layout_evaluation:
            return self.active_places.get(addr, (-1, -1))
        return addr in self.active_addresses

    #
    def service_reads(self,
                      incoming_requests_arr_np,   # 2D array with the requests
                      incoming_cycles_arr):       # 1D vector with the cycles at which req arrived
        """
        Method to service read requests coming from systolic array. Logic: Always check if an addr
        is in active buffer. If hit, return with hit latency Else, make the contents of prefetch
        buffer as active and then check Continue making new prefetches until there is a hit.
        """
        # Service the incoming read requests
        # returns a cycles array corresponding to the requests buffer
        # Logic: Always check if an addr is in active buffer.
        #        If hit, return with hit latency
        #        Else, make the contents of prefetch buffer as active and then check
        #              finish till an ongoing prefetch is done before reassiging prefetch buffer
        cycles = np.asarray(incoming_cycles_arr).reshape(-1).tolist()
        requests = np.asarray(incoming_requests_arr_np)

        dram_stall_cycles = 0
        if not self.active_buf_full_flag:
            # Needs to use the entire operand matrix
            # keeping in mind the tile order and everything
            dram_stall_cycles = self.prefetch_active_buffer(start_cycle=cycles[0])
        if not self.use_ramulator_trace:
            dram_stall_cycles = 0

        out_cycles_arr = []
        offset = self.hit_latency
        for cycle, request_line in zip(cycles, requests):
            if self.enable_layout_evaluation:
                offset = self._service_line_with_layout(cycle, request_line.tolist(), offset)
            else:
                offset = self._service_line(cycle, request_line.tolist(), offset)
            out_cycles_arr.append(cycle + offset + dram_stall_cycles)

        return np.asarray(out_cycles_arr).reshape((len(out_cycles_arr), 1))

    #
    def service_read_line(self, cycle, request_line):
        """
        Method to service the read requests of one cycle, given as a list of addresses. It returns
        the cycle in which they are served. This is service_reads() for a single cycle, without
        the overhead of numpy arrays.
        """
        dram_stall_cycles = 0
        if not self.active_buf_full_flag:
            dram_stall_cycles = self.prefetch_active_buffer(start_cycle=cycle)
        if not self.use_ramulator_trace:
            dram_stall_cycles = 0

        if self.enable_layout_evaluation:
            offset = self._service_line_with_layout(cycle, request_line, self.hit_latency)
        else:
            offset = self._service_line(cycle, request_line, self.hit_latency)
        return cycle + offset + dram_stall_cycles

    #
    def _wait_for_prefetch(self, cycle, offset):
        """
        Method to make a new prefetch. It returns the new offset between the cycle of a request
        and the cycle in which it is served.
        """
        self.new_prefetch()
        potential_stall_cycles = self.last_prefetch_cycle - (cycle + offset)
        if potential_stall_cycles > 0:
            offset += potential_stall_cycles
        return offset

    #
    def _service_line(self, cycle, request_line, offset):
        """
        Method to service the requests of one cycle. It returns the new offset.
        """
        # Most of the time all the addresses are in the active buffer
        if self.active_addresses.issuperset(request_line):
            return offset

        for addr in request_line:
            if addr == -1:
                continue
            # --> While loop ensures multiple prefetches if needed
            while not self.active_buffer_hit(addr):
                offset = self._wait_for_prefetch(cycle, offset)
        return offset

    #
    def _service_line_with_layout(self, cycle, request_line, offset):
        """
        Method to service the requests of one cycle with layout modeling: requests to more lines
        of a bank than it has ports take extra cycles. It returns the new offset.
        """
        concurrent_line_addr = [set() for _ in range(self.num_bank)] # bank conflict modeling
        for addr in request_line:
            if addr == -1:
                continue

            line_addr, column_addr = self.active_buffer_hit(addr)
            while line_addr == -1:
                offset = self._wait_for_prefetch(cycle, offset)
                line_addr, column_addr = self.active_buffer_hit(addr)

            # Layout Modeling 1 -- data mapping to multiple bank 
            # The 2D array is interleaved mapped to multiple banks. 
            # e.g. (interleave mapping) addr 0 -> bank 0; addr 1 -> bank 1; addr 2 -> bank 2 ...
            # instead of (contiguous mapping) addr 0,...,lines in a bank - 1 -> bank 0.
            # because data access in compiled layout turns to be contiguious, which accesses the continuous addresses.
            # In (contiguous mapping), such multi-bank mapping would result in more bank conflict slowdown.
            bank_id = column_addr // self.bw_per_bank
            assert bank_id < self.num_bank, f"bank id = {bank_id} for column_addr = {column_addr} needs to be smaller than total number of bank = {self.num_bank}"
            concurrent_line_addr[bank_id].add(line_addr)
        max_line_request_among_all_banks = max(len(lines) for lines in concurrent_line_addr)
        return offset + math.ceil(max_line_request_among_all_banks/self.num_port) - 1

    #
    def _requests_for_lines(self, first_line, num_lines):
        """
        Method to get the DRAM requests for these lines of the fetch order, with the words of one
        cycle of the DRAM interface in each row. After the last line, it goes on with line 0.
        """
        bw = self.req_gen_bandwidth
        first_line %= self.num_lines
        end_line = first_line + num_lines
        addresses = np.concatenate(
            (self._addresses_in_lines(first_line, min(end_line, self.num_lines)),
             self._addresses_in_lines(0, end_line - self.num_lines)))

        # Each word keeps its column on the interface: a line can start in the middle of a row. The
        # lines of a custom layout can have any number of words, so they start in a new row
        first_col = 0 if self.has_layout_lines else first_line * self._line_numbers()[0] % bw
        num_rows = max(1, math.ceil((first_col + addresses.size) / bw))
        requests = np.full(num_rows * bw, -1, dtype=np.int64)
        requests[first_col:first_col + addresses.size] = addresses

        self.num_access += addresses.size
        return requests.reshape((num_rows, bw))

    #
    def prefetch_active_buffer(self, start_cycle):
        """
        Method to prefetch the active read buffer before servicing individual memory requests.
        """
        # Depending on size of the active buffer, calculate the number of lines from op mat to fetch
        # Also, calculate the cycles arr for requests

        # 1. Prepare the requests for the lines that are in the active buffer first
        prefetch_requests = self._requests_for_lines(0, self.num_active_buf_lines)
        num_lines = prefetch_requests.shape[0]

        # 2. Preparing the cycles array
        #    The start_cycle variable ensures that all the requests have been made before any
        #    incoming reads came
        cycles_arr = np.arange(num_lines, dtype=float).reshape((num_lines, 1))
        cycles_arr += start_cycle - num_lines - self.backing_buffer.get_latency()

        # 3. Send the request and get the response cycles count
        response_cycles_arr = \
            self.backing_buffer.service_reads(incoming_cycles_arr=cycles_arr,
                                              incoming_requests_arr_np=prefetch_requests)

        # 4. Update the variables
        #self.last_prefetch_cycle = int(response_cycles_arr[-1][0])
        self.last_prefetch_cycle = int(np.max(response_cycles_arr))

        # Update the trace
        self.trace.append(response_cycles_arr, prefetch_requests)
        self.trace_valid = True

        # Set active buffer contents
        active_buf_start_line_id = 0
        active_buf_end_line_id = self.num_active_buf_lines
        self.active_buffer_set_limits = [active_buf_start_line_id, active_buf_end_line_id]

        prefetch_buf_start_line_id = active_buf_end_line_id
        prefetch_buf_end_line_id = prefetch_buf_start_line_id + self.num_prefetch_buf_lines
        self.prefetch_buffer_set_limits = [prefetch_buf_start_line_id, prefetch_buf_end_line_id]

        self.active_buf_full_flag = True
        self.load_active_buffer()

        return (self.last_prefetch_cycle - cycles_arr[-1][0] - 1)   

    #
    def start_group(self, group, cycle):
        """
        Method to go on with the addresses of the next group of the layer in this cycle: the next
        channel of a depth-wise convolution. The buffer is filled with the first of them before,
        as soon as the DRAM interface is free. It returns the number of cycles to wait for them.
        """
        if not isinstance(self.fetch_order, group_order):
            return 0    # A custom layout has one order for the whole layer

        # The lines stay the same: only the addresses in them are different
        self.fetch_order = self.fetch_order.of_group(group)
        num_requests = math.ceil(min(self.num_active_buf_lines * self._line_numbers()[0],
                                     self.num_words) / self.req_gen_bandwidth)
        earliest = self.last_prefetch_cycle + 1 + num_requests + self.backing_buffer.get_latency()
        self.prefetch_active_buffer(start_cycle=max(cycle, earliest))

        return max(0, int(self.last_prefetch_cycle - (cycle + self.hit_latency)))

    #
    def new_prefetch(self):
        """
        Method to do a new prefetch. In a new prefetch, some portion of the original data needs to
        be deleted to accomodate the prefetched data In this case we overwrite some data in the
        active buffer with the prefetched data and then create a new prefetch request.
        """
        # In a new prefetch, some portion of the original data needs to be deleted to accomodate the
        # prefetched data.
        # In this case we overwrite some data in the active buffer with the prefetched data
        # And then create a new prefetch request
        # Also return when the prefetched data was made available

        # 1. Rewrite the active buffer
        assert self.active_buf_full_flag, 'Active buffer is empty'
        active_start, active_end = self.active_buffer_set_limits
        new_lines_start = active_end

        active_start = int((active_start + self.num_prefetch_buf_lines) % self.num_lines)
        active_end = int((active_start + self.num_active_buf_lines) % self.num_lines)
        prefetch_start = active_end
        prefetch_end = int((prefetch_start + self.num_prefetch_buf_lines) % self.num_lines)

        self.active_buffer_set_limits = [active_start, active_end]
        self.prefetch_buffer_set_limits = [prefetch_start, prefetch_end]
        self.load_active_buffer()

        # 2. Create the request: exactly the lines that are new in the active buffer
        prefetch_requests = self._requests_for_lines(new_lines_start, self.num_prefetch_buf_lines)
        num_lines = prefetch_requests.shape[0]

        # 3. Create the request cycles
        cycles_arr = np.arange(num_lines, dtype=float).reshape((num_lines, 1))
        cycles_arr += self.last_prefetch_cycle + 1

        # 4. Send the request
        response_cycles_arr = \
            self.backing_buffer.service_reads(incoming_cycles_arr=cycles_arr,
                                              incoming_requests_arr_np=prefetch_requests)

        # 5. Update the variables
        self.last_prefetch_cycle = np.amax(response_cycles_arr)
        #assert response_cycles_arr.shape == cycles_arr.shape, \
        #       'The request and response cycles dims do not match'

        self.trace.append(response_cycles_arr, prefetch_requests)

        # This does not need to return anything

    #
    def get_trace_matrix(self):
        """
        Method to get the read buffer trace matrix. It contains addresses requsted by the systolic
        array and the cycles (first column) at which the requests are made.
        """
        if not self.trace_valid:
            print('No trace has been generated yet')
            return

        return self.trace.matrix()

    #
    @property
    def trace_matrix(self):
        """
        The trace of the DRAM requests as a matrix. This needs a lot of memory for a large layer.
        """
        return self.trace.matrix()

    #
    def release(self):
        """
        Method to free the memory that is only needed while requests are serviced.
        """
        self.fetch_order = array_order(np.ones((1, 1)))
        self.line_starts = np.zeros(1, dtype=np.int64)
        self.hashed_buffer = {}
        self.active_places = {}
        self.active_addresses = {-1}
        self.hashed_buffer_valid = False

    #
    def get_hit_latency(self):
        """
        Method to get hit latency of the read buffer.
        """
        return self.hit_latency

    #
    def get_latency(self):
        """
        Method to get hit latency of the read buffer.
        """
        return self.hit_latency

    #
    def get_num_accesses(self):
        """
        Method to get number of accesses of the read buffer if trace_valid flag is set.
        """
        assert self.trace_valid, 'Traces not ready yet'
        return self.num_access

    #
    def get_external_access_start_stop_cycles(self):
        """
        Method to get start and stop cycles of the read buffer if trace_valid flag is set.
        """
        assert self.trace_valid, 'Traces not ready yet'
        return self.trace.min_cycle, self.trace.max_cycle

    #
    def print_trace(self, filename):
        """
        Method to write the read buffer trace matrix to a file.
        """
        if not self.trace_valid:
            print('No trace has been generated yet')
            return

        self.trace.save(filename)