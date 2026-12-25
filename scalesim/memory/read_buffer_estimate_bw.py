"""
The 'ReadBufferEstimateBw' class simulates a double-buffered memory read buffer in estimate
bandwidth mode designed for systolic array computations.
"""

import math
import numpy as np

from scalesim.compute.demand_stream import window_rows
from scalesim.memory.read_port import read_port
from scalesim.memory.trace_store import trace_store


class ReadBufferEstimateBw:
    """
    Class which service the estimate bandwidth mode in the read buffer.
    """
    #
    def __init__(self):
        """
        __init__ method.
        """
        # Buffer parameters
        self.word_size = 1
        self.active_buf_frac = 0.5
        self.total_size_bytes = 1
        self.total_size_elems = 1
        self.active_buf_size = 1
        self.prefetch_buf_size = 1

        self.hit_latency = 1

        # Backing buffer parameters
        self.backing_buffer = read_port()
        self.default_bandwidth = 1
        self.prefetch_bandwidth = 1

        # Access counts
        self.num_access = 0

        # Trace of the DRAM requests. Prefetches have different bandwidths; entries without a
        # request, past the bandwidth of a prefetch, are 1.
        self.trace = trace_store(pad_value=1)

        # Tracking variables
        self.num_items_per_set = -1
        self.elems_current_set = 0
        self.current_set_id = 0
        self.read_buffer_set_start_id = -1
        self.read_buffer_set_end_id = -1
        self.prefetch_buffer_set_start_id = -1
        self.prefetch_buffer_set_end_id = -1
        self.last_prefetch_start_cycle = -2
        self.last_prefetch_end_cycle = -1
        self.first_request_rcvd_cycle = 0

        # Internal data structures
        self.current_set = set()
        self.list_of_sets = []              # the addresses of each complete set
        self.resident_addresses = {-1}      # all the addresses that are in the buffer now
        self.num_sets_active_buffer = 1
        self.num_sets_prefetch_buffer = 1

        # Flags
        self.first_request_seen = False
        self.params_set_flag = False
        self.active_buffer_prefetch_done = False
        self.trace_valid = False
        self.use_ramulator_trace = False

    #
    def set_params(self, backing_buf_obj,
                   total_size_bytes=1, word_size=1, active_buf_frac=0.9,
                   hit_latency=1, backing_buf_default_bw=1,
                   use_ramulator_trace = False):
        """
        Method to set the ifmap/filter double buffered memory simulation parameters for estimate
        bandwidth mode.
        """

        self.total_size_bytes = total_size_bytes
        self.word_size = word_size

        assert 0.5 <= active_buf_frac < 1, "Valid active buf frac [0.5,1)"
        self.active_buf_frac = round(active_buf_frac, 2)
        self.hit_latency = hit_latency

        self.backing_buffer = backing_buf_obj
        self.default_bandwidth = backing_buf_default_bw
        self.prefetch_bandwidth = self.default_bandwidth

        # Calculate these based on the values provided
        self.total_size_elems = math.floor(self.total_size_bytes / self.word_size)
        self.active_buf_size = int(math.ceil(self.total_size_elems * self.active_buf_frac))
        self.prefetch_buf_size = self.total_size_elems - self.active_buf_size

        #
        self.num_items_per_set = math.floor(self.total_size_elems / 100)
        self.num_sets_active_buffer = int(self.active_buf_frac * 100)
        self.num_sets_prefetch_buffer = 100 - self.num_sets_active_buffer

        self.current_set = set()
        self.current_set_id = 0
        self.list_of_sets = []
        self.resident_addresses = {-1}
        self.read_buffer_set_start_id = 0
        self.read_buffer_set_end_id = self.num_sets_active_buffer - 1
        self.last_prefetch_start_cycle = -2
        self.last_prefetch_end_cycle = -1  # TODO: Check what the correct value is
        self.use_ramulator_trace = use_ramulator_trace

        #
        self.params_set_flag = True

    #
    def service_reads(self, incoming_requests_arr_np, incoming_cycles_arr):
        """
        Method to service read requests coming from systolic array in estimate bandwidth mode.
        """
        assert self.params_set_flag, 'Parameters are not set yet'
        assert incoming_cycles_arr.shape[0] == incoming_requests_arr_np.shape[0],\
               'Incoming cycles and requests dont match'

        outcycles = incoming_cycles_arr + self.hit_latency
        # In estimate mode, operation is stall free.
        # Therefore its always a hit

        # The following to track requests and maintain proper state of the buffer
        for i in range(incoming_requests_arr_np.shape[0]):
            self.service_read_line(int(incoming_cycles_arr[i][0]),
                                   incoming_requests_arr_np[i].tolist())

        return outcycles

    #
    def service_read_line(self, cycle, request_line):
        """
        Method to service the read requests of one cycle, given as a list of addresses. It returns
        the cycle in which they are served. In estimate mode, operation is stall free.
        """
        if not self.first_request_seen:
            if max(request_line) > -1:
                self.first_request_rcvd_cycle = int(cycle)
                self.first_request_seen = True

        # Most of the time all the addresses are in the buffer
        if not self.resident_addresses.issuperset(request_line):
            for addr in request_line:
                if addr not in self.resident_addresses:
                    self.manage_prefetches(int(cycle), addr)

        return cycle + self.hit_latency

    #
    def manage_prefetches(self, cycle, addr):
        """
        Method to manage prefetches in estimate bandwidth mode.
        """

        # If this is a new address, otherwise its a hit
        if self.check_hit(addr):
            return

        if addr not in self.current_set:
            self.current_set.add(addr)
            self.resident_addresses.add(addr)
            self.elems_current_set += 1

            if self.elems_current_set == self.num_items_per_set:
                self.list_of_sets += [list(self.current_set)]
                self.current_set = set()
                self.elems_current_set = 0
                self.current_set_id += 1

                # This should be prefetched
                if self.current_set_id == self.read_buffer_set_end_id + 1:
                    if not self.active_buffer_prefetch_done:
                        self.prefetch_bandwidth = self.default_bandwidth
                        self.last_prefetch_end_cycle = \
                            self.first_request_rcvd_cycle - 1 - self.backing_buffer.get_latency()

                        cycles_needed = (self.num_sets_prefetch_buffer * self.num_items_per_set) \
                                        / self.prefetch_bandwidth
                        cycles_needed = math.ceil(cycles_needed)

                        self.last_prefetch_start_cycle = \
                            self.last_prefetch_end_cycle - cycles_needed + 1

                        self.prefetch()
                        self.prefetch_buffer_set_start_id =self.read_buffer_set_end_id + 1
                        self.prefetch_buffer_set_end_id = self.prefetch_buffer_set_start_id + \
                                                          self.num_sets_prefetch_buffer - 1
                        self.active_buffer_prefetch_done = True

                    else:
                        elems_to_prefetch = self.num_sets_prefetch_buffer * self.num_items_per_set
                        cycles_needed = \
                            self.last_prefetch_end_cycle - self.last_prefetch_start_cycle + 1
                        self.prefetch_bandwidth = math.ceil(elems_to_prefetch / cycles_needed)
                        self.prefetch()
                        self.prefetch_buffer_set_start_id += self.num_sets_prefetch_buffer
                        self.prefetch_buffer_set_end_id += self.num_sets_prefetch_buffer

                    # Solving memory leak by discarding sets that are no longer in use
                    i = self.read_buffer_set_start_id
                    for j in range(self.num_sets_prefetch_buffer):
                        self.resident_addresses.difference_update(self.list_of_sets[i+j])
                        self.list_of_sets[i+j] = None

                    self.read_buffer_set_start_id += self.num_sets_prefetch_buffer
                    self.read_buffer_set_end_id += self.num_sets_prefetch_buffer
                    self.last_prefetch_start_cycle = self.last_prefetch_end_cycle +1
                    self.last_prefetch_end_cycle = cycle

    #
    def check_hit(self, addr):
        """
        Method to check if the address is hit or miss in the active read buffer.
        """
        assert self.params_set_flag, 'Parameters are not set yet'

        # The addresses of the set that is being filled are not part of the buffer yet
        return addr in self.resident_addresses and addr not in self.current_set

    #
    def complete_all_prefetches(self):
        """
        Method to complete all the prefetches in estimate bandwidth mode. Prefetch first the active
        buffer if not done before and then keep prefetching prefetch buffers.
        """
        assert self.params_set_flag, 'Parameters are not set yet'

        current_set_elems = list(self.current_set)
        if len(current_set_elems) > 0:
            self.list_of_sets += [current_set_elems]
        else:
            self.current_set_id -= 1    # If there are no elems in this set, dont consider it

        if not self.active_buffer_prefetch_done:
            self.prefetch_bandwidth = self.default_bandwidth
            self.last_prefetch_end_cycle = -1 - self.backing_buffer.get_latency()

            num_sets_to_prefetch = self.current_set_id + 1
            self.num_sets_active_buffer = num_sets_to_prefetch

            cycles_needed = (num_sets_to_prefetch * self.num_items_per_set) \
                            / self.prefetch_bandwidth
            cycles_needed = math.ceil(cycles_needed)

            self.last_prefetch_start_cycle = self.last_prefetch_end_cycle - cycles_needed + 1

            self.prefetch()
            self.active_buffer_prefetch_done = True
        else:
            num_sets_to_prefetch = self.current_set_id - self.prefetch_buffer_set_start_id + 1
            self.prefetch_buffer_set_end_id = self.current_set_id
            elems_to_prefetch = num_sets_to_prefetch * self.num_items_per_set
            cycles_needed = self.last_prefetch_end_cycle - self.last_prefetch_start_cycle + 1
            self.prefetch_bandwidth = math.ceil(elems_to_prefetch / cycles_needed)
            self.prefetch()

    #
    def prefetch(self):
        """
        Method to do a new prefetch. In a new prefetch, some portion of the original data needs to
        be deleted to accomodate the prefetched data In this case we overwrite some data in the
        active buffer with the prefetched data and then create a new prefetch request.
        """
        assert self.params_set_flag, 'Parameters are not set yet'

        if not self.active_buffer_prefetch_done:
            start_set_idx = 0
            end_set_idx = self.num_sets_active_buffer - 1
        else:
            start_set_idx = self.prefetch_buffer_set_start_id
            end_set_idx = self.prefetch_buffer_set_end_id

        all_addresses = []
        for idx in range(start_set_idx, end_set_idx + 1):
            all_addresses += self.list_of_sets[idx]

        self.num_access += len(all_addresses)

        cycles_needed = self.last_prefetch_end_cycle - self.last_prefetch_start_cycle + 1
        max_prefetch_capacity = cycles_needed * self.prefetch_bandwidth
        assert len(all_addresses) <= max_prefetch_capacity, 'The prefetch does not fit its cycles'
        all_addresses = np.asarray(all_addresses, dtype=np.int64)

        # The prefetch takes all the cycles since the last one. For a large layer these can be many
        # millions, most of them without a request, so the requests are made a part at a time. The
        # port needs them all at once if it adds up the stalls of a prefetch.
        step = window_rows(self.prefetch_bandwidth)
        if self.backing_buffer.ramulator_trace:
            step = cycles_needed
        for start in range(0, cycles_needed, step):
            num_rows = min(step, cycles_needed - start)
            addresses = all_addresses[start * self.prefetch_bandwidth:
                                      (start + num_rows) * self.prefetch_bandwidth]
            prefetch_requests = np.full(num_rows * self.prefetch_bandwidth, -1, dtype=np.int64)
            prefetch_requests[:addresses.shape[0]] = addresses
            prefetch_requests = prefetch_requests.reshape((num_rows, self.prefetch_bandwidth))

            cycles_arr = np.arange(start, start + num_rows, dtype=float).reshape((num_rows, 1))
            cycles_arr += self.last_prefetch_start_cycle

            response_cycles_arr = \
                self.backing_buffer.service_reads(incoming_cycles_arr=cycles_arr,
                                                  incoming_requests_arr_np=prefetch_requests)

            # Add the requests to the trace
            self.trace.append(response_cycles_arr, prefetch_requests)
        self.trace_valid = True

    #
    def get_latency(self):
        """
        Method to get hit latency of the read estimate buffer.
        """
        assert self.params_set_flag, 'Parameters are not valid'
        return self.hit_latency

    #
    def get_trace_matrix(self):
        """
        Method to get the read estimate buffer trace matrix. It contains addresses requsted by the
        systolic array and the cycles (first column) at which the requests are made.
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
        self.current_set = set()
        self.list_of_sets = []
        self.resident_addresses = {-1}

    #
    def get_hit_latency(self):
        """
        Method to get hit latency of the read estimate buffer.
        """
        return self.hit_latency

    #
    def get_num_accesses(self):
        """
        Method to get number of accesses of the read estimate buffer if trace_valid flag is set.
        """
        assert self.trace_valid, 'Traces not ready yet'
        return self.num_access

    #
    def get_external_access_start_stop_cycles(self):
        """
        Method to get start and stop cycles of the read estimate buffer if trace_valid flag is set.
        """
        assert self.trace_valid, 'Traces not ready yet'
        return self.trace.first_cycle, self.trace.last_cycle

    #
    def print_trace(self, filename):
        """
        Method to write the read estimate buffer trace matrix to a file.
        """
        if not self.trace_valid:
            print('No trace has been generated yet')
            return

        self.trace.save(filename)
