"""
This file contains the 'double_buffered_scratchpad' class that handles memory module simulations of
double buffered SRAMs.
"""

import os
import numpy as np
from tqdm import tqdm

from scalesim.scale_config import scale_config as cfg
from scalesim.topology_utils import topologies as topo
from scalesim.compute.demand_stream import demand_stream
from scalesim.memory.read_buffer import read_buffer as rdbuf
from scalesim.memory.read_buffer_estimate_bw import ReadBufferEstimateBw as rdbuf_est
from scalesim.memory.read_port import read_port as rdport
from scalesim.memory.trace_store import trace_store
from scalesim.memory.write_buffer import write_buffer as wrbuf
from scalesim.memory.write_buffer_estimate_bw import WriteBufferEstimateBw as wrbuf_est
from scalesim.memory.write_port import write_port as wrport

class sram_trace:
    """
    The trace of the requests to one SRAM. On top of the rows, it tracks the cycles of the first
    and of the last row that has a request.
    """
    #
    def __init__(self):
        """
        __init__ method.
        """
        self.store = trace_store(as_int=True)
        self.clear()

    #
    def clear(self):
        """
        Method to remove the rows of an earlier run.
        """
        self.store.clear()
        self.start_cycle = 0
        self.stop_cycle = 0
        self._started = False

    #
    def append(self, cycles, demand_rows):
        """
        Method to add the rows of consecutive cycles to the trace.
        """
        self.store.append(cycles, demand_rows)
        active_rows = np.flatnonzero(np.any(demand_rows != -1, axis=1))
        if active_rows.size > 0:
            if not self._started:
                self.start_cycle = cycles[active_rows[0]]
                self._started = True
            self.stop_cycle = cycles[active_rows[-1]]


class double_buffered_scratchpad:
    """
    Class which runs the memory simulation of double buffered scratchpad memories (SRAMs). The
    double buffering helps to hide the DRAM latency when the SRAM is servicing requests from the
    systolic array using one of the buffers while the other buffer prefetches from the DRAM.
    """
    #
    def __init__(self):
        """
        __init__ method.
        """
        self.layer_id = 0
        self.ifmap_buf = rdbuf()
        self.filter_buf = rdbuf()
        self.ofmap_buf =wrbuf()

        self.ifmap_port = rdport()
        self.filter_port = rdport()
        self.ofmap_port = wrport()
        self.config = cfg()
        self.topo = topo()

        self.verbose = True

        # Traces of the SRAM requests. The buffers have the traces of the DRAM requests.
        self.ifmap_sram_trace = sram_trace()
        self.filter_sram_trace = sram_trace()
        self.ofmap_sram_trace = sram_trace()

        # Metrics to gather for generating run reports
        self.total_cycles = 0
        self.compute_cycles = 0
        self.stall_cycles = 0

        self.avg_ifmap_dram_bw = 0
        self.avg_filter_dram_bw = 0
        self.avg_ofmap_dram_bw = 0

        self.ifmap_sram_start_cycle = 0
        self.ifmap_sram_stop_cycle = 0
        self.filter_sram_start_cycle = 0
        self.filter_sram_stop_cycle = 0
        self.ofmap_sram_start_cycle = 0
        self.ofmap_sram_stop_cycle = 0

        self.ifmap_dram_start_cycle = 0
        self.ifmap_dram_stop_cycle = 0
        self.ifmap_dram_reads = 0
        self.filter_dram_start_cycle = 0
        self.filter_dram_stop_cycle = 0
        self.filter_dram_reads = 0
        self.ofmap_dram_start_cycle = 0
        self.ofmap_dram_stop_cycle = 0
        self.ofmap_dram_writes = 0

        self.estimate_bandwidth_mode = False
        self.traces_valid = False
        self.params_valid_flag = True
        self.use_ramulator_trace = self.config.get_ramulator_trace()

        self.using_ifmap_custom_layout = False
        self.using_filter_custom_layout = False

    #
    def set_params(self,
                   layer_id=0,
                   verbose=True,
                   estimate_bandwidth_mode=False,
                   word_size=1,
                   ifmap_buf_size_bytes=2, filter_buf_size_bytes=2, ofmap_buf_size_bytes=2,
                   rd_buf_active_frac=0.5, wr_buf_active_frac=0.5,
                   ifmap_backing_buf_bw=1, filter_backing_buf_bw=1, ofmap_backing_buf_bw=1,
                   ifmap_sram_bandwidth=None, filter_sram_bandwidth=None,
                   ifmap_sram_bank_num=1, ifmap_sram_bank_port=2, filter_sram_bank_num=1, filter_sram_bank_port=2,
                   using_ifmap_custom_layout=False, using_filter_custom_layout=False,
                   config=cfg(), topo=topo()
                   ):

        """
        Method to set the double buffered memory simulation parameters for housekeeping.
        """
        self.layer_id = layer_id
        self.topo = topo
        self.config = config
        self.use_ramulator_trace = config.get_ramulator_trace()

        # The traces start again, like the ones of the new buffers below
        self.ifmap_sram_trace = sram_trace()
        self.filter_sram_trace = sram_trace()
        self.ofmap_sram_trace = sram_trace()

        self.estimate_bandwidth_mode = estimate_bandwidth_mode

        if self.estimate_bandwidth_mode:
            self.ifmap_buf = rdbuf_est()
            self.filter_buf = rdbuf_est()
            # The OFMAP buffer of this mode estimates its DRAM bandwidth as well. It takes
            # the same parameters as the USER mode buffer (set below); ofmap_backing_buf_bw
            # is its default bandwidth.
            self.ofmap_buf = wrbuf_est()

            self.ifmap_buf.set_params(backing_buf_obj=self.ifmap_port,
                                      total_size_bytes=ifmap_buf_size_bytes,
                                      word_size=word_size,
                                      active_buf_frac=rd_buf_active_frac,
                                      backing_buf_default_bw=ifmap_backing_buf_bw,
                                      use_ramulator_trace=self.use_ramulator_trace
                                      )

            self.filter_buf.set_params(backing_buf_obj=self.filter_port,
                                       total_size_bytes=filter_buf_size_bytes,
                                       word_size=word_size,
                                       active_buf_frac=rd_buf_active_frac,
                                       backing_buf_default_bw=filter_backing_buf_bw,
                                       use_ramulator_trace=self.use_ramulator_trace
                                       )
        else:
            self.ifmap_buf = rdbuf()
            self.filter_buf = rdbuf()
            
            if self.use_ramulator_trace == True:
                root_path = os.getcwd()
                #topology_file = self.topo.split('.')[0]
                topology_file =''
                ifmap_dram_trace = (root_path+"/results/"+topology_file+"_ifmapFile"+str(layer_id)+".npy")
                filter_dram_trace = (root_path+"/results/"+topology_file+"_filterFile"+str(layer_id)+".npy")
                ofmap_dram_trace = (root_path+"/results/"+topology_file+"_ofmapFile"+str(layer_id)+".npy")
                self.ifmap_port.def_params(config = self.config, latency_file=ifmap_dram_trace)
                self.filter_port.def_params(config = self.config, latency_file=filter_dram_trace)
                self.ofmap_port.def_params(config=self.config, latency_file=ofmap_dram_trace)

            self.ifmap_buf.set_params(backing_buf_obj=self.ifmap_port,
                                      total_size_bytes=ifmap_buf_size_bytes,
                                      word_size=word_size,
                                      active_buf_frac=rd_buf_active_frac,
                                      backing_buf_bw=ifmap_backing_buf_bw,
                                      sram_bandwidth=ifmap_sram_bandwidth,
                                      num_bank=ifmap_sram_bank_num,
                                      num_port=ifmap_sram_bank_port,
                                      enable_layout_evaluation=using_ifmap_custom_layout,
                                      use_ramulator_trace=self.use_ramulator_trace
                                      )

            self.filter_buf.set_params(backing_buf_obj=self.filter_port,
                                       total_size_bytes=filter_buf_size_bytes,
                                       word_size=word_size,
                                       active_buf_frac=rd_buf_active_frac,
                                       backing_buf_bw=filter_backing_buf_bw,
                                       sram_bandwidth=filter_sram_bandwidth,
                                       num_bank=filter_sram_bank_num,
                                       num_port=filter_sram_bank_port,
                                       enable_layout_evaluation=using_filter_custom_layout,
                                       use_ramulator_trace=self.use_ramulator_trace
                                       )

        self.ofmap_buf.set_params(backing_buf_obj=self.ofmap_port,
                                  total_size_bytes=ofmap_buf_size_bytes,
                                  word_size=word_size,
                                  active_buf_frac=wr_buf_active_frac,
                                  backing_buf_bw=ofmap_backing_buf_bw)

        self.verbose = verbose

        self.using_ifmap_custom_layout = using_ifmap_custom_layout  
        self.using_filter_custom_layout = using_filter_custom_layout  
        self.params_valid_flag = True


    #
    def set_read_buf_prefetch_matrices(self,
                                       ifmap_prefetch_mat=np.zeros((1,1)),
                                       filter_prefetch_mat=np.zeros((1,1))
                                       ):
        """
        Method to read ifmap and filter prefetch matrices generated in the compute simulation.
        """

        self.ifmap_buf.set_fetch_matrix(ifmap_prefetch_mat)
        self.filter_buf.set_fetch_matrix(filter_prefetch_mat)

    #
    def set_read_buf_prefetch_orders(self, ifmap_order, filter_order):
        """
        Method to do the same without prefetch matrices: only the order of the addresses is given
        (see 'prefetch_order' in demand_stream.py).
        """
        self.ifmap_buf.set_fetch_order(ifmap_order)
        self.filter_buf.set_fetch_order(filter_order)

    #
    def reset_buffer_states(self):
        """
        Method to reset ifmap, filter and ofmap SRAMs.
        """

        self.ifmap_buf.reset()
        self.filter_buf.reset()
        self.ofmap_buf.reset()

    #
    def get_trace_stores(self):
        """
        Method to get the stores of the six traces, by the name of the trace file.
        """
        return {
            'IFMAP_SRAM_TRACE.csv': self.ifmap_sram_trace.store,
            'IFMAP_DRAM_TRACE.csv': self.ifmap_buf.trace,
            'FILTER_SRAM_TRACE.csv': self.filter_sram_trace.store,
            'FILTER_DRAM_TRACE.csv': self.filter_buf.trace,
            'OFMAP_SRAM_TRACE.csv': self.ofmap_sram_trace.store,
            'OFMAP_DRAM_TRACE.csv': self.ofmap_buf.trace
        }

    #
    def set_trace_dir(self, dir_name):
        """
        Method to write the traces to files in this directory while the requests are serviced,
        instead of keeping them in memory. To be called after set_params() and before the first
        request.
        """
        os.makedirs(dir_name, exist_ok=True)
        for filename, store in self.get_trace_stores().items():
            store.set_file(os.path.join(dir_name, filename))

    #
    def discard_traces(self):
        """
        Method to not store the traces at all. To be called after set_params() and before the
        first request.
        """
        for store in self.get_trace_stores().values():
            store.set_discard()

    #
    def release_buffers(self):
        """
        Method to free the memory that is only needed while requests are serviced. The reports and
        the traces stay available.
        """
        self.ifmap_buf.release()
        self.filter_buf.release()
        self.ofmap_buf.release()
        for port in (self.ifmap_port, self.filter_port, self.ofmap_port):
            port.latency_matrix = []

    # The following are just shell methods for users to control each mem individually
    def service_ifmap_reads(self,
                            incoming_requests_arr_np,   # 2D array with the requests
                            incoming_cycles_arr):
        """
        Method to service ifmap read requests coming from systolic array.
        """
        out_cycles_arr_np = self.ifmap_buf.service_reads(incoming_requests_arr_np,
                                                         incoming_cycles_arr)

        return out_cycles_arr_np

    #
    def service_filter_reads(self,
                            incoming_requests_arr_np,   # 2D array with the requests
                            incoming_cycles_arr):
        """
        Method to service filter read requests coming from systolic array.
        """
        out_cycles_arr_np = self.filter_buf.service_reads(incoming_requests_arr_np,
                                                          incoming_cycles_arr)

        return out_cycles_arr_np

    #
    def service_ofmap_writes(self,
                             incoming_requests_arr_np,  # 2D array with the requests
                             incoming_cycles_arr):
        """
        Method to service ofmap write requests coming from systolic array.
        """

        out_cycles_arr_np = self.ofmap_buf.service_writes(incoming_requests_arr_np,
                                                          incoming_cycles_arr, 1)

        return out_cycles_arr_np

    #
    def get_ofmap_dram_bw_estimate(self):
        """
        Method to get the estimate of the OFMAP DRAM bandwidth in estimate bandwidth mode:
        the smallest bandwidth, in words per cycle, at which the OFMAP writes of the layer
        do not stall the array.
        """
        assert self.estimate_bandwidth_mode, 'Only available in estimate bandwidth mode'
        return self.ofmap_buf.get_estimated_bandwidth()

    #
    def service_memory_requests(self, ifmap_demand_mat, filter_demand_mat, ofmap_demand_mat):
        """
        Method to run the memory simulation of ifmap, filter and ofmap SRAMs together and generate
        the traces.
        """
        self.service_demand_stream(demand_stream.from_matrices(ifmap_demand_mat,
                                                               filter_demand_mat,
                                                               ofmap_demand_mat))

    #
    def service_demand_stream(self, demand):
        """
        Method to run the memory simulation of ifmap, filter and ofmap SRAMs together and generate
        the traces. The demand is a 'demand_stream': it is generated in windows of consecutive
        cycles, and the traces of a window are handed over to the trace stores when the window has
        been serviced. Thus neither the demand nor the traces of a whole layer are ever in memory.
        """
        assert self.params_valid_flag, 'Memories not initialized yet'

        self.total_cycles = 0
        self.stall_cycles = 0
        for trace in (self.ifmap_sram_trace, self.filter_sram_trace, self.ofmap_sram_trace):
            trace.clear()

        ifmap_hit_latency = self.ifmap_buf.get_hit_latency()
        filter_hit_latency = self.filter_buf.get_hit_latency()

        if self.estimate_bandwidth_mode:
            # Smallest OFMAP DRAM bandwidth at which this layer's writes do not stall
            self.ofmap_buf.estimate_bandwidth_of_writes(demand.ofmap_writes_per_cycle())

        line_id = 0
        last_ofmap_cycle = 0
        max_ofmap_cycle = 0

        pbar = tqdm(total=demand.num_rows, disable=not self.verbose)
        for ifmap_demand, filter_demand, ofmap_demand in demand.windows():
            ifmap_serviced_cycles = []
            filter_serviced_cycles = []
            ofmap_serviced_cycles = []

            if line_id > 0 and line_id % demand.rows_per_group == 0:
                self.start_group(line_id // demand.rows_per_group, line_id + self.stall_cycles)

            for i in range(ofmap_demand.shape[0]):
                cycle = float(line_id + self.stall_cycles)
                line_id += 1

                ifmap_cycle_out = self.ifmap_buf.service_read_line(cycle, ifmap_demand[i].tolist())
                ifmap_serviced_cycles.append(ifmap_cycle_out)
                ifmap_stalls = ifmap_cycle_out - cycle - ifmap_hit_latency

                filter_cycle_out = \
                    self.filter_buf.service_read_line(cycle, filter_demand[i].tolist())
                filter_serviced_cycles.append(filter_cycle_out)
                filter_stalls = filter_cycle_out - cycle - filter_hit_latency

                ofmap_line = ofmap_demand[i]
                ofmap_cycle_out = \
                    self.ofmap_buf.service_write_line(cycle, ofmap_line[ofmap_line != -1].tolist())
                ofmap_serviced_cycles.append(ofmap_cycle_out)
                ofmap_stalls = ofmap_cycle_out - cycle

                self.stall_cycles += int(max(ifmap_stalls, filter_stalls, ofmap_stalls))

            # Hand over the traces of this window
            self.ifmap_sram_trace.append(ifmap_serviced_cycles, ifmap_demand)
            self.filter_sram_trace.append(filter_serviced_cycles, filter_demand)
            self.ofmap_sram_trace.append(ofmap_serviced_cycles, ofmap_demand)

            last_ofmap_cycle = ofmap_serviced_cycles[-1]
            max_ofmap_cycle = max(max_ofmap_cycle, max(ofmap_serviced_cycles))
            pbar.update(len(ofmap_serviced_cycles))
        pbar.close()

        if self.estimate_bandwidth_mode:
            # IDE shows warning as complete_all_prefetches is not implemented in read_buffer class
            # It's harmless since read_buffer_estimate_bw is instantiated in estimate bandwidth mode
            self.ifmap_buf.complete_all_prefetches()
            self.filter_buf.complete_all_prefetches()

        self.ofmap_buf.empty_all_buffers(last_ofmap_cycle)

        # The traces are complete
        for store in self.get_trace_stores().values():
            store.finish()

        # Cycles are numbered from 0: when the last OFMAP is written in cycle N - 1, the layer
        # has taken N cycles.
        self.total_cycles = int(max_ofmap_cycle) + 1

        # END of serving demands from memory
        self.traces_valid = True

    #
    def start_group(self, group, cycle):
        """
        Method to start with the next group of the layer: the next channel of a depth-wise
        convolution. In USER mode, the operands of each group are prefetched on their own.
        """
        if not self.estimate_bandwidth_mode:
            self.stall_cycles += max(self.ifmap_buf.start_group(group, cycle),
                                     self.filter_buf.start_group(group, cycle))

    #
    def get_total_compute_cycles(self):
        """
        Method to get the total number of compute cycles if trace_valid flag is set.
        """
        assert self.traces_valid, 'Traces not generated yet'
        return self.total_cycles

    #
    def get_stall_cycles(self):
        """
        Method to get the number of stall cycles if trace_valid flag is set.
        """
        assert self.traces_valid, 'Traces not generated yet'
        return int(self.stall_cycles)

    #
    def get_ifmap_sram_start_stop_cycles(self):
        """
        Method to get the start and stop cycles of ifmap SRAM requests by the systolic array if
        trace_valid flag is set.
        """
        assert self.traces_valid, 'Traces not generated yet'

        self.ifmap_sram_start_cycle = self.ifmap_sram_trace.start_cycle
        self.ifmap_sram_stop_cycle = self.ifmap_sram_trace.stop_cycle

        return self.ifmap_sram_start_cycle, self.ifmap_sram_stop_cycle

    #
    def get_filter_sram_start_stop_cycles(self):
        """
        Method to get the start and stop cycles of filter SRAM requests by the systolic array if
        trace_valid flag is set.
        """
        assert self.traces_valid, 'Traces not generated yet'

        self.filter_sram_start_cycle = self.filter_sram_trace.start_cycle
        self.filter_sram_stop_cycle = self.filter_sram_trace.stop_cycle

        return self.filter_sram_start_cycle, self.filter_sram_stop_cycle

    #
    def get_ofmap_sram_start_stop_cycles(self):
        """
        Method to get the start and stop cycles of ofmap SRAM requests by the systolic array if
        trace_valid flag is set.
        """
        assert self.traces_valid, 'Traces not generated yet'

        self.ofmap_sram_start_cycle = self.ofmap_sram_trace.start_cycle
        self.ofmap_sram_stop_cycle = self.ofmap_sram_trace.stop_cycle

        return self.ofmap_sram_start_cycle, self.ofmap_sram_stop_cycle

    #
    def get_ifmap_dram_details(self):
        """
        Method to get the start cycle, stop cycle and number of reads of DRAM requests made by the
        ifmap SRAM if trace_valid flag is set.
        """
        assert self.traces_valid, 'Traces not generated yet'

        self.ifmap_dram_reads = self.ifmap_buf.get_num_accesses()
        self.ifmap_dram_start_cycle, self.ifmap_dram_stop_cycle \
            = self.ifmap_buf.get_external_access_start_stop_cycles()

        return self.ifmap_dram_start_cycle, self.ifmap_dram_stop_cycle, self.ifmap_dram_reads

    #
    def get_filter_dram_details(self):
        """
        Method to get the start cycle, stop cycle and number of reads of DRAM requests made by the
        filter SRAM if trace_valid flag is set.
        """
        assert self.traces_valid, 'Traces not generated yet'

        self.filter_dram_reads = self.filter_buf.get_num_accesses()
        self.filter_dram_start_cycle, self.filter_dram_stop_cycle \
            = self.filter_buf.get_external_access_start_stop_cycles()

        return self.filter_dram_start_cycle, self.filter_dram_stop_cycle, self.filter_dram_reads

    #
    def get_ofmap_dram_details(self):
        """
        Method to get the start cycle, stop cycle and number of writes of DRAM requests made by the
        ofmap SRAM if trace_valid flag is set.
        """
        assert self.traces_valid, 'Traces not generated yet'

        self.ofmap_dram_writes = self.ofmap_buf.get_num_accesses()
        self.ofmap_dram_start_cycle, self.ofmap_dram_stop_cycle \
            = self.ofmap_buf.get_external_access_start_stop_cycles()

        return self.ofmap_dram_start_cycle, self.ofmap_dram_stop_cycle, self.ofmap_dram_writes

    #
    def get_ifmap_sram_trace_matrix(self):
        """
        Method to get the ifmap SRAM trace matrix. It contains addresses requsted by the systolic
        array and the cycles (first column) at which the requests are made.
        """
        assert self.traces_valid, 'Traces not generated yet'
        return self.ifmap_sram_trace.store.matrix()

    #
    def get_filter_sram_trace_matrix(self):
        """
        Method to get the filter SRAM trace matrix. It contains addresses requsted by the systolic
        array and the cycles (first column) at which the requests are made.
        """
        assert self.traces_valid, 'Traces not generated yet'
        return self.filter_sram_trace.store.matrix()

    #
    def get_ofmap_sram_trace_matrix(self):
        """
        Method to get the ofmap SRAM trace matrix. It contains addresses requsted by the systolic
        array and the cycles (first column) at which the requests are made.
        """
        assert self.traces_valid, 'Traces not generated yet'
        return self.ofmap_sram_trace.store.matrix()

    #
    def get_sram_trace_matrices(self):
        """
        Method to get the ifmap, filter and ofmap SRAM trace matrices.
        """
        assert self.traces_valid, 'Traces not generated yet'
        return self.get_ifmap_sram_trace_matrix(), self.get_filter_sram_trace_matrix(), \
               self.get_ofmap_sram_trace_matrix()

    #
    def get_ifmap_dram_trace_matrix(self):
        """
        Method to get the ifmap DRAM trace matrix. It contains addresses requsted by the ifmap SRAM
        and the cycles (first column) at which the requests are made.
        """
        return self.ifmap_buf.get_trace_matrix()

    #
    def get_filter_dram_trace_matrix(self):
        """
        Method to get the filter DRAM trace matrix. It contains addresses requsted by the filter
        SRAM and the cycles (first column) at which the requests are made.
        """
        return self.filter_buf.get_trace_matrix()

    #
    def get_ofmap_dram_trace_matrix(self):
        """
        Method to get the ofmap DRAM trace matrix. It contains addresses requsted by the ofmap SRAM
        and the cycles (first column) at which the requests are made.
        """
        return self.ofmap_buf.get_trace_matrix()

    #
    def get_dram_trace_matrices(self):
        """
        Method to get the ifmap, filter and ofmap DRAM trace matrices
        """
        dram_ifmap_trace = self.ifmap_buf.get_trace_matrix()
        dram_filter_trace = self.filter_buf.get_trace_matrix()
        dram_ofmap_trace = self.ofmap_buf.get_trace_matrix()

        return dram_ifmap_trace, dram_filter_trace, dram_ofmap_trace

    #
    def print_ifmap_sram_trace(self, filename):
        """
        Method to write the ifmap SRAM trace matrix to a file if trace_valid flag is set.
        """
        assert self.traces_valid, 'Traces not generated yet'
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        self.ifmap_sram_trace.store.save(filename)

    #
    def print_filter_sram_trace(self, filename):
        """
        Method to write the filter SRAM trace matrix to a file if trace_valid flag is set.
        """
        assert self.traces_valid, 'Traces not generated yet'
        self.filter_sram_trace.store.save(filename)

    #
    def print_ofmap_sram_trace(self, filename):
        """
        Method to write the Ofmap SRAM trace matrix to a file if trace_valid flag is set.
        """
        assert self.traces_valid, 'Traces not generated yet'
        self.ofmap_sram_trace.store.save(filename)

    #
    def print_ifmap_dram_trace(self, filename):
        """
        Method to write the ifmap DRAM trace matrix to a file.
        """
        self.ifmap_buf.print_trace(filename)

    #
    def print_filter_dram_trace(self, filename):
        """
        Method to write the filter DRAM trace matrix to a file.
        """
        self.filter_buf.print_trace(filename)

    #
    def print_ofmap_dram_trace(self, filename):
        """
        Method to write the iomap DRAM trace matrix to a file.
        """
        self.ofmap_buf.print_trace(filename)
