"""
This file contains the 'single_layer_sim' class that handles the simulation for a single layer of
the model and generates the data that goes inside the reports.
"""

import os
import numpy as np

from scalesim.compute.compression import compression as cp

from scalesim.scale_config import scale_config as cfg
from scalesim.topology_utils import topologies as topo
from scalesim.layout_utils import layouts as layout
from scalesim.compute.demand_stream import group_order, layout_order, repeated_stream
from scalesim.compute.operand_matrix import operand_matrix as opmat
from scalesim.compute.systolic_compute_os import systolic_compute_os
from scalesim.compute.systolic_compute_ws import systolic_compute_ws
from scalesim.compute.systolic_compute_is import systolic_compute_is
from scalesim.memory.double_buffered_scratchpad_mem import double_buffered_scratchpad as mem_dbsp
from scalesim.energy.accelergy_plugin import energymodel as energymodel

class single_layer_sim:
    """
    Class which runs the simulation for a single layer and generates report data
    """
    #
    def __init__(self):
        """
        __init__ method
        """
        self.layer_id = 0
        self.dataflow = ''
        self.topo = topo()
        self.layout = layout()
        self.config = cfg()

        self.op_mat_obj = opmat()
        self.compute_system = systolic_compute_os()
        self.memory_system = mem_dbsp()
        self.energy = energymodel()

        self.verbose = True

        self.sparsity_ratio_N = 1
        self.sparsity_ratio_M = 1

        # Parts that run one after the other: the channels of a depth-wise convolution
        self.num_groups = 1

        # Compression
        self.compression = cp()
        self.original_filter_size = 0
        self.new_filter_size = 0

        # Report items : Compute report
        self.overall_cycles = 0
        self.total_cycles = 0
        self.stall_cycles = 0
        self.num_compute = 0
        self.num_mac_unit = 0
        self.overall_util = 0
        self.mapping_eff = 0
        self.compute_util = 0

        # Report items : BW report
        self.avg_ifmap_sram_bw = 0
        self.avg_filter_sram_bw = 0
        self.avg_ofmap_sram_bw = 0
        self.avg_ifmap_dram_bw = 0
        self.avg_filter_dram_bw = 0
        self.avg_ofmap_dram_bw = 0

        self.avg_filter_metadata_sram_bw = 0

        # Report items : Detailed Access report
        self.ifmap_sram_start_cycle = 0
        self.ifmap_sram_stop_cycle = 0
        self.ifmap_sram_reads = 0

        self.filter_sram_start_cycle = 0
        self.filter_sram_stop_cycle = 0
        self.filter_sram_reads = 0

        self.metadata_reads = 0

        self.ofmap_sram_start_cycle = 0
        self.ofmap_sram_stop_cycle = 0
        self.ofmap_sram_writes = 0

        self.ifmap_dram_start_cycle = 0
        self.ifmap_dram_stop_cycle = 0
        self.ifmap_dram_reads = 0

        self.filter_dram_start_cycle = 0
        self.filter_dram_stop_cycle = 0
        self.filter_dram_reads = 0

        self.ofmap_dram_start_cycle = 0
        self.ofmap_dram_stop_cycle = 0
        self.ofmap_dram_writes = 0

        self.params_set_flag = False
        self.memory_system_ready_flag = False
        self.runs_ready = False
        self.report_items_ready = False

        # Where the traces go during the run
        self.trace_top_path = None
        self.discard_traces = False

        # Layout Modeling
        self.using_ifmap_custom_layout = True
        self.using_filter_custom_layout = True

        # PE action counts (for Accelergy energy estimation)
        self.ifmap_write_action_count = 0
        self.ifmap_read_action_count = 0
        self.filter_write_action_count = 0
        self.filter_read_action_count = 0
        self.ofmap_write_action_count = 0
        self.ofmap_read_action_count = 0

    def set_params(self,
                   layer_id=0,
                   config_obj=cfg(), topology_obj=topo(), layout_obj=layout(),
                   verbose=True):
        """
        Method to set the run parameters for housekeeping.
        """

        self.layer_id = layer_id
        self.config = config_obj
        self.topo = topology_obj
        self.layout = layout_obj

        self.op_mat_obj.set_params(layer_id=self.layer_id,
                                   config_obj=self.config,
                                   topoutil_obj=self.topo,
                                   layoututil_obj=self.layout,
                                   )

        self.dataflow = self.config.get_dataflow()
        if self.dataflow == 'os':
            self.compute_system = systolic_compute_os()
        elif self.dataflow == 'ws':
            self.compute_system = systolic_compute_ws()
        elif self.dataflow == 'is':
            self.compute_system = systolic_compute_is()

        arr_dims = self.config.get_array_dims()
        self.using_ifmap_custom_layout = self.config.using_ifmap_custom_layout
        self.using_filter_custom_layout = self.config.using_filter_custom_layout
        if self.using_ifmap_custom_layout:
            print("self.using_ifmap_custom_layout -- True")
        if self.using_filter_custom_layout:
            print("self.using_filter_custom_layout -- True")

        self.num_mac_unit = arr_dims[0] * arr_dims[1]
        self.verbose=verbose

        self.sparsity_ratio_N, self.sparsity_ratio_M = \
            self.topo.get_layer_sparsity_ratio(self.layer_id)
        self.num_groups = self.topo.get_layer_num_groups(self.layer_id)

        self.params_set_flag = True

    # This communicates that the memory is being managed externally
    # And the class will not interfere with setting it up
    def set_memory_system(self, mem_sys_obj=mem_dbsp()):
        """
        Method to explicitely set the memory system.
        """
        self.memory_system = mem_sys_obj
        self.memory_system_ready_flag = True

    #
    def calculate_filter_metadata_storage(self, filter_op_mat):
        """
        Method to calculate the storage occupied by the filter matrix and filter metadata when
        sparsity is enabled.
        """
        if self.config.sparsity_support is True:
            sparse_array_np = self.op_mat_obj.sparse_filter_array
            original_storage = 0
            new_storage = 0

            if self.config.sparsity_representation == 'csr':
                original_storage, new_storage, metadata_storage = \
                                                self.compression.get_csr_storage(sparse_array_np)
            elif self.config.sparsity_representation == 'csc':
                original_storage, new_storage, metadata_storage = \
                                                self.compression.get_csc_storage(sparse_array_np)
            elif self.config.sparsity_representation == 'ellpack_block':
                original_storage, new_storage, metadata_storage = \
                                self.compression.get_ellpack_block_storage(sparse_array_np,
                                                                           filter_op_mat,
                                                                           self.sparsity_ratio_M)

            self.original_filter_size += original_storage * self.num_groups
            self.new_filter_size += new_storage * self.num_groups
            self.metadata_reads += metadata_storage * self.num_groups
    # END of metadata calculation

    #
    def run(self):
        """
        Method to run scalesim simulation for a single layer. This method first runs the compute
        part to generate operand, prefetch and demand matrices in order. After that, it runs the
        memory simulation using the demand matrices.
        """
        assert self.params_set_flag, 'Parameters are not set. Run set_params()'

        # 1. Setup and the get the demand from compute system

        # 1.1 Get the operand matrices. For a depth-wise convolution, these and the compute
        # system are for the first channel. The other channels only have other addresses
        ifmap_op_mat, filter_op_mat, ofmap_op_mat = self.op_mat_obj.get_operands()

        # 1.2 Calculate the storage occupied by filter and its metadata
        self.calculate_filter_metadata_storage(filter_op_mat)
        self.num_compute = self.topo.get_layer_num_ofmap_px(self.layer_id) \
                           * self.topo.get_layer_window_size(self.layer_id)

        # 1.3 Set up the compute system
        if self.dataflow == 'ws':
            self.compute_system.set_params(config_obj=self.config,
                                           ifmap_op_mat=ifmap_op_mat,
                                           filter_op_mat=filter_op_mat,
                                           ofmap_op_mat=ofmap_op_mat,
                                           sparsity_ratio_N=self.sparsity_ratio_N,
                                           sparsity_ratio_M=self.sparsity_ratio_M,
                                           ifmap_op_mat_original=self.op_mat_obj.ifmap_addr_matrix_original,
                                           sparsity_filter_array=self.op_mat_obj.sparse_filter_array)
        else:
            self.compute_system.set_params(config_obj=self.config,
                                           ifmap_op_mat=ifmap_op_mat,
                                           filter_op_mat=filter_op_mat,
                                           ofmap_op_mat=ofmap_op_mat)

        # 1.4 Get the order in which both operands are prefetched. Only USER mode prefetches
        ifmap_prefetch_order, filter_prefetch_order = None, None
        if self.config.use_user_dram_bandwidth():
            ifmap_prefetch_order, filter_prefetch_order = self.compute_system.get_prefetch_orders()
            if self.num_groups > 1:
                ifmap_step, filter_step, _ = self.op_mat_obj.get_group_address_steps()
                ifmap_prefetch_order = group_order(ifmap_prefetch_order, ifmap_step)
                filter_prefetch_order = group_order(filter_prefetch_order, filter_step)

        # 1.5 Get the demand for the 2 operands and the output. It is generated a few cycles at a
        # time while the memory system services it; the matrices of a large layer do not fit in
        # memory
        demand = self.compute_system.get_demand_stream()
        if self.num_groups > 1:
            demand = repeated_stream(demand, self.num_groups,
                                     self.op_mat_obj.get_group_address_steps())

        # 1.5 Get the customed layout for ifmap and filter when it's being specified. The order in
        # which its lines are prefetched depends on the demand
        if self.using_ifmap_custom_layout:
            ifmap_prefetch_order = \
                layout_order(self.op_mat_obj.get_ifmap_prefetch_matrix_custom_layout(),
                             self.config.ifmap_sram_bank_bandwidth, demand, operand=0)
        if self.using_filter_custom_layout:
            filter_prefetch_order = \
                layout_order(self.op_mat_obj.get_filter_prefetch_matrix_custom_layout(),
                             self.config.filter_sram_bank_bandwidth, demand, operand=1)

        # 1.6 Get PE action counts for Accelergy energy estimation
        self.ifmap_write_action_count, self.ifmap_read_action_count, self.filter_write_action_count, self.filter_read_action_count, \
            self.ofmap_write_action_count, self.ofmap_read_action_count = \
            (count * self.num_groups for count in self.compute_system.get_pe_action_count())
        #print('DEBUG: Compute operations done')
        # 2. Setup the memory system and run the demands through it to find any memory bottleneck and generate traces


        # 2.1 Setup the memory system if it was not setup externally
        if not self.memory_system_ready_flag:
            word_size = 1           # bytes, this can be incorporated in the config file
            active_buf_frac = 0.5   # This can be incorporated in the config as well

            ifmap_buf_size_kb, filter_buf_size_kb, ofmap_buf_size_kb = self.config.get_mem_sizes()
            ifmap_buf_size_bytes = 1024 * ifmap_buf_size_kb
            filter_buf_size_bytes = 1024 * filter_buf_size_kb
            ofmap_buf_size_bytes = 1024 * ofmap_buf_size_kb

            ifmap_backing_bw = 1
            filter_backing_bw = 1
            ofmap_backing_bw = 1
            estimate_bandwidth_mode = False
            if self.config.use_user_dram_bandwidth():
                # The DRAM interface of all three operands runs at the user's Bandwidth. The
                # [layout] SRAM bank bandwidths describe the on-chip SRAM lines instead, and
                # are passed separately below.
                bws = self.config.get_bandwidths_as_list()
                ifmap_backing_bw = bws[0]
                filter_backing_bw = bws[0]
                ofmap_backing_bw = bws[0]

            else:
                arr_row, arr_col = self.config.get_array_dims()
                estimate_bandwidth_mode = True

                # The number 10 elems per cycle is arbitrary
                ifmap_backing_bw = 10
                filter_backing_bw = 10
                ofmap_backing_bw = arr_col

            self.memory_system.set_params(
                    layer_id = self.layer_id,
                    word_size=word_size,
                    ifmap_buf_size_bytes=ifmap_buf_size_bytes,
                    filter_buf_size_bytes=filter_buf_size_bytes,
                    ofmap_buf_size_bytes=ofmap_buf_size_bytes,
                    rd_buf_active_frac=active_buf_frac, wr_buf_active_frac=active_buf_frac,
                    ifmap_backing_buf_bw=ifmap_backing_bw,
                    filter_backing_buf_bw=filter_backing_bw,
                    ofmap_backing_buf_bw=ofmap_backing_bw,
                    ifmap_sram_bandwidth=self.config.ifmap_sram_bank_bandwidth,
                    filter_sram_bandwidth=self.config.filter_sram_bank_bandwidth,
                    verbose=self.verbose,
                    ifmap_sram_bank_num=self.config.ifmap_sram_bank_num,
                    ifmap_sram_bank_port=self.config.ifmap_sram_bank_port,
                    filter_sram_bank_num=self.config.filter_sram_bank_num,
                    filter_sram_bank_port=self.config.filter_sram_bank_port,
                    using_ifmap_custom_layout=self.using_ifmap_custom_layout,
                    using_filter_custom_layout=self.using_filter_custom_layout,
                    estimate_bandwidth_mode=estimate_bandwidth_mode,
                    config=self.config,
                    topo=self.topo
            )

        # 2.2 Install the prefetch orders to the read buffers to finish setup
        if self.config.use_user_dram_bandwidth() :
            self.memory_system.set_read_buf_prefetch_orders(ifmap_prefetch_order,
                                                            filter_prefetch_order)

        # 2.3 Write the traces to their files during the run, or not at all
        if self.trace_top_path is not None:
            self.memory_system.set_trace_dir(self.get_trace_dir(self.trace_top_path))
        elif self.discard_traces:
            self.memory_system.discard_traces()

        self.memory_system.service_demand_stream(demand)

        self.runs_ready = True

    #
    def set_trace_output(self, top_path=None):
        """
        Method to choose what happens to the traces, before run(). With a path, they are written
        to the files that save_traces() creates there while the simulation runs. Without one, they
        are not stored. If this method is not called, the traces are kept in memory until
        save_traces() writes them.
        """
        self.trace_top_path = top_path
        self.discard_traces = top_path is None

    #
    def get_trace_dir(self, top_path):
        """
        Method to get the directory with the traces of this layer.
        """
        return top_path + '/layer' + str(self.layer_id)

    #
    def release_matrices(self):
        """
        Method to free the memory that this layer needed for its simulation, after it has
        calculated the report data. A network has many layers, and they are all kept until the
        reports are written.
        """
        if not self.report_items_ready:
            self.calc_report_data()

        self.op_mat_obj.release_matrices()
        self.compute_system.release_matrices()
        self.memory_system.release_buffers()

    #
    def get_report_data(self):
        """
        Method to get what the reports need of a finished layer, to send it to another process.
        """
        if not self.report_items_ready:
            self.calc_report_data()

        data = {name: value for name, value in vars(self).items()
                if isinstance(value, (int, float, np.number))}
        data['energy'] = self.energy
        return data

    #
    def set_report_data(self, data):
        """
        Method to take over the report data of the same layer from another process.
        """
        vars(self).update(data)

    # Run the Accelergy energy model
    def run_energy_model(self):
        self.energy.convert_to_accelergy_params(self.memory_system,
                                                sram_bank_size=self.config.sram_bank_size,
                                                sram_row_size=self.config.sram_row_size,
                                                dram_bank_size=self.config.dram_bank_size,
                                                dram_row_size=self.config.dram_row_size)

    # Add this layer to REPEAT_CYCLE.csv
    def save_energy_report(self, top_path):
        self.energy.generate_report(top_path, self.layer_id)

    # This will write the traces
    def save_traces(self, top_path):
        """
        Method to save SRAM and DRAM traces for ifmap, filter and ofmap matrices. Traces that have
        been written to this path during the run (see set_trace_output) are complete already.
        """
        assert self.params_set_flag, 'Parameters are not set'

        dir_name = self.get_trace_dir(top_path)
        os.makedirs(dir_name, exist_ok=True)

        ifmap_sram_filename = dir_name +  '/IFMAP_SRAM_TRACE.csv'
        filter_sram_filename = dir_name + '/FILTER_SRAM_TRACE.csv'
        ofmap_sram_filename = dir_name +  '/OFMAP_SRAM_TRACE.csv'

        ifmap_dram_filename = dir_name +  '/IFMAP_DRAM_TRACE.csv'
        filter_dram_filename = dir_name + '/FILTER_DRAM_TRACE.csv'
        ofmap_dram_filename = dir_name +  '/OFMAP_DRAM_TRACE.csv'

        self.memory_system.print_ifmap_sram_trace(ifmap_sram_filename)
        self.memory_system.print_ifmap_dram_trace(ifmap_dram_filename)
        self.memory_system.print_filter_sram_trace(filter_sram_filename)
        self.memory_system.print_filter_dram_trace(filter_dram_filename)
        self.memory_system.print_ofmap_sram_trace(ofmap_sram_filename)
        self.memory_system.print_ofmap_dram_trace(ofmap_dram_filename)

    #
    def calc_report_data(self):
        """
        Method to generate the report data for a single layer if the run is already completed. This
        method collects and calculates the data for compute, bandwidth and detail reports.
        """
        assert self.runs_ready, 'Runs are not done yet'

        # Compute report
        self.total_cycles = self.memory_system.get_total_compute_cycles()# - self.memory_system.get_stall_cycles()
        self.stall_cycles = self.memory_system.get_stall_cycles()
        self.overall_util = (self.num_compute * 100) / (self.total_cycles * self.num_mac_unit)
        self.mapping_eff = self.compute_system.get_avg_mapping_efficiency() * 100
        self.compute_util = self.compute_system.get_avg_compute_utilization() * 100

        # BW report
        self.ifmap_sram_reads = self.compute_system.get_ifmap_requests() * self.num_groups
        self.filter_sram_reads = self.compute_system.get_filter_requests() * self.num_groups
        self.ofmap_sram_writes = self.compute_system.get_ofmap_requests() * self.num_groups
        self.avg_ifmap_sram_bw = self.ifmap_sram_reads / self.total_cycles

        self.avg_filter_sram_bw = self.filter_sram_reads / self.total_cycles
        self.avg_filter_metadata_sram_bw = self.metadata_reads / self.total_cycles

        self.avg_ofmap_sram_bw = self.ofmap_sram_writes / self.total_cycles

        # Detail report
        self.ifmap_sram_start_cycle, self.ifmap_sram_stop_cycle \
            = self.memory_system.get_ifmap_sram_start_stop_cycles()

        self.filter_sram_start_cycle, self.filter_sram_stop_cycle \
            = self.memory_system.get_filter_sram_start_stop_cycles()

        self.ofmap_sram_start_cycle, self.ofmap_sram_stop_cycle \
            = self.memory_system.get_ofmap_sram_start_stop_cycles()

        self.ifmap_dram_start_cycle, self.ifmap_dram_stop_cycle, self.ifmap_dram_reads \
            = self.memory_system.get_ifmap_dram_details()

        self.filter_dram_start_cycle, self.filter_dram_stop_cycle, self.filter_dram_reads \
            = self.memory_system.get_filter_dram_details()

        self.ofmap_dram_start_cycle, self.ofmap_dram_stop_cycle, self.ofmap_dram_writes \
            = self.memory_system.get_ofmap_dram_details()
        
        # Number of cycles from the first DRAM read to the last DRAM write, both included
        self.overall_cycles = int(self.ofmap_dram_stop_cycle - min(self.ifmap_dram_start_cycle,self.filter_dram_start_cycle)) + 1
        
        # BW calc for DRAM access
        self.avg_ifmap_dram_bw = self.ifmap_dram_reads / \
                                (self.ifmap_dram_stop_cycle - self.ifmap_dram_start_cycle + 1)
        self.avg_filter_dram_bw = self.filter_dram_reads / \
                                (self.filter_dram_stop_cycle - self.filter_dram_start_cycle + 1)
        self.avg_ofmap_dram_bw = self.ofmap_dram_writes / \
                                (self.ofmap_dram_stop_cycle - self.ofmap_dram_start_cycle + 1)
        if not self.config.use_user_dram_bandwidth():
            # Estimate bandwidth (CALC) mode reports the bandwidth a layer needs. For the
            # OFMAP that is the smallest DRAM bandwidth at which its writes do not stall the
            # array (issue #107), not the average over the drains: most of the OFMAP can
            # leave after the layer, at the default bandwidth, which says nothing about
            # what the layer needs.
            self.avg_ofmap_dram_bw = self.memory_system.get_ofmap_dram_bw_estimate()

        self.report_items_ready = True

    #
    def get_layer_id(self):
        """
        Method to return layer id.
        """
        assert self.params_set_flag, 'Parameters are not set yet'
        return self.layer_id

    #
    def get_compute_report_items(self):
        """
        Method to calculate data for the compute report if not already done.
        """
        if not self.report_items_ready:
            self.calc_report_data()

        items = [self.overall_cycles,
                 self.total_cycles,
                 self.stall_cycles,
                 self.overall_util,
                 self.mapping_eff,
                 self.compute_util]
        return items

    #
    def get_bandwidth_report_items(self):
        """
        Method to calculate data for the bandwidth report if not already done.
        """
        if not self.report_items_ready:
            self.calc_report_data()


        if self.config.sparsity_support is True:
            items = [self.avg_ifmap_sram_bw,
                     self.avg_filter_sram_bw,
                     self.avg_filter_metadata_sram_bw,
                     self.avg_ofmap_sram_bw]
        else:
            items = [self.avg_ifmap_sram_bw, self.avg_filter_sram_bw, self.avg_ofmap_sram_bw]
        items += [self.avg_ifmap_dram_bw, self.avg_filter_dram_bw, self.avg_ofmap_dram_bw]

        return items

    #
    def get_detail_report_items(self):
        """
        Method to calculate data for the detailed report if not already done.
        """
        if not self.report_items_ready:
            self.calc_report_data()

        items = [self.ifmap_sram_start_cycle, self.ifmap_sram_stop_cycle, self.ifmap_sram_reads]
        items += [self.filter_sram_start_cycle, self.filter_sram_stop_cycle, self.filter_sram_reads]
        items += [self.ofmap_sram_start_cycle, self.ofmap_sram_stop_cycle, self.ofmap_sram_writes]
        items += [self.ifmap_dram_start_cycle, self.ifmap_dram_stop_cycle, self.ifmap_dram_reads]
        items += [self.filter_dram_start_cycle, self.filter_dram_stop_cycle, self.filter_dram_reads]
        items += [self.ofmap_dram_start_cycle, self.ofmap_dram_stop_cycle, self.ofmap_dram_writes]
        items += [self.ifmap_write_action_count, self.ifmap_read_action_count, self.filter_write_action_count, self.filter_read_action_count, \
            self.ofmap_write_action_count, self.ofmap_read_action_count]

        return items

    #
    def get_sparse_report_items(self):
        """
        Method to calculate data for the sparse report if not already done.
        """
        if not self.report_items_ready:
            self.calc_report_data()

        items = [self.original_filter_size, self.new_filter_size, self.metadata_reads]
        items += [self.avg_filter_metadata_sram_bw]

        return items
