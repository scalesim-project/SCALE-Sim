import math
import os.path

from scalesim.compute.demand_stream import address_matrix
from scalesim.compute.operand_matrix import operand_matrix
from scalesim.memory.double_buffered_scratchpad_mem import double_buffered_scratchpad

from krittika.config.krittika_config import KrittikaConfig
from krittika.partition_manager import PartitionManager
from krittika.compute.compute_node import ComputeNode
from krittika.time_model import TimeModel


class SingleLayerSim:
    '''
        The objective of this class is to:
        1. Read the operand matrices
        2. Get the schedule from the scheduler class object
        3. Partition the operand matrix
        4. Run the partitioned operand matrix for compute
        5. Run the generated demands from each compute element
    '''
    def __init__(self):

        # Member objects
        self.op_mat_obj = operand_matrix()
        self.partitioner_obj = PartitionManager()
        self.config_obj = KrittikaConfig()

        # Variables determining state
        self.layer_id = 0
        self.num_input_part = 0
        self.num_filter_part = 0
        self.compute_node_list = []
        self.all_node_mem_objects = []
        self.simd_operand_matrix = None     # input of an activation layer
        self.operands = None                # ifmap, filter and ofmap operand matrices

        #
        self.log_top_path = './'

        # Reports: Per core
        self.total_cycles_list = []
        self.stall_cycles_list = []
        self.overall_util_list = []
        self.mapping_eff_list = []
        self.compute_util_list = []

        # Time report: time of each core in microseconds, and the model it comes from
        self.core_time_list = []
        self.time_model_name = ''

        self.ifmap_sram_reads_list = []
        self.filter_sram_reads_list = []
        self.ofmap_sram_writes_list = []
        self.avg_ifmap_sram_bw_list = []
        self.avg_filter_sram_bw_list = []
        self.avg_ofmap_sram_bw_list = []

        self.ifmap_sram_start_cycle_list = []
        self.ifmap_sram_stop_cycle_list = []
        self.filter_sram_start_cycle_list = []
        self.filter_sram_stop_cycle_list = []
        self.ofmap_sram_start_cycle_list = []
        self.ofmap_sram_stop_cycle_list = []

        self.ifmap_dram_start_cycle_list = []
        self.ifmap_dram_stop_cycle_list = []
        self.filter_dram_start_cycle_list = []
        self.filter_dram_stop_cycle_list = []
        self.ofmap_dram_start_cycle_list = []
        self.ofmap_dram_stop_cycle_list = []

        self.ifmap_dram_reads_list = []
        self.filter_dram_reads_list = []
        self.ofmap_dram_writes_list = []

        self.avg_ifmap_dram_bw_list = []
        self.avg_filter_dram_bw_list = []
        self.avg_ofmap_dram_bw_list = []

        # Flags
        self.verbose = True
        self.params_set = False
        self.compute_done = False
        self.mem_traces_done = False
        self.report_metrics_ready = False
        self.trace_output = 'memory'        # see set_trace_output()

    #
    def set_params(self,
                   config_obj=KrittikaConfig(),
                   op_mat_obj=operand_matrix(),
                   partitioner_obj=PartitionManager(),
                   layer_id=0,
                   verbosity=True,
                   log_top_path='./'):

        self.verbose = verbosity
        self.log_top_path = log_top_path

        self.config_obj = config_obj
        self.op_mat_obj = op_mat_obj
        self.partitioner_obj = partitioner_obj

        self.layer_id = layer_id

        self.params_set = True

    #
    def run(self):
        self.num_input_part, self.num_filter_part = self.partitioner_obj.get_layer_partitions(layer_id=self.layer_id)

        self.compute_node_list = []

        self.run_compute_all_parts()
        self.run_mem_sim_all_parts()

    #
    def set_trace_output(self, save_traces):
        # To be called before run(). True: the traces go to the files of save_traces() while the
        # layer runs. False: they are not stored. Without this call they stay in memory.
        self.trace_output = 'files' if save_traces else 'none'

    #
    def get_trace_dir(self, core_id):
        return self.log_top_path + '/traces/layer' + str(self.layer_id) + '/core' + str(core_id)

    #
    def get_operand_matrices(self):
        if self.operands is None:
            self.operands = self.op_mat_obj.get_operands()
        return self.operands

    #
    def run_compute_all_parts(self):
        ifmap_matrix, filter_matrix, ofmap_matrix = self.get_operand_matrices()
        compute_unit, opt_dataflow = self.partitioner_obj.get_opt_compute_params(layer_id=self.layer_id)
        if compute_unit != 'matmul':
            raise ValueError(f"Layer {self.layer_id} is a conv or GEMM layer assigned to '{compute_unit}' "
                             "cores. Conv and GEMM layers run on matmul cores; vector cores run "
                             "activation layers only.")
        input_rows_per_part = math.ceil(ifmap_matrix.shape[0] / self.num_input_part)

        # The filter parts share the filters of the layer. For a depth-wise convolution they share
        # the channels, with all filters of a channel: the operand matrices are those of the first
        # channel, and a core runs its channels one after the other
        num_channels = self.op_mat_obj.num_groups
        is_depthwise = num_channels > 1
        num_filters = num_channels if is_depthwise else filter_matrix.shape[1]
        filter_cols_per_part = math.ceil(num_filters / self.num_filter_part)

        for inp_part in range(self.num_input_part):
            ifmap_row_start = inp_part * input_rows_per_part
            ifmap_row_end = min(ifmap_row_start + input_rows_per_part, ifmap_matrix.shape[0])

            if ifmap_row_start >= ifmap_row_end:
                continue        # fewer rows than input parts: the remaining cores have no work

            ifmap_part = ifmap_matrix[ifmap_row_start:ifmap_row_end,:]

            for filt_part in range(self.num_filter_part):

                filt_col_start = filt_part * filter_cols_per_part
                filt_col_end = min(filt_col_start + filter_cols_per_part, num_filters)
                if filt_col_start >= filt_col_end:
                    continue    # fewer filters than filter parts

                filter_cols = slice(None) if is_depthwise else slice(filt_col_start, filt_col_end)
                filter_part = filter_matrix[:, filter_cols]
                ofmap_part = ofmap_matrix[ifmap_row_start: ifmap_row_end, filter_cols]

                this_part_compute_node = ComputeNode()
                this_part_compute_node.set_params(config=self.config_obj,
                                                  compute_unit=compute_unit,
                                                  dataflow=opt_dataflow)

                this_part_compute_node.set_operands(ifmap_opmat=ifmap_part,
                                                    filter_opmat=filter_part,
                                                    ofmap_opmat=ofmap_part)
                if is_depthwise:
                    this_part_compute_node.set_channels(filt_col_start,
                                                        filt_col_end - filt_col_start,
                                                        self.op_mat_obj.get_group_address_steps())

                self.compute_node_list += [this_part_compute_node]

        self.compute_done = True
        
    #
    def run_simd_all_parts(self, operand_matrix, optype = 'relu'):
        _, use_vector = self.config_obj.get_compute_unit_valids()
        if not use_vector:
            raise ValueError(f"Layer {self.layer_id} is an activation layer and needs vector cores, "
                             "but the config has 'Vector Core Present = False'.")

        self.simd_operand_matrix = operand_matrix
        self.num_input_part = 1
        self.num_filter_part = self.config_obj.get_num_cores()

        input_rows_per_part = math.ceil((operand_matrix.shape[0]) / (self.num_input_part*self.num_filter_part))

        for inp_part in range(self.num_input_part):
            for filt_part in range(self.num_filter_part):

                operand_row_start = (inp_part+filt_part) * input_rows_per_part
                operand_row_end = operand_row_start + input_rows_per_part
                if operand_row_end > operand_matrix.shape[0]:
                    operand_row_end = operand_matrix.shape[0]

                operand_part = operand_matrix[operand_row_start: operand_row_end, :]
                if operand_part.shape[0] == 0:
                    continue    # fewer rows than cores: the remaining cores have no work

                this_part_compute_node = ComputeNode()
                this_part_compute_node.set_params(config=self.config_obj,
                                                  compute_unit='vector', optype = optype)

                this_part_compute_node.set_operands(ifmap_opmat=operand_part)

                self.compute_node_list += [this_part_compute_node]

        self.compute_done = True


    #
    def run_mem_sim_all_parts(self):
        assert self.compute_done

        bandwidth_mode = self.config_obj.get_bandwidth_use_mode()
        per_core_ifmap_buf_size, per_core_fitler_buf_size, per_core_ofmap_buf_size \
            = ([i * 1024 for i in self.config_obj.get_per_unit_sram_sizes_kb()])

        per_core_ifmap_bw, per_core_filter_bw, per_core_ofmap_bw\
            = self.config_obj.get_interface_bandwidths()

        if self.trace_output == 'files':
            self.build_trace_log_dirs()

        for core_id, compute_node in enumerate(self.compute_node_list):

            this_part_mem = double_buffered_scratchpad()
            this_part_mem.set_params(verbose=self.verbose,
                                     # True only in CALC mode (the mode is a string, so passing it
                                     # as it is always selected the estimate-bandwidth buffers)
                                     estimate_bandwidth_mode=(bandwidth_mode == 'CALC'),
                                     ifmap_buf_size_bytes=per_core_ifmap_buf_size,
                                     filter_buf_size_bytes=per_core_fitler_buf_size,
                                     ofmap_buf_size_bytes=per_core_ofmap_buf_size,
                                     ifmap_backing_buf_bw=per_core_ifmap_bw,
                                     filter_backing_buf_bw=per_core_filter_bw,
                                     ofmap_backing_buf_bw=per_core_ofmap_bw
                                     )

            if bandwidth_mode == 'USER':
                this_part_mem.set_read_buf_prefetch_orders(*compute_node.get_prefetch_orders())

            if self.trace_output == 'files':
                this_part_mem.set_trace_dir(self.get_trace_dir(core_id))
            elif self.trace_output == 'none':
                this_part_mem.discard_traces()

            this_part_mem.service_demand_stream(compute_node.get_demand_stream())
            # Only the reports and the traces of this core are needed from here on
            this_part_mem.release_buffers()
            compute_node.release_matrices()

            self.all_node_mem_objects += [this_part_mem]

        self.mem_traces_done = True


    # 
    def gather_simd_report_items_across_cores(self, time_model=None, optype='relu'):
        assert self.compute_done
        if time_model is None:
            time_model = TimeModel()
        self.time_model_name = time_model.activation_model_name(optype)

        for core_id in range(len(self.compute_node_list)):
            compute_system = self.compute_node_list[core_id]

            # Compute report
            num_compute = compute_system.get_num_compute()
            num_unit = compute_system.get_num_units()
            total_cycles = compute_system.get_total_cycles()
            
            stall_cycles = 0

            overall_util = (num_compute * 100) / (total_cycles * num_unit)
            mapping_eff = compute_system.get_avg_mapping_efficiency() * 100
            compute_util = compute_system.get_avg_compute_utilization() * 100

            self.total_cycles_list += [total_cycles]
            self.stall_cycles_list += [stall_cycles]
            self.overall_util_list += [overall_util]
            self.mapping_eff_list += [mapping_eff]
            self.compute_util_list += [compute_util]

            # Time report
            self.core_time_list += [time_model.get_vector_core_time(optype,
                                                                    compute_system.get_operand_dims())]

    #
    def gather_report_items_across_cores(self, time_model=None):
        assert self.compute_done and self.mem_traces_done
        if time_model is None:
            time_model = TimeModel()
        self.time_model_name = time_model.matmul_model_name()

        for core_id in range(len(self.compute_node_list)):
            compute_system = self.compute_node_list[core_id]
            memory_system = self.all_node_mem_objects[core_id]

            # Compute report
            num_compute = compute_system.get_num_compute()
            num_unit = compute_system.get_num_units()
            total_cycles = memory_system.get_total_compute_cycles()
            
            stall_cycles = memory_system.get_stall_cycles()
            overall_util = (num_compute * 100) / (total_cycles * num_unit)
            mapping_eff = compute_system.get_avg_mapping_efficiency() * 100
            compute_util = compute_system.get_avg_compute_utilization() * 100

            self.total_cycles_list += [total_cycles]
            self.stall_cycles_list += [stall_cycles]
            self.overall_util_list += [overall_util]
            self.mapping_eff_list += [mapping_eff]
            self.compute_util_list += [compute_util]

            # Time report
            input_rows, window_size, filter_cols = compute_system.get_operand_dims()
            self.core_time_list += [time_model.get_matmul_core_time(total_cycles, input_rows,
                                                                    filter_cols, window_size)]

            # BW report
            ifmap_sram_reads = compute_system.get_ifmap_requests()
            filter_sram_reads = compute_system.get_filter_requests()
            ofmap_sram_writes = compute_system.get_ofmap_requests()
            avg_ifmap_sram_bw = ifmap_sram_reads / total_cycles
            avg_filter_sram_bw = filter_sram_reads / total_cycles
            avg_ofmap_sram_bw = ofmap_sram_writes / total_cycles

            self.ifmap_sram_reads_list += [ifmap_sram_reads]
            self.filter_sram_reads_list += [filter_sram_reads]
            self.ofmap_sram_writes_list += [ofmap_sram_writes]
            self.avg_ifmap_sram_bw_list += [avg_ifmap_sram_bw]
            self.avg_filter_sram_bw_list += [avg_filter_sram_bw]
            self.avg_ofmap_sram_bw_list += [avg_ofmap_sram_bw]

            # Detail report
            ifmap_sram_start_cycle, ifmap_sram_stop_cycle = memory_system.get_ifmap_sram_start_stop_cycles()
            filter_sram_start_cycle, filter_sram_stop_cycle = memory_system.get_filter_sram_start_stop_cycles()
            ofmap_sram_start_cycle, ofmap_sram_stop_cycle = memory_system.get_ofmap_sram_start_stop_cycles()

            ifmap_dram_start_cycle, ifmap_dram_stop_cycle, ifmap_dram_reads = memory_system.get_ifmap_dram_details()
            filter_dram_start_cycle, filter_dram_stop_cycle, filter_dram_reads = memory_system.get_filter_dram_details()
            ofmap_dram_start_cycle, ofmap_dram_stop_cycle, ofmap_dram_writes = memory_system.get_ofmap_dram_details()

            self.ifmap_sram_start_cycle_list += [ifmap_sram_start_cycle]
            self.ifmap_sram_stop_cycle_list += [ifmap_sram_stop_cycle]
            self.filter_sram_start_cycle_list += [filter_sram_start_cycle]
            self.filter_sram_stop_cycle_list += [filter_sram_stop_cycle]
            self.ofmap_sram_start_cycle_list += [ofmap_sram_start_cycle]
            self.ofmap_sram_stop_cycle_list += [ofmap_sram_stop_cycle]

            self.ifmap_dram_start_cycle_list += [ifmap_dram_start_cycle]
            self.ifmap_dram_stop_cycle_list += [ifmap_dram_stop_cycle]
            self.filter_dram_start_cycle_list += [filter_dram_start_cycle]
            self.filter_dram_stop_cycle_list += [filter_dram_stop_cycle]
            self.ofmap_dram_start_cycle_list += [ofmap_dram_start_cycle]
            self.ofmap_dram_stop_cycle_list += [ofmap_dram_stop_cycle]

            self.ifmap_dram_reads_list += [ifmap_dram_reads]
            self.filter_dram_reads_list += [filter_dram_reads]
            self.ofmap_dram_writes_list += [ofmap_dram_writes]

            # BW calc for DRAM access
            avg_ifmap_dram_bw = ifmap_dram_reads / (ifmap_dram_stop_cycle - ifmap_dram_start_cycle + 1)
            avg_filter_dram_bw = filter_dram_reads / (filter_dram_stop_cycle - filter_dram_start_cycle + 1)
            avg_ofmap_dram_bw = ofmap_dram_writes / (ofmap_dram_stop_cycle - ofmap_dram_start_cycle + 1)
            if self.config_obj.get_bandwidth_use_mode() == 'CALC':
                # CALC mode reports what the core needs, as scalesim does: the smallest OFMAP
                # DRAM bandwidth at which its writes do not stall the array
                avg_ofmap_dram_bw = memory_system.get_ofmap_dram_bw_estimate()

            self.avg_ifmap_dram_bw_list += [avg_ifmap_dram_bw]
            self.avg_filter_dram_bw_list += [avg_filter_dram_bw]
            self.avg_ofmap_dram_bw_list += [avg_ofmap_dram_bw]

        self.report_metrics_ready = True

    #
    def save_traces(self):
        assert self.mem_traces_done
        self.build_trace_log_dirs()

        for part_idx in range(len(self.all_node_mem_objects)):
            trace_dir_name = self.get_trace_dir(part_idx)

            ifmap_sram_filename = trace_dir_name + '/IFMAP_SRAM_TRACE.csv'
            filter_sram_filename = trace_dir_name + '/FILTER_SRAM_TRACE.csv'
            ofmap_sram_filename = trace_dir_name + '/OFMAP_SRAM_TRACE.csv'

            ifmap_dram_filename = trace_dir_name + '/IFMAP_DRAM_TRACE.csv'
            filter_dram_filename = trace_dir_name + '/FILTER_DRAM_TRACE.csv'
            ofmap_dram_filename = trace_dir_name + '/OFMAP_DRAM_TRACE.csv'

            memory_system = self.all_node_mem_objects[part_idx]
            memory_system.print_ifmap_sram_trace(ifmap_sram_filename)
            memory_system.print_ifmap_dram_trace(ifmap_dram_filename)
            memory_system.print_filter_sram_trace(filter_sram_filename)
            memory_system.print_filter_dram_trace(filter_dram_filename)
            memory_system.print_ofmap_sram_trace(ofmap_sram_filename)
            memory_system.print_ofmap_dram_trace(ofmap_dram_filename)

#
    def build_trace_log_dirs(self):
        self.check_and_build(self.log_top_path)

        l1_dir = self.log_top_path + '/traces'
        self.check_and_build(l1_dir)

        l2_dir = l1_dir + '/layer' + str(self.layer_id)
        self.check_and_build(l2_dir)

        for core_id in range(len(self.compute_node_list)):
            this_core_dir = l2_dir + '/core' + str(core_id)
            self.check_and_build(this_core_dir)

    def get_ofmap_operand_matrix(self):
        # An activation layer's output has the shape of its input
        if self.simd_operand_matrix is not None:
            return self.simd_operand_matrix

        if not self.compute_done:
            self.run_compute_all_parts()

        _, _, ofmap_matrix = self.get_operand_matrices()
        if self.op_mat_obj.num_groups > 1:
            # Depth-wise convolution: the ofmap of all channels, not only of the first one
            rows, filters = ofmap_matrix.shape
            return address_matrix(self.op_mat_obj.calc_ofmap_elem_addr, range(rows),
                                  range(filters * self.op_mat_obj.num_groups))
        return ofmap_matrix



    @staticmethod
    def check_and_build(dirname):
        if not os.path.isdir(dirname):
            cmd = 'mkdir ' + dirname
            os.system(cmd)






