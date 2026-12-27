import numpy as np

from scalesim.compute.demand_stream import group_order, repeated_stream

from krittika.config.krittika_config import KrittikaConfig
from krittika.compute.mat_mul.systolic_mat_mul_os import SystolicMatMulOS
from krittika.compute.mat_mul.systolic_mat_mul_ws import SystolicMatMulWS
from krittika.compute.mat_mul.systolic_mat_mul_is import SystolicMatMulIS
from krittika.compute.simd.simd import simd


class ComputeNode:
    """One core. There are two kinds, which are separate hardware:

    - 'matmul': a systolic array for conv and GEMM layers, with a dataflow (os, ws or is).
    - 'vector': a SIMD/vector unit for activation layers. It has no dataflow.
    """
    def __init__(self):
        # Valid identifiers
        self.valid_compute_units = ['matmul', 'vector']
        self.valid_dataflow = ['os', 'ws', 'is']

        # Member Objects
        self.selected_compute_node = SystolicMatMulOS()
        self.config_obj = KrittikaConfig()

        # State
        self.dataflow = 'os'
        self.compute_unit = 'matmul'

        # Operand_matrices
        self.ifmap_matrix = np.ones((1, 1))
        self.filter_matrix = np.ones((1, 1))
        self.ofmap_matrix = np.ones((1, 1))

        # Channels of a depth-wise convolution: see set_channels()
        self.first_channel = 0
        self.num_channels = 1
        self.channel_address_steps = None

        # Flags
        self.params_set = False
        self.operands_valid = False
        self.matrices_valid = False

    #
    def set_params(self,
                   config=KrittikaConfig(),
                   compute_unit='matmul',
                   dataflow='ws', optype = 'relu'):

        if compute_unit == 'simd':      # earlier name of the vector unit
            compute_unit = 'vector'
        assert compute_unit in self.valid_compute_units

        self.config_obj = config
        self.compute_unit = compute_unit
        self.dataflow = dataflow

        if compute_unit == 'matmul':
            assert dataflow in self.valid_dataflow
            if dataflow == 'os':
                self.selected_compute_node = SystolicMatMulOS()

            elif dataflow == 'ws':
                self.selected_compute_node = SystolicMatMulWS()

            elif dataflow == 'is':
                self.selected_compute_node = SystolicMatMulIS()

            arr_row, arr_col = self.config_obj.get_matmul_dims()
            bw_mode = self.config_obj.get_bandwidth_use_mode()
            bandwidth = self.config_obj.get_interface_bandwidths()[0]
            self.selected_compute_node.set_params(bw_mode = bw_mode, bandwidth = bandwidth, arr_row=arr_row, arr_col=arr_col)

            if self.operands_valid:
                self.selected_compute_node.set_operands(
                    op_outmat=self.ofmap_matrix,
                    op_inmat1=self.ifmap_matrix,
                    op_inmat2=self.filter_matrix
                )

        elif compute_unit == 'vector':
            # No dataflow: the unit applies one operation to 'simd length' elements per step
            self.selected_compute_node = simd()
            num_simd_units = self.config_obj.get_simd_length()
            self.selected_compute_node.set_params(num_units=num_simd_units, simd_op = optype)


        self.params_set = True

    #
    def set_operands(self,
                     ifmap_opmat=np.ones((1,1)),
                     filter_opmat=np.ones((1,1)),
                     ofmap_opmat=np.ones((1,1))
                     ):

        self.ifmap_matrix = ifmap_opmat
        self.filter_matrix = filter_opmat
        self.ofmap_matrix = ofmap_opmat

        self.operands_valid = True

        if self.params_set:
            if self.compute_unit == 'matmul':
                self.selected_compute_node.set_operands(
                    op_outmat=self.ofmap_matrix,
                    op_inmat1=self.ifmap_matrix,
                    op_inmat2=self.filter_matrix
                )
            elif self.compute_unit == 'vector':
                self.selected_compute_node.set_operands(op_matrix=ifmap_opmat)
                self.selected_compute_node.calc_simd_unit()

    #
    def set_channels(self, first_channel, num_channels, address_steps):
        """
        For a depth-wise convolution, whose operand matrices are those of its first channel: this
        core runs 'num_channels' channels one after the other, from 'first_channel' on.
        'address_steps' has the distance between the addresses of two consecutive channels for
        the ifmap, the filter and the ofmap.
        """
        assert self.compute_unit == 'matmul' and first_channel >= 0 and num_channels > 0
        self.first_channel = first_channel
        self.num_channels = num_channels
        self.channel_address_steps = address_steps

    #
    def calc_demand_matrices(self):
        assert self.params_set and self.operands_valid
        self.selected_compute_node.create_all_operand_demand_matrix()

        self.matrices_valid = True

    #
    def get_demand_matrices(self):
        if not self.matrices_valid:
            self.calc_demand_matrices()

        return self.selected_compute_node.get_demand_matrices()

    #
    def get_demand_stream(self):
        """The demand a few cycles at a time. The demand matrices of a large layer do not fit
        in memory, so they are not built."""
        assert self.params_set and self.operands_valid
        demand = self.selected_compute_node.get_demand_stream()
        if self.channel_address_steps is not None:
            demand = repeated_stream(demand, self.num_channels, self.channel_address_steps,
                                     self.first_channel)
        return demand

    #
    def release_matrices(self):
        self.selected_compute_node.release_matrices()
        self.matrices_valid = False

    #
    def get_prefetch_orders(self):
        """The order in which the ifmap and the filter are prefetched, without the matrices."""
        assert self.params_set and self.operands_valid
        orders = self.selected_compute_node.get_fetch_orders()
        if self.channel_address_steps is not None:
            # Each channel is prefetched on its own
            orders = tuple(group_order(order, step, self.first_channel)
                           for order, step in zip(orders, self.channel_address_steps))
        return orders

    #
    def get_prefetch_matrices(self):
        assert self.params_set and self.operands_valid
        return self.selected_compute_node.get_fetch_matrices()

    #
    def get_num_compute(self):
        assert self.operands_valid
        if self.compute_unit == 'matmul':
            num_compute = self.ifmap_matrix.shape[0] * self.ifmap_matrix.shape[1] * self.filter_matrix.shape[1]
            num_compute *= self.num_channels
        elif self.compute_unit == 'vector':
            num_compute = self.ifmap_matrix.shape[0] * self.ifmap_matrix.shape[1] 
        return num_compute

    #
    def get_operand_dims(self):
        """Shape of the work this core does: (input rows, window size, filter columns) on
        a matmul core, the shape of the tensor on a vector core. For a depth-wise convolution,
        the input rows of all channels of this core count."""
        assert self.operands_valid
        if self.compute_unit == 'matmul':
            return self.ifmap_matrix.shape[0] * self.num_channels, self.ifmap_matrix.shape[1], \
                self.filter_matrix.shape[1]
        return self.ifmap_matrix.shape

    #
    def get_num_units(self):
        assert self.params_set

        if self.compute_unit == 'matmul':
            num_units = self.selected_compute_node.get_num_mac()
        elif self.compute_unit == 'vector':
            num_units = self.config_obj.get_simd_length()
        return num_units
    
    #
    def get_avg_mapping_efficiency(self):
        assert self.operands_valid

        return self.selected_compute_node.get_avg_mapping_efficiency()
    
    #
    def get_total_cycles(self):
        assert self.operands_valid

        return self.selected_compute_node.get_compute_cycles()


    #
    def get_avg_compute_utilization(self):
        assert self.operands_valid

        return self.selected_compute_node.get_avg_compute_utilization()
    
    #
    def get_ifmap_requests(self):
        assert self.operands_valid

        return self.selected_compute_node.get_mat1_reads() * self.num_channels

    #
    def get_filter_requests(self):
        assert self.operands_valid

        return self.selected_compute_node.get_mat2_reads() * self.num_channels
    
    #
    def get_ofmap_requests(self):
        assert self.operands_valid

        return self.selected_compute_node.get_outmat_writes() * self.num_channels
