"""
This module implements the 'systolic_compute_is' class, which simulates a systolic array with Weight
Stationary (WS) dataflow. It handles operand prefetching, demand matrix creation, and performance
metrics such as mapping efficiency and compute utilization. It also tracks read and write requests
for IFMAP, Filter, and OFMAP operations.
"""

from array import array
import math
import numpy as np
from scalesim.scale_config import scale_config as cfg
from scalesim.compute.demand_stream import (concatenate_folds, count_requests, demand_fold,
                                            demand_stream, fold_list, prefetch_order,
                                            shared_use_order)
from scalesim.compute.compression import compression as cp

class systolic_compute_ws:
    """
    Class that computes the output using Weight Stationary dataflow.
    """
    #
    def __init__(self):
        """
        __init__ method.
        """
        # Params set by user
        self.config = cfg()
        self.sparsity_ratio_N = 1
        self.sparsity_ratio_M = 1

        self.ifmap_op_mat = np.zeros((1, 1))
        self.ofmap_op_mat = np.zeros((1, 1))
        self.filter_op_mat = np.zeros((1, 1))

        # Derived parameters
        self.Sr = 0
        self.Sc = 0
        self.T = 0

        self.arr_row = 0
        self.arr_col = 0

        self.row_fold = 1
        self.col_fold = 1

        # Generated matrices
        self.ifmap_op_mat_trans = np.zeros((1,1))
        self.ifmap_prefetch_matrix = np.zeros((1,1))
        self.filter_prefetch_matrix = np.zeros((1,1))

        self.ifmap_demand_matrix = np.zeros((1,1))
        self.ofmap_demand_matrix = np.zeros((1,1))
        self.filter_demand_matrix = np.zeros((1,1))

        self.ifmap_op_mat_original = np.zeros((1,1))
        self.sparsity_filter_array = np.zeros((1,1))

        # Generated metrics
        self.ifmap_reads = 0
        self.filter_reads = 0
        self.ofmap_writes = 0

        self.mapping_efficiency_per_fold = array('d')
        self.compute_utility_per_fold = array('d')

        # Flags
        self.params_set_flag = False
        self.prefetch_mat_ready_flag = False
        self.demand_mat_ready_flag = False

        # Description of the demand of each fold (see demand_stream.py), once it is known
        self.ifmap_demand_folds = None
        self.filter_demand_folds = None
        self.ofmap_demand_folds = None
        self.released_flag = False      # the folds were known, but have been released
        self.operands_released_flag = False     # the operands as well, as they were arrays

        # Used PE array (for Accelergy action counts)
        self.row_used_fold = array('q')
        self.col_used_fold = array('q')

        # Compression
        self.compression = cp()

    #
    def set_params(self,
                   config_obj=cfg(),
                   ifmap_op_mat = np.zeros((1,1)),
                   ofmap_op_mat = np.zeros((1,1)),
                   filter_op_mat = np.zeros((1,1)),
                   sparsity_ratio_N = 1,
                   sparsity_ratio_M = 1,
                   ifmap_op_mat_original = np.zeros((1,1)),
                   sparsity_filter_array = np.zeros((1,1))
                ):
        """
        Method to set the weight stationary run parameters for housekeeping.
        """

        self.config = config_obj
        self.ifmap_op_mat = ifmap_op_mat
        self.filter_op_mat = filter_op_mat
        self.ofmap_op_mat = ofmap_op_mat
        self.sparsity_ratio_N = sparsity_ratio_N
        self.sparsity_ratio_M = sparsity_ratio_M

        self.ifmap_op_mat_original = ifmap_op_mat_original
        self.sparsity_filter_array = sparsity_filter_array

        ifmap_col = self.ifmap_op_mat.shape[1]
        filter_row = self.filter_op_mat.shape[0]

        if not self.config.sparsity_support and not self.config.sparsity_optimized_mapping:
            assert ifmap_col == filter_row, "Dimension mismatch between operands"

        self.Sr = self.ifmap_op_mat.shape[1]
        self.Sc = self.filter_op_mat.shape[1]
        self.T = self.ifmap_op_mat.shape[0]

        self.arr_row, self.arr_col = self.config.get_array_dims()

        self.row_fold = math.ceil(self.Sr / self.arr_row) # to be used for prefetch matrices
        self.row_fold_demand_matrices = math.ceil(self.filter_op_mat.shape[0] / self.arr_row)
        self.col_fold = math.ceil(self.Sc / self.arr_col)

        if self.operands_released_flag:
            # There are new operands. Describe the folds again
            self.ifmap_demand_folds = None
            self.filter_demand_folds = None
            self.ofmap_demand_folds = None
            self.released_flag = False
            self.operands_released_flag = False

        self.params_set_flag = True

    #
    def create_prefetch_matrices(self):
        """
        Method to create ifmap and filter prefetch matrices. These matrices are prefetched in the
        SRAM before running memory simulation.
        """
        assert self.params_set_flag, 'Parameters are not set'

        self.create_ifmap_prefetch_mat()
        self.create_filter_prefetch_mat()

        self.prefetch_mat_ready_flag = True

    #
    def create_ifmap_prefetch_mat(self):
        """
        Method to create ifmap prefetch matrix.
        """
        self.ifmap_prefetch_matrix = self.get_ifmap_prefetch_order().matrix()

    #
    def create_filter_prefetch_mat(self):
        """
        Method to create filter prefetch matrix.
        """
        self.filter_prefetch_matrix = self.get_filter_prefetch_order().matrix()

    #
    def get_prefetch_orders(self):
        """
        Method to get the order in which the ifmap and filter addresses are prefetched, without
        creating the prefetch matrices.
        """
        return self.get_ifmap_prefetch_order(), self.get_filter_prefetch_order()

    #
    def get_ifmap_prefetch_order(self):
        """
        Method to get the order in which the ifmap addresses are prefetched.
        """
        assert self.params_set_flag, 'Parameters are not set'
        assert not self.operands_released_flag, \
               'The operand matrices of this layer have been released'

        if self.config.sparsity_support and self.config.sparsity_optimized_mapping:
            return self.get_ifmap_prefetch_order_row_sparsity()

        folds = (self.ifmap_op_mat[:, fr * self.arr_row: (fr + 1) * self.arr_row]
                 for fr in range(self.row_fold))

        # If there is under utilization, null requests fill the rest of the array rows
        return prefetch_order(folds, self.arr_row, diagonal=True)

    #
    def get_ifmap_prefetch_order_row_sparsity(self):
        """
        Method to get the order in which the ifmap addresses are prefetched with row-wise sparsity.
        A fold uses twice as many columns as the array has rows. Each block of columns is used in
        block size / 2 cycles, and the next block starts after them (see skew_matrix_row_sparsity).
        """
        cols_per_fold = 2 * self.arr_row
        block_size = self.config.sparsity_block_size
        num_uses = block_size // 2
        parts, cycles, first_cycle = [], [], 0
        for first_col in range(0, self.Sr, cols_per_fold):
            part = self.ifmap_op_mat_original[:, first_col: first_col + cols_per_fold]
            # If there is under utilization, null requests fill the rest of the array rows
            num_cols = self.arr_row * math.ceil(part.shape[1] / self.arr_row)
            part = np.pad(part, ((0, 0), (0, num_cols - part.shape[1])), constant_values=-1)

            cols = np.broadcast_to(np.arange(num_cols), part.shape).ravel()
            rows = np.repeat(np.arange(part.shape[0]), num_cols)
            first_use = first_cycle + rows + cols // block_size * num_uses
            order = np.lexsort((cols, first_use))
            parts.append(part.ravel()[order])
            cycles.append(first_use[order])
            first_cycle = int(cycles[-1][-1]) + num_uses

        return shared_use_order(np.concatenate(parts), np.concatenate(cycles), num_uses,
                                passes=self.col_fold)

    #
    def get_filter_prefetch_order(self):
        """
        Method to get the order in which the filter addresses are prefetched.
        """
        assert self.params_set_flag, 'Parameters are not set'
        assert not self.operands_released_flag, \
               'The operand matrices of this layer have been released'

        folds = (self.filter_op_mat[fr * self.arr_row: (fr + 1) * self.arr_row,
                                    fc * self.arr_col: (fc + 1) * self.arr_col]
                 for fc in range(self.col_fold) for fr in range(self.row_fold_demand_matrices))

        # Note: ISSUE #15: no skewing happens in the Filter for WS so this issue does not apply.
        # The rows of a fold are used in reverse order (see describe_filter_demand)
        return prefetch_order(folds, self.arr_col, diagonal=False, flip=True)

    #
    def create_demand_matrices(self):
        """
        Method to create ifmap, filter and ofmap demand matrices from the operand matrices. They
        contain several folds of ifmap, filter and ofmap demands. The folding happens because
        operand matrices are generally larger than systolic array dimensions.
        """
        # NCBS: check this once, create new assert for row_stationary, if...else
        assert self.params_set_flag, 'Parameters are not set'

        self.create_ifmap_demand_mat()
        self.create_filter_demand_mat()
        self.create_ofmap_demand_mat()   

        # assert self.ifmap_demand_matrix.shape[0] == self.filter_demand_matrix.shape[0], \
        #        'IFMAP and Filter demands out of sync'
        # assert self.ofmap_demand_matrix.shape[0] == self.filter_demand_matrix.shape[0], \
        #        'OFMAP and Filter demands out of sync'
        if not self.config.sparsity_optimized_mapping:
            assert self.ifmap_demand_matrix.shape[1] == self.arr_row, 'IFMAP demands exceed the rows'
        assert self.filter_demand_matrix.shape[1] == self.arr_col,'Filter demands exceed the cols'
        assert self.ofmap_demand_matrix.shape[1] == self.arr_col, 'OFMAP demands exceed the cols'

        self.demand_mat_ready_flag = True

    #
    def get_ifmap_demand_folds(self):
        """
        Method to get the ifmap demand of each fold.
        """
        assert self.params_set_flag, 'Parameters are not set'

        if self.ifmap_demand_folds is None:
            self.ifmap_demand_folds = self.describe_ifmap_demand()
        return self.ifmap_demand_folds

    #
    def create_ifmap_demand_mat(self):
        """
        Method to create ifmap demand matrix.
        """
        self.ifmap_demand_matrix = concatenate_folds(self.get_ifmap_demand_folds())

    #
    def describe_ifmap_demand(self):
        """
        Method to describe the ifmap demand of each fold.
        """
        self.ifmap_reads = 0
        requests = {}       # of each row fold: they are the same in every column fold
        folds = fold_list()
        for fc in range(self.col_fold):
            # for fr in range(self.row_fold):
            for fr in range(self.row_fold_demand_matrices):
                if self.config.sparsity_support and self.config.sparsity_optimized_mapping:
                    col_start_id = fr * (self.arr_row * 2) # Since we need 2 tiles
                    col_end_idx = min(col_start_id + (self.arr_row * 2), self.Sr)
                    this_fold_demand = self.ifmap_op_mat_original[:,col_start_id: col_end_idx]
                    null_requests = this_fold_demand.size - count_requests(this_fold_demand)

                    # Need to add custom skew for row-wise sparsity
                    this_fold_demand = skew_matrix_row_sparsity(this_fold_demand, self.arr_row, \
                                                                self.config.sparsity_block_size)
                else:
                    col_start_id = fr * self.arr_row
                    col_end_idx = min(col_start_id + self.arr_row, self.Sr)

                    # Indexing the cols with row start and row end idx are correct
                    # See the comment on ifmap_prefetch generation
                    this_fold_demand = self.ifmap_op_mat[:,col_start_id: col_end_idx]

                    if fr not in requests:
                        requests[fr] = count_requests(this_fold_demand)

                if self.config.sparsity_support:
                    if self.config.sparsity_optimized_mapping:
                        # Every block is read block size / 2 times
                        self.ifmap_reads += this_fold_demand.shape[0] * this_fold_demand.shape[1] \
                                            - null_requests * (self.config.sparsity_block_size // 2)
                    else:
                        # A single block of input is shared among M/N rows, hence a row needs to be
                        # read M/N times (assume absence of any broadcast)
                        self.ifmap_reads += requests[fr] * \
                                            (self.sparsity_ratio_M / self.sparsity_ratio_N)
                else:
                    self.ifmap_reads += requests[fr]

                # The prefix accounts for the cycles for weights to load, the suffix for the
                # cycles for final output to drain out
                # The skew reflects the systolic pipeline fill
                folds.append(demand_fold(this_fold_demand,
                                         width=max(self.arr_row, this_fold_demand.shape[1]),
                                         prefix=self.arr_row, suffix=self.arr_col - 1,
                                         skew=not self.config.sparsity_optimized_mapping))
        return folds

    #
    def get_filter_demand_folds(self):
        """
        Method to get the filter demand of each fold.
        """
        assert self.params_set_flag, 'Parameters are not set'

        if self.filter_demand_folds is None:
            self.filter_demand_folds = self.describe_filter_demand()
        return self.filter_demand_folds

    #
    def create_filter_demand_mat(self):
        """
        Method to create filter demand matrix.
        """
        self.filter_demand_matrix = concatenate_folds(self.get_filter_demand_folds())

    #
    def describe_filter_demand(self):
        """
        Method to describe the filter demand of each fold, and to calculate the mapping
        efficiency and the compute utilization.
        """
        self.filter_reads = 0
        self.mapping_efficiency_per_fold = array('d')
        self.compute_utility_per_fold = array('d')
        self.row_used_fold = array('q')
        self.col_used_fold = array('q')
        folds = fold_list()
        for fc in range(self.col_fold):
            # for fr in range(self.row_fold):
            for fr in range(self.row_fold_demand_matrices):
                row_start_id = fr * self.arr_row
                # row_end_idx = min(row_start_id + self.arr_row, self.Sr)
                row_end_idx = min(row_start_id + self.arr_row, self.filter_op_mat.shape[0])
                row_delta = self.arr_row - (row_end_idx - row_start_id)

                col_start_id = fc * self.arr_col
                col_end_idx = min(col_start_id + self.arr_col, self.Sc)

                this_fold_demand = \
                    self.filter_op_mat[row_start_id:row_end_idx, col_start_id: col_end_idx]
                self.filter_reads += this_fold_demand.shape[0] * this_fold_demand.shape[1]

                # The filters are needed to be filled in reverse order to ensure that
                # top element is pushed in last to maintain alignment with the input elements
                # The suffix is the time for inputs to stream and the partial sums to drain out
                # No skew needed in filters for weight stationary
                fold = demand_fold(this_fold_demand, width=self.arr_col, prefix=row_delta,
                                   suffix=self.arr_row + self.arr_col + self.T - 2, flip=True)
                folds.append(fold)

                # Calculate the mapping efficiency
                row_used = min(self.arr_row, row_end_idx - row_start_id)
                col_used = min(self.arr_col, col_end_idx - col_start_id)
                mac_used = row_used * col_used

                # mapping_eff_this_fold = mac_used / (self.arr_row * self.arr_col)
                # PEs without a filter element: unused, or left empty by sparsity
                sum_sparse = int(np.count_nonzero(fold.rows(0, self.arr_row) == -1))
                mapping_eff_this_fold = \
                    ((self.arr_row * self.arr_col) - sum_sparse) / (self.arr_row * self.arr_col)

                cycles_this_fold = fold.num_rows + fold.width - 1
                compute_cycles_this_fold = mac_used * self.T
                compute_util_this_fold = \
                    compute_cycles_this_fold / (self.arr_row * self.arr_col * cycles_this_fold)

                self.mapping_efficiency_per_fold.append(mapping_eff_this_fold)
                self.compute_utility_per_fold.append(compute_util_this_fold)

                self.row_used_fold.append(row_used)
                self.col_used_fold.append(col_used)
        return folds

    #
    def get_ofmap_demand_folds(self):
        """
        Method to get the ofmap demand of each fold.
        """
        assert self.params_set_flag, 'Parameters are not set'

        if self.ofmap_demand_folds is None:
            self.ofmap_demand_folds = self.describe_ofmap_demand()
        return self.ofmap_demand_folds

    #
    def create_ofmap_demand_mat(self):
        """
        Method to create ofmap demand matrix.
        """
        self.ofmap_demand_matrix = concatenate_folds(self.get_ofmap_demand_folds())

    #
    def describe_ofmap_demand(self):
        """
        Method to describe the ofmap demand of each fold.
        """
        self.ofmap_writes = 0
        folds = fold_list()
        for fc in range(self.col_fold):
            # for fr in range(self.row_fold):
            for fr in range(self.row_fold_demand_matrices):
                col_start_id = fc * self.arr_col
                col_end_idx = min(col_start_id + self.arr_col, self.Sc) # self.Sc

                this_fold_demand = self.ofmap_op_mat[:, col_start_id: col_end_idx]
                self.ofmap_writes += this_fold_demand.shape[0] * this_fold_demand.shape[1]

                # The prefix has the null demands to account for when the operands are streamed in
                # and the OFMAPS are not ready
                # The skew reflects the systolic pipeline fill
                folds.append(demand_fold(this_fold_demand, width=self.arr_col,
                                         prefix=2 * self.arr_row - 1, skew=True))
        return folds

    #
    def demand_folds_ready(self):
        """
        Method to check if the demand of all the operands, and with it the metrics, is known.
        """
        return self.released_flag or \
               (self.ifmap_demand_folds is not None and self.filter_demand_folds is not None \
                and self.ofmap_demand_folds is not None)

    #
    def get_demand_stream(self):
        """
        Method to get the ifmap, filter and ofmap demand as a stream of cycles, without creating
        the demand matrices.
        """
        return demand_stream(self.get_ifmap_demand_folds(), self.get_filter_demand_folds(),
                             self.get_ofmap_demand_folds())

    #
    def release_matrices(self):
        """
        Method to free the matrices and the description of the folds. The metrics stay available.
        Operands that are numpy arrays are freed as well; then the matrices cannot be created
        again.
        """
        self.released_flag = self.demand_folds_ready()
        for name in ('ifmap_prefetch_matrix', 'filter_prefetch_matrix', 'ifmap_demand_matrix',
                     'filter_demand_matrix', 'ofmap_demand_matrix'):
            setattr(self, name, np.zeros((1, 1)))
        self.prefetch_mat_ready_flag = False
        self.demand_mat_ready_flag = False

        self.ifmap_demand_folds = None
        self.filter_demand_folds = None
        self.ofmap_demand_folds = None

        if isinstance(self.ifmap_op_mat, np.ndarray):
            for name in ('ifmap_op_mat', 'filter_op_mat', 'ofmap_op_mat', 'ifmap_op_mat_trans',
                         'ifmap_op_mat_original', 'sparsity_filter_array'):
                setattr(self, name, np.zeros((1, 1)))
            self.ifmap_demand_folds = []
            self.filter_demand_folds = []
            self.ofmap_demand_folds = []
            self.operands_released_flag = True

    #
    def get_ifmap_prefetch_mat(self):
        """
        Method to get ifmap prefetch matrix.
        """
        if not self.prefetch_mat_ready_flag:
            self.create_prefetch_matrices()

        return self.ifmap_prefetch_matrix

    #
    def get_filter_prefetch_mat(self):
        """
        Method to get filter prefetch matrix.
        """
        if not self.prefetch_mat_ready_flag:
            self.create_prefetch_matrices()

        return self.filter_prefetch_matrix

    #
    def get_prefetch_matrices(self):
        """
        Method to get ifmap and filter prefetch matrices.
        """
        if not self.prefetch_mat_ready_flag:
            self.create_prefetch_matrices()

        return self.ifmap_prefetch_matrix, self.filter_prefetch_matrix

    #
    def get_ifmap_demand_mat(self):
        """
        Method to get ifmap demand matrix.
        """
        if not self.demand_mat_ready_flag:
            self.create_demand_matrices()

        return self.ifmap_demand_matrix

    #
    def get_filter_demand_mat(self):
        """
        Method to get filter demand matrix.
        """
        if not self.demand_mat_ready_flag:
            self.create_demand_matrices()

        return self.filter_demand_matrix

    #
    def get_ofmap_demand_mat(self):
        """
        Method to get ofmap demand matrix.
        """
        if not self.demand_mat_ready_flag:
            self.create_demand_matrices()

        return self.ofmap_demand_matrix

    #
    def get_demand_matrices(self):
        """
        Method to get ifmap, filter and ofmap demand matrices.
        """
        if not self.demand_mat_ready_flag:
            self.create_demand_matrices()

        return self.ifmap_demand_matrix, self.filter_demand_matrix, self.ofmap_demand_matrix

    #
    def get_avg_mapping_efficiency(self):
        """
        Method to get average mapping efficincy on the systolic array.
        """
        assert self.demand_folds_ready(), 'Computes not ready yet'

        agg = sum(self.mapping_efficiency_per_fold)
        num = len(self.mapping_efficiency_per_fold)

        avg_mapping_eff = agg / num

        return avg_mapping_eff

    #
    def get_avg_compute_utilization(self):
        """
        Method to get average compute utilization on the systolic array.
        """
        assert self.demand_folds_ready(), 'Computes not ready yet'

        agg = sum(self.compute_utility_per_fold)
        num = len(self.compute_utility_per_fold)

        avg_compute_util = agg / num

        return avg_compute_util

    #
    def get_ifmap_requests(self):
        """
        Method to get the number of ifmap read requests.
        """
        assert self.demand_folds_ready(), 'Computes not ready yet'
        return self.ifmap_reads

    #
    def get_filter_requests(self):
        """
        Method to get the number of filter read requests.
        """
        assert self.demand_folds_ready(), 'Computes not ready yet'
        return self.filter_reads

    #
    def get_ofmap_requests(self):
        """
        Method to get the number of ofmap read requests.
        """
        assert self.demand_folds_ready(), 'Computes not ready yet'
        return self.ofmap_writes

    # get pe action counts (for Accelergy energy estimation)
    def get_pe_action_count(self):
        # Dense-only model: under N:M sparsity the per-fold PE utilization is not
        # tracked (row_used_fold/col_used_fold are not populated for every fold),
        # and the dense formulas would not reflect the skipped MACs anyway.
        # Return zeros so Accelergy estimation does not crash or report
        # misleading PE energy for sparse runs.
        if self.config.sparsity_support or \
                len(self.row_used_fold) < self.col_fold * self.row_fold:
            return 0, 0, 0, 0, 0, 0
        ifmap_write_action_count, ifmap_read_action_count = self.get_ifmap_action_count()
        filter_write_action_count, filter_read_action_count = self.get_filter_action_count()
        ofmap_write_action_count, ofmap_read_action_count = self.get_ofmap_action_count()
        return ifmap_write_action_count, ifmap_read_action_count, filter_write_action_count, filter_read_action_count, ofmap_write_action_count, ofmap_read_action_count

    def get_ifmap_action_count(self):
        ifmap_write_action_count = 0
        ifmap_read_action_count = 0
        for fc in range(self.col_fold):
            for fr in range(self.row_fold):
                row_used = self.row_used_fold[fc * self.row_fold + fr]
                col_used = self.col_used_fold[fc * self.row_fold + fr]
                ifmap_write_prefill_action_count = row_used * col_used * self.T
                ifmap_write_compute_action_count = 0
                ifmap_write_action_count_fold = ifmap_write_prefill_action_count + ifmap_write_compute_action_count
                ifmap_read_prefill_action_count = row_used * (col_used - 1) * self.T
                ifmap_read_compute_action_count = row_used * col_used * self.T
                ifmap_read_action_count_fold = ifmap_read_prefill_action_count + ifmap_read_compute_action_count
                ifmap_write_action_count += ifmap_write_action_count_fold
                ifmap_read_action_count += ifmap_read_action_count_fold
        return ifmap_write_action_count, ifmap_read_action_count

    def get_filter_action_count(self):
        filter_write_action_count = 0
        filter_read_action_count = 0
        for fc in range(self.col_fold):
            for fr in range(self.row_fold):
                row_used = self.row_used_fold[fc * self.row_fold + fr]
                col_used = self.col_used_fold[fc * self.row_fold + fr]
                filter_write_prefill_action_count = (1 + row_used) * row_used *0.5 * col_used
                filter_write_compute_action_count = 0
                filter_write_action_count_fold = filter_write_prefill_action_count + filter_write_compute_action_count
                filter_read_prefill_action_count = (1 + row_used) * row_used *0.5 * col_used - row_used * col_used
                filter_read_compute_action_count = row_used * col_used * self.T
                filter_read_action_count_fold = filter_read_prefill_action_count + filter_read_compute_action_count
                filter_write_action_count += filter_write_action_count_fold
                filter_read_action_count += filter_read_action_count_fold
        return filter_write_action_count, filter_read_action_count

    def get_ofmap_action_count(self):
        ofmap_write_action_count = 0
        ofmap_read_action_count = 0
        for fc in range(self.col_fold):
            for fr in range(self.row_fold):
                row_used = self.row_used_fold[fc * self.row_fold + fr]
                col_used = self.col_used_fold[fc * self.row_fold + fr]
                ofmap_write_compute_action_count = row_used * col_used * self.T
                ofmap_write_postfill_action_count = (self.arr_row - row_used) * col_used * self.T
                ofmap_write_action_count_fold = ofmap_write_compute_action_count + ofmap_write_postfill_action_count
                ofmap_read_compute_action_count = (row_used - 1) * col_used * self.T
                ofmap_read_postfill_action_count = (self.arr_row - row_used) * col_used * self.T
                ofmap_read_action_count_fold = ofmap_read_compute_action_count + ofmap_read_postfill_action_count
                ofmap_write_action_count += ofmap_write_action_count_fold
                ofmap_read_action_count += ofmap_read_action_count_fold
        return ofmap_write_action_count, ofmap_read_action_count


#
def skew_matrix_row_sparsity(input_matrix, arr_row, block_size):
    # Step 1: Ensure the number of columns is arr_row * 2 as we are combining 2 tiles
    num_tiles = 2
    num_cols = input_matrix.shape[1]
    if num_cols < arr_row * num_tiles:
        padding = arr_row * num_tiles - num_cols
        input_matrix = np.pad(input_matrix, ((0, 0), (0, padding)), constant_values=-1)
    
    # Step 2: Split into blocks
    blocks = []
    for row in input_matrix:
        row_blocks = [row[i:i+block_size] for i in range(0, len(row), block_size)]
        blocks.append(row_blocks)

    # Step 3: Add extra copies to match block_size / 2 copies per column
    repeated_blocks = []
    for block_row in blocks:
        new_row = []
        for block in block_row:
            new_row.extend([block] * (block_size // num_tiles))
        repeated_blocks.append(new_row)

    # Step 4: Apply skew to the repeated blocks
    output_matrix = []
    num_block_rows = len(repeated_blocks)
    num_block_cols = (len(repeated_blocks[0][0]) * block_size) // num_tiles

    for i in range(num_block_rows + arr_row - 1):
        row = []
        for j in range(len(repeated_blocks[0])):
            block_row_idx = i - j
            if 0 <= block_row_idx < num_block_rows:
                row.append(repeated_blocks[block_row_idx][j])
            else:
                row.append([-1] * block_size)
        row = np.concatenate(row)
        output_matrix.append(row)
    
    return np.array(output_matrix, dtype=input_matrix.dtype)
