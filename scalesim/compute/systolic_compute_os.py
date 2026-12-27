"""
This module implements the 'systolic_compute_is' class, which simulates a systolic array with Output
Stationary (OS) dataflow. It handles operand prefetching, demand matrix creation, and performance
metrics such as mapping efficiency and compute utilization. It also tracks read and write requests
for IFMAP, Filter, and OFMAP operations.
"""

from array import array
import math
import numpy as np
from scalesim.scale_config import scale_config as cfg
from scalesim.compute.demand_stream import (concatenate_folds, count_requests, demand_fold,
                                            demand_stream, fold_list, prefetch_order)


class systolic_compute_os:
    """
    Class that computes the output using Output Stationary dataflow.
    """
    #
    def __init__(self):
        """
        __init__ method.
        """
        # Params set by user
        self.config = cfg()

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

        # Generated metrics
        self.ifmap_reads = 0
        self.filter_reads = 0
        self.ofmap_writes = 0

        self.mapping_efficiency_per_fold = array('d')
        self.compute_utility_per_fold = array('d')

        # Used PE array (for Accelergy action counts)
        self.row_used_fold = array('q')
        self.col_used_fold = array('q')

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

    #
    def set_params(self,
                   config_obj=cfg(),
                   ifmap_op_mat = np.zeros((1,1)),
                   ofmap_op_mat = np.zeros((1,1)),
                   filter_op_mat = np.zeros((1,1))
                ):
        """
        Method to set the output stationary run parameters for housekeeping.
        """

        self.config = config_obj
        self.ifmap_op_mat = ifmap_op_mat
        self.filter_op_mat = filter_op_mat
        self.ofmap_op_mat = ofmap_op_mat

        ifmap_col = self.ifmap_op_mat.shape[1]
        filter_row= self.filter_op_mat.shape[0]

        assert ifmap_col == filter_row, "Dimension mismatch between operands"
        self.ifmap_op_mat_trans = np.transpose(self.ifmap_op_mat)

        self.Sr = self.ifmap_op_mat.shape[0]
        self.Sc = self.filter_op_mat.shape[1]
        self.T = self.ifmap_op_mat.shape[1]

        self.arr_row, self.arr_col = self.config.get_array_dims()

        self.row_fold = math.ceil(self.Sr / self.arr_row)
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

        # The usage of row idx in cols is correct as this is the transposed matrix
        # Thus, Sr is along the cols and T is along the rows of this matrix
        # This is how the traces will be generated as well
        folds = (self.ifmap_op_mat_trans[:, fr * self.arr_row: (fr + 1) * self.arr_row]
                 for fr in range(self.row_fold))

        # If there is under utilization, null requests fill the rest of the array rows
        return prefetch_order(folds, self.arr_row, diagonal=True)

    #
    def get_filter_prefetch_order(self):
        """
        Method to get the order in which the filter addresses are prefetched.
        """
        assert self.params_set_flag, 'Parameters are not set'
        assert not self.operands_released_flag, \
               'The operand matrices of this layer have been released'

        folds = (self.filter_op_mat[:, fc * self.arr_col: (fc + 1) * self.arr_col]
                 for fc in range(self.col_fold))

        # All the row folds use the same part of the filter, one after the other
        return prefetch_order(folds, self.arr_col, diagonal=True, repeats=self.row_fold)

    #
    def create_demand_matrices(self):
        """
        Method to create ifmap, filter and ofmap demand matrices from the operand matrices. They
        contain several folds of ifmap, filter and ofmap demands. The folding happens because
        operand matrices are generally larger than systolic array dimensions.
        """
        assert self.params_set_flag, 'Parameters are not set'

        self.create_ifmap_demand_mat()
        self.create_filter_demand_mat()
        self.create_ofmap_demand_mat()

        assert self.ifmap_demand_matrix.shape[0] == self.filter_demand_matrix.shape[0], \
               'IFMAP and Filter demands out of sync'
        assert self.ofmap_demand_matrix.shape[0] == self.filter_demand_matrix.shape[0], \
               'OFMAP and Filter demands out of sync'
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
            for fr in range(self.row_fold):
                row_start_id = fr * self.arr_row
                row_end_idx = min(row_start_id + self.arr_row, self.Sr)

                # Indexing the cols with row start and row end idx are correct
                # See the comment on ifmap_prefetch generation
                this_fold_demand = self.ifmap_op_mat_trans[:,row_start_id: row_end_idx]
                if fr not in requests:
                    requests[fr] = count_requests(this_fold_demand)
                self.ifmap_reads += requests[fr]

                # In this computation scheme we are allowing the generated outputs to drain out
                # before starting the next fold. The suffix accounts for that extra time by adding
                # null requests
                # The skew reflects the systolic pipeline fill
                folds.append(demand_fold(this_fold_demand, width=self.arr_row,
                                         suffix=self.arr_col - 1, skew=True))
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
        Method to describe the filter demand of each fold.
        """
        self.filter_reads = 0
        folds = fold_list()
        for fc in range(self.col_fold):
            for fr in range(self.row_fold):
                col_start_id = fc * self.arr_col
                col_end_idx = min(col_start_id + self.arr_col, self.Sc)

                this_fold_demand = self.filter_op_mat[:, col_start_id: col_end_idx]
                self.filter_reads += this_fold_demand.shape[0] * this_fold_demand.shape[1]

                # In this computation scheme we are allowing the generated outputs to drain out
                # before starting the next fold. The suffix accounts for that extra time by adding
                # null requests
                # The skew reflects the systolic pipeline fill
                folds.append(demand_fold(this_fold_demand, width=self.arr_col,
                                         suffix=self.arr_row - 1, skew=True))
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
        Method to describe the ofmap demand of each fold, and to calculate the mapping
        efficiency and the compute utilization.
        """
        self.ofmap_writes = 0
        self.mapping_efficiency_per_fold = array('d')
        self.compute_utility_per_fold = array('d')
        self.row_used_fold = array('q')
        self.col_used_fold = array('q')
        folds = fold_list()
        for fc in range(self.col_fold):
            for fr in range(self.row_fold):
                row_start_id = fr * self.arr_row
                row_end_idx = min(row_start_id + self.arr_row, self.Sr)
                row_delta = self.arr_row - (row_end_idx - row_start_id)

                col_start_id = fc * self.arr_col
                col_end_idx = min(col_start_id + self.arr_col, self.Sc)

                this_fold_demand = \
                    self.ofmap_op_mat[row_start_id: row_end_idx, col_start_id: col_end_idx]
                self.ofmap_writes += this_fold_demand.shape[0] * this_fold_demand.shape[1]

                # The prefix has the null demands to account for when the operands are streamed in
                # and the OFMAPS are not ready, and then the array rows that are not used
                # Reflect along the rows
                # This is a characteristic of the fact that the outputs are streamed out from the
                # bottom edge.
                # If the outputs are streamed out from the top edge instead, then this step is not
                # needed.
                folds.append(demand_fold(this_fold_demand, width=self.arr_col,
                                         prefix=self.T - 1 + row_delta, skew=True, flip=True))

                # Calculate the mapping efficiency
                row_used = min(self.arr_row, row_end_idx - row_start_id)
                col_used = min(self.arr_col, col_end_idx - col_start_id)
                mac_used = row_used * col_used
                mapping_eff_this_fold = mac_used / (self.arr_row * self.arr_col)

                cycles_this_fold = (self.T - 1 + self.arr_row) + self.arr_col - 1
                compute_cycles_this_fold = mac_used * self.T
                compute_util_this_fold = \
                    compute_cycles_this_fold / (self.arr_row * self.arr_col * cycles_this_fold)

                self.mapping_efficiency_per_fold.append(mapping_eff_this_fold)
                self.compute_utility_per_fold.append(compute_util_this_fold)

                self.row_used_fold.append(row_used)
                self.col_used_fold.append(col_used)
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
            for name in ('ifmap_op_mat', 'filter_op_mat', 'ofmap_op_mat', 'ifmap_op_mat_trans'):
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
        Method to get ifmap read requests.
        """
        assert self.demand_folds_ready(), 'Computes not ready yet'
        return self.ifmap_reads

    #
    def get_filter_requests(self):
        """
        Method to get filter read requests.
        """
        assert self.demand_folds_ready(), 'Computes not ready yet'
        return self.filter_reads

    #
    def get_ofmap_requests(self):
        """
        Method to get ofmap write requests.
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
                filter_write_prefill_action_count = row_used * col_used * self.T
                filter_write_compute_action_count = 0
                filter_write_action_count_fold = filter_write_prefill_action_count + filter_write_compute_action_count
                filter_read_prefill_action_count = (row_used - 1) * col_used * self.T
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
                ofmap_write_postfill_action_count = (1 + self.arr_row) * self.arr_row * 0.5 * col_used - (1 + self.arr_row - row_used) * (self.arr_row - row_used) * 0.5 * col_used - row_used * col_used
                ofmap_write_action_count_fold = ofmap_write_compute_action_count + ofmap_write_postfill_action_count
                ofmap_read_compute_action_count = row_used * col_used * (self.T - 1)
                ofmap_read_postfill_action_count = (1 + self.arr_row) * self.arr_row * 0.5 * col_used - (1 + self.arr_row - row_used) * (self.arr_row - row_used) * 0.5 * col_used
                ofmap_read_action_count_fold = ofmap_read_compute_action_count + ofmap_read_postfill_action_count
                ofmap_write_action_count += ofmap_write_action_count_fold
                ofmap_read_action_count += ofmap_read_action_count_fold
        return ofmap_write_action_count, ofmap_read_action_count
