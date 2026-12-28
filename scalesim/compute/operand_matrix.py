"""
This file contains the 'operand_matrix' class responsible for creating the IFMAP, Filter and OFMAP
operand matrices.
"""

import numpy as np
import math

from scalesim.topology_utils import topologies as topoutil
from scalesim.layout_utils import layouts as layoututil
from scalesim.scale_config import scale_config as cfg
from scalesim.compute.demand_stream import address_matrix


class operand_matrix(object):
    """
    Class which creates the IFMAP, filter and OFMAP operand matrices to be used in compute
    simulation.
    """
    #
    def __init__(self):
        """
        __init__ method.
        """
        # Objects from outer container classes
        self.config = cfg()
        self.topoutil = topoutil()
        self.layoututil = layoututil()

        # Layer hyper parameters
        self.layer_id = 0
        self.ifmap_rows, self.ifmap_cols = 1, 1
        self.filter_rows, self.filter_cols = 1, 1
        self.num_input_channels, self.num_filters = 1, 1
        self.num_groups, self.channels_per_group = 1, 1
        self.row_stride, self.col_stride = 1, 1
        self.sparsity_ratio_N, self.sparsity_ratio_M = 1, 1
        self.batch_size = 1

        #  Derived hyper parameters
        self.ofmap_px_per_filt, self.conv_window_size = 1, 1
        self.ofmap_rows, self.ofmap_cols = 1, 1

        # Offsets
        self.ifmap_offset, self.filter_offset, self.ofmap_offset = 0, 10000000, 20000000
        self.matrix_offset_arr = [0, 10000000, 20000000]

        # Address matrices
        self.ifmap_addr_matrix = np.ones((self.ofmap_px_per_filt, self.conv_window_size), dtype=int)
        self.filter_addr_matrix = np.ones((self.conv_window_size, self.num_filters), dtype=int)
        self.ofmap_addr_matrix = np.ones((self.ofmap_px_per_filt, self.num_filters), dtype=int)

        # Sparsity matrices
        self.sparse_filter_array = np.ones((self.conv_window_size, self.num_filters), dtype=int)
        self.ifmap_addr_matrix_original = np.ones((self.ofmap_px_per_filt, self.conv_window_size), dtype=int)

        # Flags
        self.params_set_flag = False
        self.matrices_ready_flag = False

    #
    def set_params(self,
                   config_obj,
                   topoutil_obj,
                   layoututil_obj,
                   layer_id=0,
                   ):
        """
        Method to set the operand matrix parameters for housekeeping.
        """

        self.config = config_obj
        self.topoutil = topoutil_obj
        self.layoututil = layoututil_obj
        self.layer_id = layer_id

        # TODO: Marked for cleanup
        #my_name = 'operand_matrix.set_params(): '
        #err_prefix = 'Error: ' + my_name
        #
        # if (not len(layer_hyper_param_arr) == 7 and not len(layer_hyper_param_arr) == 8
        #        and not len(layer_hyper_param_arr)==9) or (not len(layer_calc_hyper_param_arr)==4)\
        #        or (not len(self.matrix_offset_arr) == 3):
        #    message = err_prefix + 'Invalid arguments. Exiting.'
        #    print(message)
        #    return -1

        self.ifmap_rows, self.ifmap_cols = self.topoutil.get_layer_ifmap_dims(self.layer_id)
        self.filter_rows, self.filter_cols = self.topoutil.get_layer_filter_dims(self.layer_id)
        self.num_input_channels = self.topoutil.get_layer_num_channels(self.layer_id)
        self.num_filters = self.topoutil.get_layer_num_filters(self.layer_id)
        # A depth-wise convolution has one group per channel, any other layer has one group. The
        # operand matrices are those of the first group (see get_group_address_steps)
        self.num_groups = self.topoutil.get_layer_num_groups(self.layer_id)
        self.channels_per_group = self.num_input_channels // self.num_groups
        self.row_stride, self.col_stride = self.topoutil.get_layer_strides(self.layer_id)
        self.sparsity_ratio_N, self.sparsity_ratio_M = \
            self.topoutil.get_layer_sparsity_ratio(self.layer_id)
        # TODO: Marked for cleanup
        #self.row_stride = layer_hyper_param_arr[6]
        #if len(layer_hyper_param_arr) == 8:
        #    self.col_stride = layer_hyper_param_arr[7]

        # TODO: Anand
        # TODO: Next release
        # TODO: Add an option for batching
        self.batch_size = 1

        # TODO: Marked for cleanup
        #if len(layer_hyper_param_arr) == 9:
        #    self.batch_size = layer_hyper_param_arr[8]

        # Assign the calculated hyper parameters
        self.ofmap_rows, self.ofmap_cols = self.topoutil.get_layer_ofmap_dims(self.layer_id)
        self.ofmap_rows = int(self.ofmap_rows)
        self.ofmap_cols = int(self.ofmap_cols)
        self.ofmap_px_per_filt = int(self.ofmap_rows * self.ofmap_cols)
        self.conv_window_size = int(self.topoutil.get_layer_window_size(self.layer_id))

        # Assign the offsets
        self.ifmap_offset, self.filter_offset, self.ofmap_offset \
            = self.config.get_offsets()

        # Address matrices: This is needed to take into account the updated dimensions
        self.release_matrices()
        self.params_set_flag = True

        # TODO: This should be called from top level
        # TODO: Implement get() function for getting the matrix
        # TODO: Marked for cleanup
        # Return 0 if operand matrix generation is successful
        #self.create_operand_matrices()
        #if self.matrices_ready_flag:
        #    return True, self.ifmap_addr_matrix, self.filter_addr_matrix, self.ofmap_addr_matrix
        #else:
        #    message = err_prefix + 'Address Matrices not created. Exiting!'
        #    print(message)
        #    return False, None, None, None

    #
    def release_matrices(self):
        """
        Method to free the operand matrices. Until they are created (again), there are only
        placeholders of the right dimensions, filled with ones, that take no memory.
        """
        one = np.ones((), dtype='>i4')
        self.ifmap_addr_matrix = np.broadcast_to(
            one, (self.ofmap_px_per_filt * self.batch_size, self.conv_window_size))
        self.filter_addr_matrix = np.broadcast_to(one, (self.conv_window_size, self.num_filters))
        self.ofmap_addr_matrix = np.broadcast_to(one, (self.ofmap_px_per_filt, self.num_filters))
        self.ifmap_addr_matrix_original = self.ifmap_addr_matrix
        self.sparse_filter_array = np.broadcast_to(one, self.filter_addr_matrix.shape)
        self.matrices_ready_flag = False

    #
    def get_operands(self):
        """
        Method to get the IFMAP, filter and OFMAP operand matrices for the compute simulation.
        They compute their addresses when these are used, so they take no memory. With sparsity,
        the matrices depend on each other and are created as numpy arrays.
        """
        assert self.params_set_flag, 'Parameters not set yet. Run set_params()'

        if self.config.sparsity_support:
            _, ifmap_op_mat = self.get_ifmap_matrix()
            _, filter_op_mat = self.get_filter_matrix()
            _, ofmap_op_mat = self.get_ofmap_matrix()
            return ifmap_op_mat, filter_op_mat, ofmap_op_mat

        ofmap_px, window = range(self.ofmap_px_per_filt), range(int(self.conv_window_size))
        filters = range(int(self.num_filters))
        # With a stride that does not fit the IFMAP evenly, the last windows reach past its edge
        past_edge = (self.ofmap_rows - 1) * self.row_stride + self.filter_rows > self.ifmap_rows \
            or (self.ofmap_cols - 1) * self.col_stride + self.filter_cols > self.ifmap_cols
        return address_matrix(self.calc_ifmap_elem_addr, ofmap_px, window, has_nulls=past_edge), \
               address_matrix(self.calc_filter_elem_addr, window, filters), \
               address_matrix(self.calc_ofmap_elem_addr, ofmap_px, filters)

    #
    def get_group_address_steps(self):
        """
        Method to get the distance between the IFMAP, filter and OFMAP addresses of a group and
        those of the next one. Apart from that, the operand matrices of all groups are the same.
        """
        return self.channels_per_group, int(self.conv_window_size) * self.num_filters, \
               self.num_filters

    # top level function to create the operand matrices
    def create_operand_matrices(self):
        """
        Method to create IFMAP, Filter and OFMAP operand matrices.
        """
        my_name = 'operand_matrix.create_operand_matrices(): '
        err_prefix = 'Error: ' + my_name

        if not self.params_set_flag:
            message = err_prefix + 'Parameters not set yet. Run set_params(). Exiting'
            print(message)
            return -1

        retcode_1 = self.create_filter_matrix()
        retcode_2 = self.create_ifmap_matrix()
        retcode_3 = self.create_ofmap_matrix()

        retcode = retcode_1 + retcode_2 + retcode_3
        if retcode == 0:
            self.matrices_ready_flag = True

        return retcode

    # creates the ifmap operand
    def create_ifmap_matrix(self):
        """
        Method to create IFMAP operand matrix.
        """
        my_name = 'operand_matrix.create_ifmap_matrix(): '
        err_prefix = 'Error: ' + my_name

        if not self.params_set_flag:
            message = err_prefix + 'Parameters not set yet. Run set_params(). Exiting'
            print(message)
            return -1

        row_indices = np.expand_dims(np.arange(self.batch_size * self.ofmap_px_per_filt), axis=1)
        col_indices = np.expand_dims(np.arange(self.conv_window_size), axis=0)

        self.ifmap_addr_matrix = self.calc_ifmap_elem_addr(row_indices, col_indices)
        self.ifmap_addr_matrix_original = self.ifmap_addr_matrix
  
        if self.config.sparsity_support:
            if self.config.sparsity_optimized_mapping is False:
                sparse_row = self.sparse_filter_array[:, 0].T
                self.ifmap_addr_matrix *= sparse_row
                non_zero_columns = np.any(self.ifmap_addr_matrix != 0, axis=0)
                if self.ifmap_addr_matrix.shape[0] == 1 and self.config.ifmap_offset == 0:
                    non_zero_columns[0] = True # Always keep the first column
                self.ifmap_addr_matrix = self.ifmap_addr_matrix[:, non_zero_columns]
  
        return 0

    # logic to translate ifmap into matrix fed into systolic array MACs
    def calc_ifmap_elem_addr(self, i, j):
        """
        Method to calculate the address of an IFMAP element. The indices are arrays that broadcast
        against each other.
        """
        offset = self.ifmap_offset
        ifmap_rows = self.ifmap_rows
        ifmap_cols = self.ifmap_cols
        filter_col = self.filter_cols
        r_stride = self.row_stride
        c_stride = self.col_stride
        Ew = self.ofmap_cols
        channel = self.num_input_channels

        ofmap_row, ofmap_col = np.divmod(i, Ew)
        i_row, i_col = ofmap_row * r_stride, ofmap_col * c_stride
        window_addr = (i_row * ifmap_cols + i_col) * channel

        c_row, k = np.divmod(j, filter_col * self.channels_per_group)
        c_col, c_ch = np.divmod(k, self.channels_per_group)

        valid_indices = np.logical_and(c_row + i_row < ifmap_rows, c_col + i_col < ifmap_cols)
        internal_address = (c_row * ifmap_cols + c_col) * channel + c_ch

        return np.where(valid_indices, internal_address + window_addr + offset, -1)

    # creates the ofmap operand
    def create_ofmap_matrix(self):
        """
        Method to create OFMAP operand matrix.
        """
        my_name = 'operand_matrix.create_ofmap_matrix(): '
        err_prefix = 'Error: ' + my_name
        if not self.params_set_flag:
            message = err_prefix + 'Parameters not set yet. Run set_params(). Exiting'
            print(message)
            return -1

        row_indices = np.expand_dims(np.arange(self.ofmap_px_per_filt), axis=1)
        # if self.config.sparsity_support:
        #     _, col_indices = np.unique(np.array(self.filter_addr_matrix[0]), return_inverse=True)
        # else:
        col_indices = np.arange(self.num_filters)

        self.ofmap_addr_matrix = self.calc_ofmap_elem_addr(row_indices, col_indices)

        return 0

    # logic to translate ofmap into matrix resulting systolic array MACs
    def calc_ofmap_elem_addr(self, i, j):
        """
        Method to calculate the address of an OFMAP element.
        """
        offset = self.ofmap_offset
        num_filt = self.num_filters * self.num_groups
        internal_address = num_filt * i + j
        ofmap_px_addr = internal_address + offset
        return ofmap_px_addr

    # creates the filter operand
    def create_filter_matrix(self):
        """
        Method to create filter operand matrix.
        """
        my_name = 'operand_matrix.create_filter_matrix(): '
        err_prefix = 'Error: ' + my_name
        if not self.params_set_flag:
            message = err_prefix + 'Parameters not set yet. Run set_params(). Exiting'
            print(message)
            return -1

        row_indices = np.expand_dims(np.arange(self.conv_window_size), axis=1)
        col_indices = np.arange(self.num_filters)

        self.filter_addr_matrix = self.calc_filter_elem_addr(row_indices, col_indices)

        if self.config.sparsity_support is True:
            if self.config.sparsity_optimized_mapping is False:
                pattern = np.concatenate([np.ones(self.sparsity_ratio_N, dtype=int),
                                        np.zeros(self.sparsity_ratio_M - self.sparsity_ratio_N,
                                                dtype=int)])
                num_repeats = (self.filter_addr_matrix.shape[0] + \
                            self.sparsity_ratio_M - 1) // self.sparsity_ratio_M
                column_values = np.tile(pattern, num_repeats)[:self.filter_addr_matrix.shape[0]]
                self.sparse_filter_array = \
                    np.tile(column_values[:, np.newaxis], (1, self.filter_addr_matrix.shape[1]))

            else:
                ratio_M = self.config.sparsity_block_size
                num_repeats = (self.filter_addr_matrix.shape[0] + ratio_M - 1) // ratio_M
                columns = []
                np.random.seed(self.config.sparsity_rand_seed)
                for col_idx in range(self.filter_addr_matrix.shape[1]):
                    ratio_N = np.random.randint(1, ratio_M // 2 + 1)
                    pattern = np.concatenate([np.ones(ratio_N, dtype=int), 
                                            np.zeros(ratio_M - ratio_N, dtype=int)])
                    column_values = np.tile(pattern, num_repeats)[:self.filter_addr_matrix.shape[0]]
                    columns.append(column_values)
                self.sparse_filter_array = np.column_stack(columns)

            self.filter_addr_matrix = np.multiply(self.filter_addr_matrix, self.sparse_filter_array)

            if self.config.sparsity_optimized_mapping is False:
                sparse_filter_matrix = []
                for col_num in range(self.filter_addr_matrix.shape[1]):
                    col_data = self.filter_addr_matrix[:, col_num]
                    condensed_col = []

                    for i in range(0, self.filter_addr_matrix.shape[0], self.sparsity_ratio_M):
                        block = col_data[i : i+self.sparsity_ratio_M]
                        block_nonzero = block[block != 0]

                        if len(block_nonzero) < self.sparsity_ratio_N:
                            padding_num = self.sparsity_ratio_N - len(block_nonzero)
                            block_nonzero = np.pad(block_nonzero, (0, padding_num), constant_values=0)
                        elif len(block_nonzero) > self.sparsity_ratio_N:
                            assert len(block_nonzero) <= self.sparsity_ratio_N, (
                                f"Excess non-zero entries ({len(block_nonzero)}) with sparsity ratio "
                                f"set to {self.sparsity_ratio_N}:{self.sparsity_ratio_M}"
                                )

                        condensed_col.extend(block_nonzero)

                    sparse_filter_matrix.append(condensed_col)

                sparse_filter_matrix = np.array(sparse_filter_matrix).T
                
                while sparse_filter_matrix.shape[0] > 0 and np.all(sparse_filter_matrix[-1] == 0):
                    sparse_filter_matrix = sparse_filter_matrix[:-1]
                self.filter_addr_matrix = sparse_filter_matrix
            else:
                remainder = self.filter_addr_matrix.shape[0] % (2 * self.config.sparsity_block_size)

                if remainder != 0:
                    padding_rows = (2 * self.config.sparsity_block_size) - remainder
                    self.filter_addr_matrix = np.vstack([
                        self.filter_addr_matrix,
                        np.zeros((padding_rows, self.filter_addr_matrix.shape[1]), dtype=int)
                    ])

                sparse_filter_matrix = np.zeros((self.filter_addr_matrix.shape[0] // 2, self.filter_addr_matrix.shape[1]), dtype=int)

                for col in range(self.filter_addr_matrix.shape[1]):
                    compressed_col = []  # To store the compressed column values
                    for start_row in range(0, self.filter_addr_matrix.shape[0], self.config.sparsity_block_size * 2):
                        block1 = self.filter_addr_matrix[start_row : start_row + self.config.sparsity_block_size, col]
                        padded_block1 = np.zeros(self.config.sparsity_block_size // 2, dtype=int)
                        non_zero_block1 = block1[block1 != 0]
                        padded_block1[:min(len(non_zero_block1), self.config.sparsity_block_size // 2)] = non_zero_block1[: self.config.sparsity_block_size // 2]

                        block2 = self.filter_addr_matrix[start_row + self.config.sparsity_block_size : start_row + self.config.sparsity_block_size * 2, col]
                        padded_block2 = np.zeros(self.config.sparsity_block_size // 2, dtype=int)
                        non_zero_block2 = block2[block2 != 0]
                        padded_block2[:min(len(non_zero_block2), self.config.sparsity_block_size // 2)] = non_zero_block2[: self.config.sparsity_block_size // 2]

                        combined_block = np.concatenate([padded_block1, padded_block2])

                        compressed_col.extend(combined_block)

                    # Update the column in the compressed matrix
                    sparse_filter_matrix[:len(compressed_col), col] = compressed_col

                # Replace the original matrix with the compressed matrix
                self.filter_addr_matrix = sparse_filter_matrix

                first_element = self.filter_addr_matrix[0][0]
                self.filter_addr_matrix[:][self.filter_addr_matrix[:] == 0] = -1
                if self.config.filter_offset == 0 and first_element == 0:
                    self.filter_addr_matrix[0][0] = 0

        return 0

    # logic to translate filter into matrix fed into systolic array MACs
    def calc_filter_elem_addr(self, i, j):
        """
        Method to calculate the address of a filter element.
        """
        offset = self.filter_offset
        filter_row = self.filter_rows
        filter_col = self.filter_cols
        channel = self.channels_per_group
        internal_address = j * filter_row * filter_col * channel + i
        filter_px_addr = internal_address + offset
        return filter_px_addr

    # function to get a part or the full ifmap operand
    def get_ifmap_matrix_part(self, start_row=0, num_rows=-1, start_col=0,
                              num_cols=-1):
        """
        Method to get a part or full IFMAP operand matrix if no error. If error, return the error
        code.
        """
        if num_rows == -1:
            num_rows = self.ofmap_px_per_filt
        if num_cols == -1:
            num_cols = self.conv_window_size
        my_name = 'operand_matrix.get_ifmap_matrix_part(): '
        err_prefix = 'Error: ' + my_name
        if not self.matrices_ready_flag:
            if self.params_set_flag:
                self.create_operand_matrices()
            else:
                message = err_prefix + ": Parameters not set yet. Run set_params(). Exiting!"
                print(message)
                return -1, np.zeros((1, 1))
        if (start_row + num_rows) > self.ofmap_px_per_filt or \
           (start_col + num_cols) > self.conv_window_size:
            message = err_prefix + ": Illegal arguments. Exiting!"
            print(message)
            return -2, np.zeros((1, 1))

        # Anand: ISSUE #3. Patch
        #end_row = start_row + num_rows + 1
        #end_col = start_col + num_cols + 1
        #ret_mat = self.ifmap_addr_matrix[start_row: end_row][start_col: end_col]
        end_row = start_row + num_rows
        end_col = start_col + num_cols
        ret_mat = self.ifmap_addr_matrix[start_row: end_row, start_col: end_col]
        return 0, ret_mat

    #
    def get_ifmap_matrix(self):
        """
        Method to get IFMAP operand matrix.
        """
        return self.get_ifmap_matrix_part()

    def get_ifmap_prefetch_matrix_custom_layout(self):
        """
            Default ifmap layout:
            for x in X:
              for y in Y:
                for c in C:
            "X->Y->C"
            Under which, the address should be calculated as

            ifmap_px_addr = internal_address + offset

            It returns the lines of the on-chip memory, one in each row of the matrix. A line has
            the words of one tile of x_t * y_t * c_t. Places without data have the address -1.
        """
        #                          X, Y, C
        #ifmap_intraline_factor = [2, 2, 16] # A given fixed dimension order
        # The orders have the place of X, Y and C in the nested loops, from the outermost loop to
        # the innermost one:
        #ifmap_intraline_order  = [0, 1, 2] # "X->Y->C"
        #ifmap_interline_order  = [1+3, 2+3, 0+3] # "C->X->Y"
        ifmap_intraline_factor = self.layoututil.get_layer_ifmap_intraline_factor(self.layer_id)
        ifmap_intraline_order = self.layoututil.get_layer_ifmap_intraline_order(self.layer_id)
        ifmap_interline_order = self.layoututil.get_layer_ifmap_interline_order(self.layer_id)
        
        # Sanity Checking
        num_words, line_size = np.prod(ifmap_intraline_factor), int(self.config.get_ifmap_sram_bandwidth())
        if min(ifmap_intraline_factor) < 1:
            raise ValueError(f"layer {self.layer_id}: the IFMAP intraline factors {ifmap_intraline_factor} must be 1 or more")
        if num_words > line_size:
            raise ValueError(f"layer {self.layer_id}: the product of the IFMAP intraline factors is {num_words},"
                             f" but a line has only {line_size} words (IfmapSRAMBankBandwidth)")

        ifmap_overall_data = np.arange(self.ifmap_rows * self.ifmap_cols * self.num_input_channels) + self.ifmap_offset
        
        # Reshape each dimension of ifmap to be a different index.
        ifmap_overall_data = ifmap_overall_data.reshape(self.ifmap_rows, self.ifmap_cols, self.num_input_channels)
        num_x_t = math.ceil(self.ifmap_rows / ifmap_intraline_factor[0])
        padding_x = num_x_t * ifmap_intraline_factor[0] - self.ifmap_rows
        num_y_t = math.ceil(self.ifmap_cols / ifmap_intraline_factor[1])
        padding_y = num_y_t * ifmap_intraline_factor[1] - self.ifmap_cols
        num_c_t = math.ceil(self.num_input_channels / ifmap_intraline_factor[2])
        padding_c = num_c_t * ifmap_intraline_factor[2] - self.num_input_channels
        x_t = ifmap_intraline_factor[0]
        y_t = ifmap_intraline_factor[1]
        c_t = ifmap_intraline_factor[2]

        ifmap_overall_data_pad = np.pad(ifmap_overall_data, [(0, padding_x), (0, padding_y), (0, padding_c)], 'constant', constant_values=-1)
        # Note that: padded -1 is a place in the line without data. It is not read from the DRAM.
        
        # Factorize each dimension of ifmap to be interline (row) and intraline (col).
        assert ifmap_overall_data_pad.shape[0] % ifmap_intraline_factor[0] == 0, (f"dimension X must be full divisible by"
             f" intraline factorization; post-padding X:{ifmap_overall_data_pad.shape[0]}, factor:{ifmap_intraline_factor[0]}")
        assert ifmap_overall_data_pad.shape[1] % ifmap_intraline_factor[1] == 0, (f"dimension Y must be full divisible by"
             f" intraline factorization; post-padding Y:{ifmap_overall_data_pad.shape[1]} factor:{ifmap_intraline_factor[1]}")
        assert ifmap_overall_data_pad.shape[2] % ifmap_intraline_factor[2] == 0, (f"dimension C must be full divisible by" 
             f" intraline factorization; post-padding C:{ifmap_overall_data_pad.shape[2]}, factor:{ifmap_intraline_factor[2]}")
        
        """
            x_t = ifmap_intraline_factor[1]
            y_t = ifmap_intraline_factor[2]
            c_t = ifmap_intraline_factor[3]
            
            for x_1 in range(X, x_t):
              for x_2 in range(x_t):
                for y_1 in range(Y, y1):
                  for y_2 in range(y1):
                    for c_1 in range(C, c_t):
                      for c_2 in range(c_t):
                        # Address specification.
                        # x = x_2 + x_1 * x_t
                        # y = y_2 + y_1 * y_t
                        # c = c_2 + c_1 * c1
        """
        ifmap_overall_data_pad = ifmap_overall_data_pad.reshape(num_x_t, x_t, num_y_t, y_t, num_c_t, c_t)
        
        # Transpose two separate interline dimension order and intraline dimension order.
        ifmap_overall_data_pad = np.transpose(ifmap_overall_data_pad, (0,2,4,1,3,5))

        # Transpose data layout to force a specific order.
        ifmap_overall_data_pad = np.transpose(ifmap_overall_data_pad,
            self._get_layout_axes(ifmap_intraline_order, ifmap_interline_order))

        return ifmap_overall_data_pad.reshape(-1, x_t * y_t * c_t)

    #
    @staticmethod
    def _get_layout_axes(intraline_order, interline_order):
        """
        Method to get the axes of a layout from the outermost loop to the innermost one. The axes
        0 to n - 1 are the tiles in each of the n dimensions, and the axes n to 2n - 1 the words in
        a tile. The orders have the place of each dimension in the loops: 0 to n - 1 in a line, and
        n to 2n - 1 for the lines.
        """
        num_dims = len(intraline_order)
        if sorted(intraline_order) != list(range(num_dims)) or \
           sorted(interline_order) != list(range(num_dims, 2 * num_dims)):
            raise ValueError(f"The intraline order {intraline_order} of a layout must have each of "
                             f"the values 0 to {num_dims - 1}, and the interline order "
                             f"{interline_order} each of {num_dims} to {2 * num_dims - 1}")
        return [*np.argsort(interline_order), *(np.argsort(intraline_order) + num_dims)]
        
    # function to get a part or the full filter operand
    def get_filter_matrix_part(self, start_row=0, num_rows=-1, start_col=0,
                               num_cols=-1):
        """
        Method to get a part or full filter operand matrix if no error. If error, return the error
        code.
        """

        if num_rows == -1:
            num_rows = self.conv_window_size
        if num_cols == -1:
            num_cols = self.num_filters

        my_name = 'operand_matrix.get_filter_matrix_part(): '
        err_prefix = 'Error: ' + my_name
        if not self.matrices_ready_flag:
            if self.params_set_flag:
                self.create_operand_matrices()
            else:
                message = err_prefix + ": Parameters not set yet. Run set_params(). Exiting!"
                print(message)
                return -1, np.zeros((1, 1))
        if (start_row + num_rows) > self.conv_window_size or \
           (start_col + num_cols) > self.num_filters:
            message = err_prefix + ": Illegal arguments. Exiting!"
            print(message)
            return -2, np.zeros((1, 1))

        # Anand: ISSUE #3. FIX
        #end_row = start_row + num_rows + 1
        #end_col = start_col + num_cols + 1
        end_row = start_row + num_rows
        end_col = start_col + num_cols

        # Anand: ISSUE #3. FIX
        #ret_mat = self.filter_addr_matrix[start_row: end_row][start_col: end_col]
        # ret_mat = self.filter_addr_matrix[start_row: end_row, start_col: end_col]
        if self.config.sparsity_support is True:
            ret_mat = self.filter_addr_matrix
        else:
            ret_mat = self.filter_addr_matrix[start_row: end_row, start_col: end_col]

        return 0, ret_mat

    #
    def get_filter_matrix(self):
        """
        Method to get filter operand matrix.
        """
        return self.get_filter_matrix_part()


    def get_filter_prefetch_matrix_custom_layout(self):
        """
            Default filter layout:
            for k in K:
              for r in R:
                for s in S:
                  for c in C:
            "K->R->S->C"
            Under which, the address should be calculated as

            internal_address = j * filter_row * filter_col * channel + i
            j:  the kernel index 

            It returns the lines of the on-chip memory, one in each row of the matrix. A line has
            the words of one tile of k_t * c_t * r_t * s_t. Places without data have the address -1.
        """
        #                            K, C, R, S
        # filter_intraline_factor = [4,16, 1, 1] # A given fixed dimension order
        # The orders have the place of K, C, R and S in the nested loops, from the outermost loop to
        # the innermost one:
        # filter_intraline_order  = [3, 2, 1, 0] # "S->R->C->K"
        # filter_interline_order  = [0+4, 1+4, 2+4, 3+4] # "K->C->R->S"
        filter_intraline_factor = self.layoututil.get_layer_filter_intraline_factor(self.layer_id)
        filter_intraline_order  = self.layoututil.get_layer_filter_intraline_order(self.layer_id)
        filter_interline_order  = self.layoututil.get_layer_filter_interline_order(self.layer_id)

        # Sanity Checking
        num_words, line_size = np.prod(filter_intraline_factor), int(self.config.get_filter_sram_bandwidth())
        if min(filter_intraline_factor) < 1:
            raise ValueError(f"layer {self.layer_id}: the filter intraline factors {filter_intraline_factor} must be 1 or more")
        if num_words != line_size:
            raise ValueError(f"layer {self.layer_id}: the product of the filter intraline factors is {num_words},"
                             f" but a line has {line_size} words (FilterSRAMBankBandwidth)")

        # The filters of all groups, and the channels of one filter
        num_filters, num_channels = self.num_filters * self.num_groups, self.channels_per_group
        filter_overall_data = np.arange(self.filter_rows * self.filter_cols * num_channels * num_filters) + self.filter_offset
        if self.config.sparsity_support:
            # The weights that sparsity removes are not stored. Their places in the lines stay empty
            is_stored = np.tile(self.sparse_filter_array.T.ravel(), self.num_groups)
            filter_overall_data[is_stored == 0] = -1
        
        # Reshape each dimension of filter to be a different index. In the addresses, the channel is
        # the innermost dimension (the filter has the order of the window in calc_ifmap_elem_addr()).
        filter_overall_data = filter_overall_data.reshape(num_filters, self.filter_rows, self.filter_cols, num_channels)
        filter_overall_data = np.transpose(filter_overall_data, (0, 3, 1, 2))
        num_k_t = math.ceil(num_filters / filter_intraline_factor[0])
        padding_k = num_k_t * filter_intraline_factor[0] - num_filters
        num_c_t = math.ceil(num_channels / filter_intraline_factor[1])
        padding_c = num_c_t * filter_intraline_factor[1] - num_channels
        num_r_t = math.ceil(self.filter_rows / filter_intraline_factor[2])
        padding_r = num_r_t * filter_intraline_factor[2] - self.filter_rows
        num_s_t = math.ceil(self.filter_cols / filter_intraline_factor[3])
        padding_s = num_s_t * filter_intraline_factor[3] - self.filter_cols
        k_t = filter_intraline_factor[0]
        c_t = filter_intraline_factor[1]
        r_t = filter_intraline_factor[2]
        s_t = filter_intraline_factor[3]

        filter_overall_data_pad = np.pad(filter_overall_data, [(0, padding_k), (0, padding_c), (0, padding_r), (0, padding_s)], 'constant', constant_values=-1)
        # Note that: padded -1 is a place in the line without data. It is not read from the DRAM.
        
        # Factorize each dimension of filter to be interline (row) and intraline (col).
        assert filter_overall_data_pad.shape[0] % filter_intraline_factor[0] == 0, (f"dimension K must be full divisible by"
             f" intraline factorization; post-padding K:{filter_overall_data_pad.shape[0]}, factor:{filter_intraline_factor[0]}")
        assert filter_overall_data_pad.shape[1] % filter_intraline_factor[1] == 0, (f"dimension C must be full divisible by"
             f" intraline factorization; post-padding C:{filter_overall_data_pad.shape[1]} factor:{filter_intraline_factor[1]}")
        assert filter_overall_data_pad.shape[2] % filter_intraline_factor[2] == 0, (f"dimension R must be full divisible by" 
             f" intraline factorization; post-padding R:{filter_overall_data_pad.shape[2]}, factor:{filter_intraline_factor[2]}")
        assert filter_overall_data_pad.shape[3] % filter_intraline_factor[3] == 0, (f"dimension S must be full divisible by" 
             f" intraline factorization; post-padding S:{filter_overall_data_pad.shape[2]}, factor:{filter_intraline_factor[2]}")
        
        """
            k_t = filter_intraline_factor[0]
            c_t = filter_intraline_factor[1]
            r_t = filter_intraline_factor[2]
            s_t = filter_intraline_factor[3]

            for k_1 in range(K, k_t):
              for k_2 in range(k_t):
                for c_1 in range(C, c_t):
                  for c_2 in range(c_t):
                    for r_1 in range(R, r_t):
                      for r_2 in range(r_t):
                        for s_1 in range(S, s_t):
                          for s_2 in range(s_t):
                            # Address specification.
                            # k = k_2 + k_1 * k_t
                            # c = c_2 + c_1 * c_t
                            # r = r_2 + r_1 * r1
                            # s = s_2 + s_1 * s1
        """
        filter_overall_data_pad = filter_overall_data_pad.reshape(num_k_t, k_t, num_c_t, c_t, num_r_t, r_t, num_s_t, s_t)
        
        # Transpose two separate interline dimension order and intraline dimension order.
        filter_overall_data_pad = np.transpose(filter_overall_data_pad, (0,2,4,6,1,3,5,7))

        # Transpose data layout to force a specific order.
        filter_overall_data_pad = np.transpose(filter_overall_data_pad,
            self._get_layout_axes(filter_intraline_order, filter_interline_order))

        print(f"finalized filter.shape = {filter_overall_data_pad.shape}")
        return filter_overall_data_pad.reshape(-1, k_t * c_t * r_t * s_t)
    
    # function to get a part or the full ofmap operand
    def get_ofmap_matrix_part(self, start_row=0, num_rows=-1, start_col=0,
                               num_cols=-1):
        """
        Method to get a part or full OFMAP operand matrix if no error. If error, return the error
        code.
        """

        # Since we cannot pass self as an argument in the member functions
        # This is an alternate way of making the matrix dimensions as defaults
        if num_rows == -1:
            num_rows = self.ofmap_px_per_filt
        if num_cols == -1:
            num_cols = self.num_filters
        my_name = 'operand_matrix.get_ofmap_matrix_part(): '
        err_prefix = 'Error: ' + my_name
        if not self.matrices_ready_flag:
            if self.params_set_flag:
                self.create_operand_matrices()
            else:
                message = err_prefix + ": Parameters not set yet. Run set_params(). Exiting!"
                print(message)
                return -1, np.zeros((1, 1))
        if (start_row + num_rows) > self.ofmap_px_per_filt or \
           (start_col + num_cols) > self.num_filters:
            message = err_prefix + ": Illegal arguments. Exiting!"
            print(message)
            return -2, np.zeros((1, 1))

        # Anand: ISSUE #3. Patch
        #end_row = start_row + num_rows + 1
        #end_col = start_col + num_cols + 1
        #ret_mat = self.filter_addr_matrix[start_row: end_row][start_col: end_col]
        end_row = start_row + num_rows
        end_col = start_col + num_cols
        # Anand: ISSUE #7. Patch
        #ret_mat = self.filter_addr_matrix[start_row: end_row, start_col: end_col]
        if self.config.sparsity_support is True:
            ret_mat =self.ofmap_addr_matrix
        else:
            ret_mat = self.ofmap_addr_matrix[start_row: end_row, start_col: end_col]

        return 0, ret_mat

    #
    def get_ofmap_matrix(self):
        """
        Method to get OFMAP operand matrix.
        """
        return self.get_ofmap_matrix_part()

    #
    def get_all_operand_matrix(self):
        """
        Method to get IFMAP, Filter and OFMAP operand matrices.
        """
        if not self.matrices_ready_flag:
            me = 'operand_matrix.' + 'get_all_operand_matrix()'
            message = 'ERROR:' + me + ': Matrices not ready or matrix gen failed'
            print(message)
            return

        return self.ifmap_addr_matrix, \
               self.filter_addr_matrix, \
               self.ofmap_addr_matrix


if __name__ == '__main__':
    # opmat = operand_matrix()
    tutil = topoutil()
    layout = layoututil()
    lid = 3
    topology_file = "../../topologies/conv_nets/test.csv"
    layout_file = "../../layouts/conv_nets/test.csv"
    tutil.load_arrays(topofile=topology_file)
    layout.load_arrays(layoutfile=layout_file)
    for i in range(tutil.get_num_layers()):
        layer_param_arr = tutil.get_layer_params(layer_id=i)
        ofmap_dims = tutil.get_layer_ofmap_dims(layer_id=i)
        ofmap_px_filt = tutil.get_layer_num_ofmap_px(layer_id=i) / tutil.get_layer_num_filters(layer_id=i)
        conv_window_size = tutil.get_layer_window_size(layer_id=i)

        layer_calc_hyper_param_arr = [ofmap_dims[0], ofmap_dims[1], ofmap_px_filt, conv_window_size]
        config_arr = [512, 512, 256, 8, 8]
        #[matrix_set, ifmap_addr_matrix, filter_addr_matrix, ofmap_addr_matrix] \
        #    = opmat.set_params(layer_hyper_param_arr=layer_param_arr[1:],
        #                       layer_calc_hyper_param_arr=layer_calc_hyper_param_arr,
        #                       offset_list=[0, 1000000, 2000000])

        ifmap_intraline_factor = layout.get_layer_ifmap_intraline_factor(layer_id=i)
        ifmap_intraline_order = layout.get_layer_ifmap_intraline_order(layer_id=i)
        ifmap_interline_order = layout.get_layer_ifmap_interline_order(layer_id=i)

        filter_intraline_factor = layout.get_layer_filter_intraline_factor(layer_id=i)
        filter_intraline_order = layout.get_layer_filter_intraline_order(layer_id=i)
        filter_interline_order = layout.get_layer_filter_interline_order(layer_id=i)

        print(f"ifmap_intraline_factor={ifmap_intraline_factor}")
        print(f"ifmap_intraline_order={ifmap_intraline_order}")
        print(f"ifmap_interline_order={ifmap_interline_order}")
        print(f"filter_intraline_factor={filter_intraline_factor}")
        print(f"filter_intraline_order={filter_intraline_order}")
        print(f"filter_interline_order={filter_interline_order}")
