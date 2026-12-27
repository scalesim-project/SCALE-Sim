import math

from scalesim.topology_utils import topologies
from krittika.config.krittika_config import KrittikaConfig
from krittika.static_utilities import StaticUtilities


class PartitionManager:
    def __init__(self):
        self.partition_table_cols = ['LayerID', 'InputParts', 'FilterParts', 'ComputeUnit', 'Dataflow']
        self.partition_table = []
        self.config = KrittikaConfig()
        self.workload = topologies()

        # Flags
        self.params_valid = False
        self.partition_table_valid = False

    #
    def set_params(self,
                   config_obj=KrittikaConfig(),
                   workload_obj=topologies()):
        self.config = config_obj
        self.workload = workload_obj

        self.params_valid = True

    #
    def create_partition_table(self):
        partition_mode = self.config.get_partition_mode()

        if partition_mode == 'IFMAP':
            self.create_opt_ifmap_part_table()
        elif partition_mode == 'FILTER':
            self.create_opt_filter_part_table()
        elif partition_mode == 'CONST_DF':
            self.create_opt_const_df_part_table()
        elif partition_mode == 'AUTO':
            self.create_opt_auto_part_table()

        self.partition_table_valid = True

    #
    def create_opt_auto_part_table(self):
        partitions_list = StaticUtilities.get_factors_as_pairs(self.config.get_num_cores())
        self.fill_partition_table(partitions_list, ['os', 'is', 'ws'])

    #
    def create_opt_const_df_part_table(self):
        partitions_list = StaticUtilities.get_factors_as_pairs(self.config.get_num_cores())
        self.fill_partition_table(partitions_list, [self.config.get_matmul_dataflow()])

    #
    def create_opt_ifmap_part_table(self):
        self.fill_partition_table([[self.config.get_num_cores(), 1]],
                                  [self.config.get_matmul_dataflow()])

    #
    def create_opt_filter_part_table(self):
        self.fill_partition_table([[1, self.config.get_num_cores()]],
                                  [self.config.get_matmul_dataflow()])

    #
    def fill_partition_table(self, partitions_list, matmul_dataflow_list):
        """One table entry per layer: the best matmul partition for a conv or GEMM layer,
        the vector cores for an activation layer."""
        for lid in range(self.workload.get_num_layers()):
            layer_params = self.workload.get_layer_params(lid)
            if layer_params[0] in ['conv', 'gemm']:
                opt_unit, opt_dataflow, input_parts, filter_parts \
                    = self.search_layer_opt_config(layer_id=lid,
                                                   part_list=partitions_list,
                                                   matmul_dataflow_list=matmul_dataflow_list)
            else:
                opt_unit, opt_dataflow, input_parts, filter_parts = self.activation_entry()

            self.partition_table += [[lid, input_parts, filter_parts, opt_unit, opt_dataflow]]

    #
    def activation_entry(self):
        """Partition entry of an activation layer: it runs on the vector cores, which have
        no dataflow, with one part per core."""
        return 'vector', '', 1, self.config.get_num_cores()

    #
    def search_layer_opt_config(self, layer_id=0, part_list=None, matmul_dataflow_list=None):
        """Best partition and dataflow for a conv or GEMM layer. These layers run on matmul
        cores only: vector cores are separate hardware for activation layers."""
        assert not layer_id < 0
        assert part_list is not None
        assert matmul_dataflow_list is not None

        use_matmul, _ = self.config.get_compute_unit_valids()
        if not use_matmul:
            raise ValueError(f"Layer {layer_id} is a conv or GEMM layer and needs matmul cores, but "
                             "the config has 'MatMul Core Present = False'.")

        _, opt_matmul_part_entries = \
            self.search_matmul_layer_opt_config(layer_id=layer_id, part_list=part_list,
                                                dataflow_list=matmul_dataflow_list)
        return opt_matmul_part_entries

    #
    def search_matmul_layer_opt_config(self, layer_id=0, part_list=None, dataflow_list=None):
        min_runtime = 10 ** 10
        M, N, K = self.workload.get_transformed_mnk_dimensions(layer_id)
        num_channels = self.workload.get_layer_num_groups(layer_id)     # 1 if not depth-wise

        arr_row, arr_col = self.config.get_matmul_dims()

        opt_df = 'os'
        opt_input_part = 1
        opt_filter_part = 1

        for part_pair in part_list:
            input_part = part_pair[0]
            filter_part = part_pair[1]

            for df in dataflow_list:
                if num_channels > 1:
                    # The filter parts of a depth-wise convolution are groups of channels. A core
                    # runs its channels one after the other
                    ofmap_px = M // (N * num_channels)
                    runtime = self.get_mat_mul_analytical_runtime(ofmap_px, N, K, df, arr_row, arr_col, input_part, 1)
                    runtime *= math.ceil(num_channels / filter_part)
                else:
                    runtime = self.get_mat_mul_analytical_runtime(M, N, K, df, arr_row, arr_col, input_part, filter_part)

                if runtime < min_runtime:
                    min_runtime = runtime
                    opt_df = df
                    opt_input_part = input_part
                    opt_filter_part = filter_part

        return min_runtime, ['matmul', opt_df, opt_input_part, opt_filter_part]

    #
    @staticmethod
    def get_mat_mul_analytical_runtime(M=1, N=1, K=1, df='os',
                                       arr_row=1, arr_col=1,
                                       input_part=1, filt_part=1):
        assert df in ['os', 'is', 'ws']

        if df == 'os':
            max_input_part = math.floor(M/arr_row)
            max_filter_part = math.floor(N/arr_col)

        elif df == 'ws':
            max_input_part = M
            max_filter_part = math.floor(N/arr_col)

        else: # df == 'is'
            max_input_part = math.floor(M/arr_col)
            max_filter_part = N

        # At least one part, also for a layer that is smaller than the array
        input_part = max(1, min(max_input_part, input_part))
        filter_part = max(1, min(max_filter_part, filt_part))

        Mprime = math.ceil(M/input_part)
        Nprime = math.ceil(N/filter_part)

        if df == 'os':
            Sr, Sc, T = [Mprime, Nprime, K]
        elif df == 'ws':
            Sr, Sc, T = [K, Nprime, Mprime]
        else: # df == 'is'
            Sr, Sc, T = [K, Mprime, Nprime]

        runtime = 2 * arr_row + arr_col + T - 2
        runtime *= math.ceil(Sr / arr_row) * math.ceil(Sc / arr_col)

        return runtime

    #
    def get_layer_partitions(self, layer_id=0):
        assert self.partition_table_valid, 'Partition table is not valid'

        partition_data = self.partition_table[layer_id]
        input_part = partition_data[1]
        filter_part = partition_data[2]

        return input_part, filter_part

    #
    def get_opt_compute_params(self, layer_id=0):
        assert self.partition_table_valid, 'Partition table is not valid'

        partition_data = self.partition_table[layer_id]
        opt_compute_unit = partition_data[3]
        opt_dataflow = partition_data[4]

        return opt_compute_unit, opt_dataflow

    #
    def read_user_partition_table(self, filename=''):
        """Read "layer id, input parts, filter parts, unit, dataflow" rows.

        Conv and GEMM layers must use the matmul unit, with a dataflow. Activation layers
        run on the vector cores whatever the row says: their unit and dataflow columns are
        not used, and the dataflow may be left out.
        """
        with open(filename, 'r') as f:
            rows = [row.strip() for row in f]

        for row in rows[1:]:
            if row == '':
                continue
            elems = [e.strip() for e in row.split(',')]
            assert len(elems) >= 4, 'Partition rows are: layer id, input parts, filter parts, unit[, dataflow]'
            entry = [int(e) for e in elems[0:3]]
            unit = elems[3]
            df = elems[4] if len(elems) > 4 else ''
            assert unit in ['matmul', 'vector'], "Unit should be 'matmul' or 'vector', not '" + unit + "'"

            layer_id = entry[0]
            layer_type = self.workload.get_layer_params(layer_id)[0]
            if layer_type in ['conv', 'gemm']:
                if unit != 'matmul':
                    raise ValueError(f"Partition file {filename}: layer {layer_id} is a {layer_type} layer "
                                     "but is assigned to vector cores. Vector cores run activation "
                                     "layers only; conv and GEMM layers run on matmul cores.")
                assert df in ['os', 'ws', 'is'], "Dataflow should be os, ws or is, not '" + df + "'"
            else:
                unit, df = 'vector', ''

            entry += [unit, df]

            self.partition_table += [entry]

        self.partition_table_valid = True

    #
    def write_current_partition_table(self, filename):
        assert self.partition_table_valid

        f = open(filename, 'w')

        header = ', '.join(self.partition_table_cols) + '\n'
        f.write(header)

        for entry in self.partition_table:
            log = ', '.join([str(x) for x in entry]) + '\n'
            f.write(log)

        f.close()

