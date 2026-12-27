"""
This file contains the 'simulator' class that simulates the entire model using the class
'single_layer_sim' and generates the reports (.csv files).
"""

import contextlib
import io
import math
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from tqdm import tqdm

from scalesim.scale_config import scale_config as cfg
from scalesim.topology_utils import topologies as topo
from scalesim.layout_utils import layouts as layout
from scalesim.single_layer_sim import single_layer_sim as layer_sim
from scalesim.latency_model.linear_model.tpu import tpuv4_linear_model, tpuv6e_linear_model


class simulator:
    """
    Class which runs the simulations and manages generated data across various layers
    """
    #
    def __init__(self):
        """
        __init__ method
        """
        self.conf = cfg()
        self.topo = topo()
        self.layout = layout()

        self.top_path = "./"
        self.verbose = True
        self.save_trace = True
        self.jobs = 1

        self.num_layers = 0

        self.single_layer_sim_object_list = []

        self.params_set_flag = False
        self.all_layer_run_done = False

    #
    def set_params(self,
                   config_obj=cfg(),
                   topo_obj=topo(),
                   layout_obj=layout(),
                   top_path="./",
                   verbosity=True,
                   save_trace=True,
                   jobs=1
                   ):
        """
        Method to set the run parameters including inputs and parameters for housekeeping. `jobs`
        is the number of layers to simulate at the same time.
        """
        self.conf = config_obj
        self.topo = topo_obj
        self.layout = layout_obj

        self.top_path = top_path
        self.verbose = verbosity
        self.save_trace = save_trace
        self.jobs = jobs

        # Calculate inferrable parameters here
        self.num_layers = self.topo.get_num_layers()

        self.params_set_flag = True

    #
    def run(self):
        """
        Method to run scalesim simulation for all layers. This method first runs compute and memory
        simulations for each layer and gathers the required stats. Once the simulation runs are
        done, it gathers the stats from single_layer_sim objects and calls generate_report() method
        to create the report files. If save_trace flag is set, then layer wise traces are saved as
        well.
        """
        assert self.params_set_flag, 'Simulator parameters are not set'

        # 1. Create the layer runners for each layer
        for i in range(self.num_layers):
            self.single_layer_sim_object_list.append(self.create_layer(i))

        if not os.path.isdir(self.top_path):
            os.mkdir(self.top_path)

        report_path = self.top_path + '/' + self.conf.get_run_name()

        if not os.path.isdir(report_path):
            os.mkdir(report_path)

        self.top_path = report_path

        # 2. Run each layer. The layers do not depend on each other
        if self.jobs > 1 and self.num_layers > 1:
            self.run_layers_in_parallel()
        else:
            for single_layer_obj in self.single_layer_sim_object_list:
                self.run_layer(single_layer_obj)
                self.save_energy_report(single_layer_obj)

        self.all_layer_run_done = True

        self.generate_reports()

    #
    def create_layer(self, layer_id, progress_bar=True):
        """
        Method to create the object that simulates one layer.
        """
        this_layer_sim = layer_sim()
        this_layer_sim.set_params(layer_id=layer_id,
                                  config_obj=self.conf,
                                  topology_obj=self.topo,
                                  layout_obj=self.layout,
                                  verbose=self.verbose and progress_bar)
        return this_layer_sim

    #
    def run_layer(self, single_layer_obj):
        """
        Method to simulate one layer, print its results and save its traces.
        """
        if self.verbose:
            layer_id = single_layer_obj.get_layer_id()
            print('\nRunning Layer ' + str(layer_id))

        # The traces go to their files while the layer runs. The Accelergy analysis reads them
        # from there. If they are not to be saved, it gets them in a temporary directory.
        temp_trace_dir = None
        if self.save_trace:
            single_layer_obj.set_trace_output(self.top_path)
        elif self.conf.accelergy_params_set:
            temp_trace_dir = tempfile.TemporaryDirectory(prefix='traces_', dir=self.top_path)
            single_layer_obj.set_trace_output(temp_trace_dir.name)
        else:
            single_layer_obj.set_trace_output(None)

        single_layer_obj.run()

        # Generate REPEAT_CYCLE.csv for Accelergy energy estimation. The analysis walks
        # every trace row and takes several times as long as the simulation itself, so it
        # runs only for configs that set the Accelergy parameters (README_accelergy.md).
        if self.conf.accelergy_params_set:
            single_layer_obj.run_energy_model()

        if self.verbose:
            comp_items = single_layer_obj.get_compute_report_items()
            total_cycles = comp_items[0]
            comp_cycles = comp_items[1]
            stall_cycles = comp_items[2]
            util = comp_items[3]
            mapping_eff = comp_items[4]
            print('Total cycles: ' + str(total_cycles))
            print('Compute cycles: ' + str(comp_cycles))
            print('Stall cycles: ' + str(stall_cycles))
            print('Overall utilization: ' + "{:.2f}".format(util) +'%')
            print('Mapping efficiency: ' + "{:.2f}".format(mapping_eff) +'%')

            avg_bw_items = single_layer_obj.get_bandwidth_report_items()
            if self.conf.sparsity_support is True:
                avg_ifmap_sram_bw = avg_bw_items[0]
                avg_filter_sram_bw = avg_bw_items[1]
                avg_filter_metadata_sram_bw = avg_bw_items[2]
                avg_ofmap_sram_bw = avg_bw_items[3]
                avg_ifmap_dram_bw = avg_bw_items[4]
                avg_filter_dram_bw = avg_bw_items[5]
                avg_ofmap_dram_bw = avg_bw_items[6]
            else:
                avg_ifmap_sram_bw = avg_bw_items[0]
                avg_filter_sram_bw = avg_bw_items[1]
                avg_ofmap_sram_bw = avg_bw_items[2]
                avg_ifmap_dram_bw = avg_bw_items[3]
                avg_filter_dram_bw = avg_bw_items[4]
                avg_ofmap_dram_bw = avg_bw_items[5]

            print('Average IFMAP SRAM BW: ' + "{:.3f}".format(avg_ifmap_sram_bw) + \
                  ' words/cycle')
            print('Average Filter SRAM BW: ' + "{:.3f}".format(avg_filter_sram_bw) + \
                  ' words/cycle')
            if self.conf.sparsity_support is True:
                print('Average Filter Metadata SRAM BW: ' + \
                      "{:.3f}".format(avg_filter_metadata_sram_bw) + ' words/cycle')
            print('Average OFMAP SRAM BW: ' + "{:.3f}".format(avg_ofmap_sram_bw) + \
                  ' words/cycle')
            print('Average IFMAP DRAM BW: ' + "{:.3f}".format(avg_ifmap_dram_bw) + \
                  ' words/cycle')
            print('Average Filter DRAM BW: ' + "{:.3f}".format(avg_filter_dram_bw) + \
                  ' words/cycle')
            print('Average OFMAP DRAM BW: ' + "{:.3f}".format(avg_ofmap_dram_bw) + \
                  ' words/cycle')

        if self.save_trace:
            if self.verbose:
                print('Saving traces: ', end='')
            single_layer_obj.save_traces(self.top_path)
            if self.verbose:
                print('Done!')
        elif temp_trace_dir is not None:
            temp_trace_dir.cleanup()

        # Only the report data of this layer is needed from here on
        single_layer_obj.release_matrices()

    #
    def save_energy_report(self, single_layer_obj):
        """
        Method to add a layer to REPEAT_CYCLE.csv. To be called in the order of the layers.
        """
        if self.conf.accelergy_params_set:
            single_layer_obj.save_energy_report(self.top_path)

    #
    def estimate_cycles(self, layer_id):
        """
        Method to estimate the compute cycles of a layer: its folds and the length of each.
        """
        arr_row, arr_col = self.conf.get_array_dims()
        s_row, s_col, t_time = self.topo.get_spatiotemporal_dims(layer_id=layer_id,
                                                                 df=self.conf.get_dataflow())
        return self.topo.get_layer_num_groups(layer_id) * \
            math.ceil(s_row / arr_row) * math.ceil(s_col / arr_col) * \
            (t_time + 2 * arr_row + arr_col)

    #
    def run_layers_in_parallel(self):
        """
        Method to simulate up to self.jobs layers at the same time, each in its own process. The
        output is the same as without: the processes write the traces of their layers, and send
        back what they printed and the data for the reports, which are handled in layer order.
        """
        params = {'config_obj': self.conf, 'topo_obj': self.topo, 'layout_obj': self.layout,
                  'top_path': self.top_path, 'verbosity': self.verbose,
                  'save_trace': self.save_trace}

        # The longest layers start first. One that starts last would run alone in the end
        start_order = sorted(range(self.num_layers), key=self.estimate_cycles, reverse=True)

        with ProcessPoolExecutor(max_workers=min(self.jobs, self.num_layers),
                                 initializer=start_worker, initargs=(params,)) as pool:
            results = {layer_id: pool.submit(run_layer_in_worker, layer_id)
                       for layer_id in start_order}
            try:
                with tqdm(total=self.num_layers, unit='layer',
                          disable=not self.verbose) as progress:
                    for result in results.values():
                        result.add_done_callback(lambda _: progress.update())
                    for layer_id, single_layer_obj in enumerate(self.single_layer_sim_object_list):
                        report_data, printed = results[layer_id].result()
                        print(printed, end='')
                        single_layer_obj.set_report_data(report_data)
                        self.save_energy_report(single_layer_obj)
            except BrokenProcessPool as error:
                raise RuntimeError('A process that simulated a layer was killed. The usual reason '
                                   'is a lack of memory: run fewer layers at the same time '
                                   '(-j).') from error
            finally:
                # After an error, do not start the layers that are still waiting
                pool.shutdown(cancel_futures=True)

    #
    def generate_reports(self):
        """
        Method to generate the report files for scalesim run if the runs are already completed. For
        each layer, this method collects the report data from single_layer_sim objects and then
        prints them out into COMPUTE_REPORT.csv, BANDWIDTH_REPORT.csv, DETAILED_ACCESS_REPORT.csv
        and SPARSE_REPORT.csv files.
        """
        assert self.all_layer_run_done, 'Layer runs are not done yet'

        compute_report_name = self.top_path + '/COMPUTE_REPORT.csv'
        compute_report = open(compute_report_name, 'w')
        header = ('LayerID, Total Cycles (incl. prefetch), Total Cycles, Stall Cycles, Overall Util %, Mapping Efficiency %,'
                  ' Compute Util %,\n')
        compute_report.write(header)
        
        # Create TIME_REPORT.csv for linear model time conversion
        time_report_name = self.top_path + '/TIME_REPORT.csv'
        time_report = open(time_report_name, 'w')
        time_report.write('LayerID, Time (us),\n')

        bandwidth_report_name = self.top_path + '/BANDWIDTH_REPORT.csv'
        bandwidth_report = open(bandwidth_report_name, 'w')
        if self.conf.sparsity_support is True:
            header = ('LayerID, Avg IFMAP SRAM BW, Avg FILTER SRAM BW, Avg FILTER Metadata SRAM BW,'
                      ' Avg OFMAP SRAM BW, ')
        else:
            header = 'LayerID, Avg IFMAP SRAM BW, Avg FILTER SRAM BW, Avg OFMAP SRAM BW, '
        header += 'Avg IFMAP DRAM BW, Avg FILTER DRAM BW, Avg OFMAP DRAM BW,\n'
        bandwidth_report.write(header)

        detail_report_name = self.top_path + '/DETAILED_ACCESS_REPORT.csv'
        detail_report = open(detail_report_name, 'w')
        header = 'LayerID, '
        header += 'SRAM IFMAP Start Cycle, SRAM IFMAP Stop Cycle, SRAM IFMAP Reads, '
        header += 'SRAM Filter Start Cycle, SRAM Filter Stop Cycle, SRAM Filter Reads, '
        header += 'SRAM OFMAP Start Cycle, SRAM OFMAP Stop Cycle, SRAM OFMAP Writes, '
        header += 'DRAM IFMAP Start Cycle, DRAM IFMAP Stop Cycle, DRAM IFMAP Reads, '
        header += 'DRAM Filter Start Cycle, DRAM Filter Stop Cycle, DRAM Filter Reads, '
        header += 'DRAM OFMAP Start Cycle, DRAM OFMAP Stop Cycle, DRAM OFMAP Writes, '
        header += 'IFMAP Write Count, IFMAP Read Count, Filter Write Count, Filter Read Count, OFMAP Write Count, OFMAP Read Count,\n'
        detail_report.write(header)

        if self.conf.sparsity_support is True:
            sparse_report_name = self.top_path + '/SPARSE_REPORT.csv'
            sparse_report = open(sparse_report_name, 'w')
            header = 'LayerID, '
            header += 'Sparsity Representation, '
            header += ('Original Filter Storage, New Storage (Filter+Metadata),'
                       ' Filter Metadata Storage, ')
            header += 'Avg FILTER Metadata SRAM BW, '
            header += '\n'
            sparse_report.write(header)

        for lid in range(len(self.single_layer_sim_object_list)):
            single_layer_obj = self.single_layer_sim_object_list[lid]
            compute_report_items_this_layer = single_layer_obj.get_compute_report_items()
            log = str(lid) +', '
            log += ', '.join([str(x) for x in compute_report_items_this_layer])
            log += ',\n'
            compute_report.write(log)
            
            # Generate TIME_REPORT entry using linear model
            total_cycles = compute_report_items_this_layer[1]  # Total Cycles (not including prefetch)
            time_linear_model = self.conf.get_time_linear_model()
            
            # Get spatiotemporal dimensions for this layer
            dataflow = self.conf.get_dataflow()
            s_row, s_col, t_time = self.topo.get_spatiotemporal_dims(layer_id=lid, df=dataflow)

            # GEMM dims (M,N,K) enable the TPUv4 roofline term; None for conv layers.
            # get_transformed_mnk_dimensions() reports M as the total ofmap element
            # count (ofmap_px * num_filters), i.e. inflated by N -- divide it back
            # out to recover the true GEMM row count (matches bypass_compute).
            M = N = K = None
            try:
                M_tot, N, K = self.topo.get_transformed_mnk_dimensions()[lid]
                M = M_tot // N if N else M_tot
            except Exception:
                pass

            # Apply the appropriate linear model based on config
            if time_linear_model == 'TPUv4':
                time_us = tpuv4_linear_model(total_cycles, s_row, s_col, t_time, M, N, K)
            elif time_linear_model == 'TPUv6e':
                time_us = tpuv6e_linear_model(total_cycles, s_row, s_col, t_time, M, N, K)
            else:
                # Default: no conversion, just use cycles as time
                time_us = total_cycles
            
            time_log = str(lid) + ', ' + str(time_us) + ',\n'
            time_report.write(time_log)

            bandwidth_report_items_this_layer = single_layer_obj.get_bandwidth_report_items()
            log = str(lid) + ', '
            log += ', '.join([str(x) for x in bandwidth_report_items_this_layer])
            log += ',\n'
            bandwidth_report.write(log)

            detail_report_items_this_layer = single_layer_obj.get_detail_report_items()
            log = str(lid) + ', '
            log += ', '.join([str(x) for x in detail_report_items_this_layer])
            log += ',\n'
            detail_report.write(log)

            if self.conf.sparsity_support is True:
                sparse_report_items_this_layer = single_layer_obj.get_sparse_report_items()
                log = str(lid) + ', ' + self.conf.sparsity_representation + ', '
                log += ', '.join([str(x) for x in sparse_report_items_this_layer])
                log += ',\n'
                sparse_report.write(log)

        compute_report.close()
        bandwidth_report.close()
        detail_report.close()
        time_report.close()
        if self.conf.sparsity_support is True:
            sparse_report.close()

    #
    def get_total_cycles(self):
        """
        Method which aggregates the total cycles (both compute and stall) across all the layers for
        the given workload.
        """
        assert self.all_layer_run_done, 'Layer runs are not done yet'

        total_cycles = 0
        for layer_obj in self.single_layer_sim_object_list:
            # Item 1 is Total Cycles (compute and stall); item 0 also includes the prefetch
            cycles_this_layer = int(layer_obj.get_compute_report_items()[1])
            total_cycles += cycles_this_layer

        return total_cycles


# ---- Processes that simulate layers (see simulator.run_layers_in_parallel) ----

WORKER = simulator()


def start_worker(params):
    """
    Give a new process the parameters of the run.
    """
    WORKER.set_params(**params)


def run_layer_in_worker(layer_id):
    """
    Simulate one layer. Returns the data for the reports and the text to print.

    The layer is created here and not sent back: its matrices are placeholders that take no
    memory, but they would be sent in full size.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        single_layer_obj = WORKER.create_layer(layer_id, progress_bar=False)
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        WORKER.run_layer(single_layer_obj)
    return single_layer_obj.get_report_data(), printed.getvalue()
