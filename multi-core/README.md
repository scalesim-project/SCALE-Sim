# Krittika (Pleiades)
Mult-core ML Accelerator simulator


### Key Features
1. **Spatio-Temporal Partitioning:**  
   - SCALE-Sim v3 enhances the spatial partitioning capability of SCALE-Sim v2 by introducing *spatio-temporal partitioning*.  
   - This approach partitions workloads along both spatial and temporal dimensions, optimizing compute cycles and memory footprint.  
   - Three partitioning schemes (spatial, spatio-temporal 1, and spatio-temporal 2) are evaluated, showing trade-offs between memory and compute efficiency 

2. **Hierarchical Memory Structures:**  
   - SCALE-Sim v3 models on-chip memory using a hierarchical structure, including shared **L2 scratchpad memory** for multiple cores.  
   - This reflects the memory architectures used in modern AI accelerators, improving simulation accuracy.

3. **Support for Heterogeneous Tensor Cores:**  
   - The simulator supports configurations where tensor cores handle a mix of matrix and vector operations.  
   - It enables researchers to explore how diverse workloads can be efficiently mapped to tensor cores in realistic scenarios

This multi-core feature in SCALE-Sim v3 significantly advances the capabilities of the simulator, making it a valuable tool for designing and analyzing modern AI accelerators.

## *Installing the package*
The multi-core simulator is the `krittika` Python package in this folder. It uses the
`scalesim` package as its backend and is installed together with it, from the root of the
SCALE-Sim repository:

```$ pip3 install -e <path_to_scale_sim_repo_root>```

## *Launching a run*
Provide the architecture configuration file (see `configs/krittika.cfg`) and the workload
topology file (see `topologies/test.csv`):

```$ python3 -m krittika -c <path_to_config_file> -t <path_to_topology_file>```

From a source checkout the same command line is available as
`python3 multi-core/krittika/krittika-sim.py`.

Optional parameters
1. -p <path_to_partition_file> (needed when `partition strategy = USER`; see `partitions/temp_part.csv`)
2. -o <path_to_the_log_dump_directory> (created if it does not exist; default `./test_run_outputs`)
3. --verbose <True/False> (Flag to change the verbosity of the run)
4. --savetrace <True/False> (Flag to indicate if the traces should be saved; default False)

For example, from the repository root:

```$ python3 -m krittika -c multi-core/configs/krittika.cfg -t multi-core/topologies/test.csv -p multi-core/partitions/temp_part.csv -o multi_core_out```

## *Topology file*
The topology file is a *CSV* file which decribes the layers of the workload topology. The layers are typically described as convolution/GEMM/activation layer parameters as shown in the example below

![topology file](https://github.com/scalesim-project/krittika/blob/main/documentation/resources/topology%20file.png "topology file")

Each line starts with the layer type:

- `conv, <ifmap height>, <ifmap width>, <filter height>, <filter width>, <channels>, <num filters>, <stride>`
- `gemm, <M>, <N>, <K>`
- `activation, relu`

Conv and GEMM layers use the same parameters as SCALE-Sim topologies. The differences are
the leading layer type, *no header line*, and *no comma* at the end of each line.

An activation layer works on the output of the layer before it and runs on the SIMD cores:
it takes (number of elements) / (SIMD length x cores) cycles.

## *Partition file*
With `partition strategy = USER` the partition file says, for every layer, how it is split
across the cores and which kind of core runs it:

```
layer id, input parts, filter parts, unit, dataflow
0, 1, 4, matmul, ws
```

`input parts` x `filter parts` is the number of cores the layer uses. `unit` is `matmul` or
`vector`; `dataflow` is `ws`, `os` or `is` (vector cores support `ws` and `os`). The other
strategies (`AUTO`, `FILTER`, `IFMAP`, `CONST_DF`) choose the split themselves.

## *Outputs*
The reports are written to `<output dir>/traces/`: `COMPUTE_REPORT.csv`,
`BANDWIDTH_REPORT.csv` and `DETAILED_ACCESS_REPORT.csv`, with one row per layer holding the
average over the cores that ran it. With `--savetrace True` the SRAM and DRAM traces of
every core are written to `<output dir>/traces/layer<N>/core<M>/`, in the same format as
SCALE-Sim's traces.

A layer run on one core without partitioning gives the same report values as the
single-core simulator; the tests check this (`test/test_multicore.py`).

## *Using the traces with Ramulator*
Each core's `*_DRAM_TRACE.csv` files have the same format as the single-core traces that
the Ramulator flow reads (see `README_ramulator.md`), so a core's DRAM demand can be run
through Ramulator on its own. The cores are simulated independently: contention between
cores for a shared DRAM interface is not modeled, and the multi-core simulator does not
read Ramulator's latencies back.
