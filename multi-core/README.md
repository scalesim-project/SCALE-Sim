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

4. **Time on TPU hardware:**  
   - Every run reports the time of each layer, from the TPU latency models that ship with SCALE-Sim (TPUv4 by default).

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

## *Cores*
A core is one of two kinds of hardware:

| | Matmul core | Vector core |
|---|---|---|
| What it is | a systolic array (`MatMul ArrRow` x `MatMul ArrCol`) | a SIMD unit that works on `SIMD Length` elements per step |
| Layers it runs | conv, GEMM | activation |
| Dataflow | `ws`, `os` or `is` | none |

The two are separate: a vector core does not run conv or GEMM layers, and a matmul core
does not run activation layers. `Num Compute Cores` is the number of cores a layer can be
spread over; `MatMul Core Present` and `Vector Core Present` say which kinds exist. A
workload with a layer that the configured cores cannot run stops with an error.

A vector core has no array size and no dataflow. The `Vector Dim` and
`Vector Default Dataflow` settings of earlier config files are accepted and not used.

## *Topology file*
The topology file is a *CSV* file which decribes the layers of the workload topology. The layers are typically described as convolution/GEMM/activation layer parameters as shown in the example below

![topology file](https://github.com/scalesim-project/krittika/blob/main/documentation/resources/topology%20file.png "topology file")

Each line starts with the layer type:

- `conv, <ifmap height>, <ifmap width>, <filter height>, <filter width>, <channels>, <num filters>, <stride>`
- `gemm, <M>, <N>, <K>`
- `activation, <function>` with `relu`, `tanh`, `batch_norm` or `softmax`

Conv and GEMM layers use the same parameters as SCALE-Sim topologies. The differences are
the leading layer type, *no header line*, and *no comma* at the end of each line.

An activation layer works on the output of the layer before it and runs on the vector
cores: it takes (number of elements) / (SIMD length x cores) cycles. The first layer of a
workload has to be a conv or GEMM layer.

## *Partition file*
With `partition strategy = USER` the partition file says, for every layer, how it is split
across the cores and which kind of core runs it:

```
layer id, input parts, filter parts, unit, dataflow
0, 1, 4, matmul, ws
1, 1, 4, matmul, ws
2, 1, 4, vector
```

`input parts` x `filter parts` is the number of cores the layer uses. A conv or GEMM layer
has the unit `matmul` and a dataflow (`ws`, `os` or `is`); giving it the unit `vector` is
an error. An activation layer has the unit `vector` and no dataflow, and is spread over all
the cores. (For an activation layer the unit and dataflow columns are not used, so
partition files written for earlier versions still load.) The other strategies (`AUTO`,
`FILTER`, `IFMAP`, `CONST_DF`) choose the split themselves.

## *Outputs*
The reports are written to `<output dir>/traces/`: `COMPUTE_REPORT.csv`,
`BANDWIDTH_REPORT.csv` and `DETAILED_ACCESS_REPORT.csv`, with one row per layer holding the
average over the cores that ran it, and `TIME_REPORT.csv` (next section). With
`--savetrace True` the SRAM and DRAM traces of every core are written to
`<output dir>/traces/layer<N>/core<M>/`, in the same format as SCALE-Sim's traces.

A layer run on one core without partitioning gives the same report values as the
single-core simulator, time included; the tests check this (`test/test_multicore.py`).

## *Time report*
`TIME_REPORT.csv` gives the time of every layer in microseconds, from the TPU latency
models that ship with SCALE-Sim (`scalesim/latency_model`), which were calibrated on real
TPUs. It is always written. `Time Model` in the `[GENERAL]` section of the config selects
the TPU generation: `TPUv4` (the default) or `TPUv6e`.

For the example run above:

```
LayerID, Time (us), Compute Unit, Cores Used, Time Model,
0, 1.8190166331507132, matmul, 4, TPUv4 linear model,
1, 1.8205854976, matmul, 4, TPUv4 linear model,
2, 0.9855204271585507, vector, 4, TPUv4 operator models: maximum,
```

- **Conv and GEMM layers (matmul cores):** each core's cycle count becomes time through
  the TPU linear model, for the part of the layer that the core works on. This is the model
  the single-core simulator uses with `TimeLinearModel`.
- **Activation layers (vector cores):** each core's time comes from the TPU operator
  latency models, for the shape of the part that the core works on: `relu` is the
  `maximum` operator, `tanh` is `tanh`, `batch_norm` is `batch_norm_training`. There is no
  single softmax operator on the TPU, so `softmax` is the sum of the operators it is made
  of (`reduce`, `subtract`, `exponential`, `reduce`, `divide`).
- **Layer time:** the cores of a layer work in parallel, so the layer takes as long as its
  slowest core.

What to keep in mind when reading the times:

- The models describe a TPU, whose matmul unit is a 128x128 array. With other array sizes
  the time is an extrapolation.
- The time of an activation layer comes from measurements of the TPU's own vector unit. It
  depends on the shape of the data and does not change with `SIMD Length`; the cycle count
  in `COMPUTE_REPORT.csv` does.
- Small layers sit at the floor of the TPU model (about 1 us), where more cores do not
  shorten the time.
- The time model never changes the cycle counts.

The operator models are NumPy files, so the time report needs no extra packages.

## *Using the traces with Ramulator*
Each core's `*_DRAM_TRACE.csv` files have the same format as the single-core traces that
the Ramulator flow reads (see `README_ramulator.md`), so a core's DRAM demand can be run
through Ramulator on its own. The cores are simulated independently: contention between
cores for a shared DRAM interface is not modeled, and the multi-core simulator does not
read Ramulator's latencies back.
