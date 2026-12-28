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
   - Matmul and vector cores are separate hardware. Matmul cores run convolution and GEMM layers, and vector cores run activation layers.
   - It enables researchers to explore how diverse workloads can be efficiently mapped to tensor cores in realistic scenarios

4. **Time Report**
   - Each run writes the estimated time of each layer in microseconds to `TIME_REPORT.csv` using SCALE-Sim's TPU latency models.

This multi-core feature in SCALE-Sim v3 significantly advances the capabilities of the simulator, making it a valuable tool for designing and analyzing modern AI accelerators.

## *Installing the package*
Getting started is simple! Krittika is written in Python and lives in the `multi-core/` directory of this repository. It uses the `scalesim` package from the same repository as its backend.

You can clone the SCALE-Sim repository using the following command.

```$ git clone https://github.com/scalesim-project/SCALE-Sim.git```

If you are running for the first time and do not have all the dependencies installed, please install them first using the following command

```$ pip3 install -r <repo root>/requirements.txt```

The following command installs `krittika` together with `scalesim`. This version will automatically reflect any code changes that you make.

```$ pip3 install -e <repo root>```

## *Launching a run*
You can run Krittika from `multi-core/krittika/` by providing the paths to the architecture configuration file and the topology CSV file.

```$ python3 krittika-sim.py -c <config> -t <topology>```

After installing the package, you can also run Krittika from any directory.

```$ python3 -m krittika -c <config> -t <topology>```

Additional parameters

1. `-p <partition file>` is required when `Partition Strategy = USER`.
2. `-o <output directory>` specifies where to save the results. Krittika creates the directory if it does not exist.
3. `--verbose <True/False>` changes the verbosity of the run.
4. `--savetrace <True/False>` saves the traces when set to `True`. The default is `False`.

You can run this example from the repository root.

```bash
python3 -m krittika -c multi-core/configs/krittika.cfg -t multi-core/topologies/test.csv -p multi-core/partitions/temp_part.csv -o multi_core_out
```

## *Topology file*
The topology file is a *CSV* file with one line per layer and no header. Each line starts with the layer type (`conv`, `DP_conv`, `gemm` or `activation`) and has *no comma* at the end.

![topology file](https://github.com/scalesim-project/krittika/blob/main/documentation/resources/topology%20file.png "topology file")

Conv and GEMM layers follow the [SCALE-Sim topology structure](https://scale-sim-project.readthedocs.io/en/latest/topology.html). Each matmul core is a systolic array of size `MatMul ArrRow` × `MatMul ArrCol` with a dataflow of `ws`, `os` or `is`.

A `DP_conv` row describes a depth-wise convolution. It has the same fields as a `conv` row, with the filter count given **per channel**. This layer has 6 channels and one 3×3 filter per channel.

```csv
DP_conv, 14, 14, 3, 3, 6, 1, 1
```

For an activation layer, use `activation, <function>` with `relu`, `tanh`, `batch_norm` or `softmax`. An activation operates on the output of the preceding layer. The first layer must be a conv or GEMM layer, but an activation can follow another activation.

A vector core is a SIMD unit that processes `SIMD Length` elements per step and has no dataflow. An activation takes `(number of elements) / (SIMD Length × number of cores)` cycles. Krittika accepts but ignores `Vector Dim` and `Vector Default Dataflow` in older configuration files.

Assigning a conv or GEMM layer to a vector core is an error. The run also stops with an error if a layer needs a core that is absent (`MatMul Core Present = False` or `Vector Core Present = False`).

## *Partition file*

With `Partition Strategy = USER`, supply a partition file with `-p`. The example above uses [partitions/temp_part.csv](partitions/temp_part.csv).

```csv
layer id, input parts, filter parts, unit, dataflow
0, 1, 4, matmul, ws
1, 1, 4, matmul, ws
2, 1, 4, vector
```

Each layer uses up to `input parts` × `filter parts` cores. For conv, `DP_conv` and GEMM layers, specify `matmul` and a dataflow. For activation layers, use `vector` and omit the dataflow. Krittika ignores the unit and dataflow columns for activations so older partition files still load.

For `DP_conv`, filter parts divide the channels among cores. With 6 channels and 3 filter parts, each core runs 2 channels in sequence, with all their filters. Input parts divide the output pixels as usual. All partition strategies support `DP_conv`, and `AUTO` selects the fastest split assuming no stalls.

For all layer types, Krittika excludes cores with no work from the averages and from `Cores Used`.

The other strategies (`AUTO`, `FILTER`, `IFMAP` and `CONST_DF`) choose the partition automatically. `AUTO` compares partitions and dataflows by their cycle counts without stalls. In `USER` mode, stalls can make another choice faster.

## *Outputs*

Krittika writes the reports in `<output directory>/traces/`. Each row in `COMPUTE_REPORT.csv`, `BANDWIDTH_REPORT.csv` and `DETAILED_ACCESS_REPORT.csv` gives the results for one layer, averaged over the cores that ran it. With `--savetrace True`, Krittika also saves each core's SRAM and DRAM traces in SCALE-Sim format under `traces/layer<N>/core<M>/`.

The tests check that one core without partitioning gives the same report values as single-core SCALE-Sim, including time.

### Time report

Krittika always writes `TIME_REPORT.csv`. The [latency models](../scalesim/latency_model/) were calibrated on real TPUs and need no extra packages. Set `Time Model` in `[GENERAL]` to `TPUv4` or `TPUv6e`. If you omit the key, Krittika uses `TPUv4`.

The cores run in parallel, so the slowest core determines the layer time in microseconds. Krittika estimates each core's time for its part of the layer.

- For conv and GEMM, Krittika converts each core's cycle count to time using the same linear model that `TimeLinearModel` selects in SCALE-Sim.
- For activations, the operator models use the shape of the core's share of the data. `relu` uses `maximum`, `tanh` uses `tanh` and `batch_norm` uses `batch_norm_training`. The TPU has no single softmax operator, so Krittika adds the times for `reduce`, `subtract`, `exponential`, `reduce` and `divide`.

The example run above produces the following time report.

```csv
LayerID, Time (us), Compute Unit, Cores Used, Time Model,
0, 1.8190166331507132, matmul, 4, TPUv4 linear model,
1, 1.8205854976, matmul, 4, TPUv4 linear model,
2, 0.9855204271585507, vector, 4, TPUv4 operator models: maximum,
```

The models describe a TPU with a 128 × 128 matmul unit and its own vector unit. Times for other array sizes are extrapolations. Changing `SIMD Length` changes activation cycles but leaves the shape-based time estimate unchanged. For small layers at the model's minimum time of about 1 us, adding cores does not shorten the time. The time model never changes cycle counts.

## *Using the traces with Ramulator*

Each core's `*_DRAM_TRACE.csv` files use the same format as the single-core traces. You can run them through [Ramulator](../README_ramulator.md) one core at a time. Krittika does not model contention between cores for a shared DRAM interface or read Ramulator's latencies back.
