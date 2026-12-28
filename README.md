# SystoliC AcceLErator Simulator (SCALE-Sim) 

<!-- [![Documentation Status](https://readthedocs.org/projects/scale-sim-project/badge/?version=latest)](https://scale-sim-project.readthedocs.io/en/latest/?badge=latest) -->

SCALE-Sim is a simulator for systolic array based accelerators supporting Deep Neural Network layers such as Convolution, Fully Connected, and any layer that uses GEMMs (e.g., Attention).


## Features of SCALE-sim Releases

### Features of v2

SCALE-Sim v2 includes following features:

1. Simulation of GEMM and convolution (as im2col) operations
2. Analytical compute cycles validated by RTL simulation
3. Separate double-buffered memory modeling for Input, Filter and Output matrices
4. Multi-Fidelity: Bandwidth calculation mode (CALC) and Stall cycle calculation/Use user bandwidth mode (USER)
5. Optionally save cycle-accurate SRAM and DRAM traces separately for Input, Filter and Output

![scalesim overview](https://github.com/scalesim-project/scale-sim-v2/blob/doc/anand/readme/documentation/resources/scalesim-overview.png "scalesim overview")

Note: **SCALE-sim v1** (developed with ARM) is a legacy version that can be found [here](https://github.com/ARM-software/SCALE-Sim) and is no longer maintained.

### Features of v3

SCALE-Sim v3 includes several advanced features over v2:

1. **Sparsity Support**: Layer-wise and row-wise sparsity support for efficient neural network execution
2. **Ramulator Integration**: Detailed memory model integration for evaluating DRAM performance
3. **Accelergy Integration**: Energy and power estimation capabilities
4. **Layout Support**: Advanced memory layout configurations
5. **Multi-core Support**: Support for multi-core simulations
6. **TPU Latency Models and StableHLO Input** provide time estimates calibrated on TPUs for layers and other operators such as activations.

![scalesim v3 features](https://github.com/scalesim-project/SCALE-Sim/blob/main/documentation/resources/v3_overview.png "scalesim v3 features")

<!-- The previous version of the simulator can be found [here](https://github.com/scalesim-project/scale-sim-v2). -->



## Getting started in 30 seconds

### *Installing the package*

Getting started is simple! SCALE-Sim is completely written in python and could be installed from source.

You can install SCALE-Sim in your environment using the following command

```$ pip3 install <path-to-scalesim-v3-folder>```

If you are a developer that will modify scale-sim during your usage, please install it with `-e` flag, which will create a symbolic link instead of replicating scalesim in your environment, thus modification of scale-sim code can be syncronized simultaneously

```$ pip3 install -e <path-to-scalesim-v3-folder>```

### *Launching a run*

After installing SCALE-Sim, it can be run by using the ```scalesim.scale``` and providing the paths to the architecture configuration, and the topology descriptor csv file.

```$ python3 -m scalesim.scale -c <path_to_config_file> -t <path_to_topology_file> -p <path_to_output_log_dir>```

SCALE-Sim writes only the reports by default, so add `-s Y` to save the SRAM and DRAM traces as well.

```$ python3 -m scalesim.scale -c <path_to_config_file> -t <path_to_topology_file> -p <path_to_output_log_dir> -s Y```

Use `-j N` (or `--jobs N`) to simulate up to N layers at a time, each on a separate CPU core. The default is `-j 1` (one layer at a time), and `-j 0` uses all CPU cores.

```$ python3 -m scalesim.scale -c <path_to_config_file> -t <path_to_topology_file> -p <path_to_output_log_dir> -j 4```

### *Running from source*

The above method uses the installed package for running the simulator.
From the repository root, you can run directly from source without setting `PYTHONPATH`.

```$ python3 scalesim/scale.py -c <config> -t <topology>```

You can also set `PYTHONPATH` as follows.

```$ PYTHONPATH=$PYTHONPATH:<scale_sim_repo_root> python3 <scale_sim_repo_root>/scalesim/scale.py -c <path_to_config_file> -t <path_to_topology_file>```

If you are running from sources for the first time and do not have all the dependencies installed, please install them first  using the following command.

```$ pip3 install -r <scale_sim_repo_root>/requirements.txt```

You can also run `make` in the repository root to create a virtual environment in `venv/` with the dependencies and SCALE-Sim installed. Activate it with `source source_me.sh`.

## Tool inputs

SCALE-Sim uses two input files to run, a configuration file and a topology file.

### Configuration file

The configuration file is used to specify the architecture and run parameters for the simulations.
The following shows a sample config file:

![sample config](./documentation/resources/config-file-example-new.png "sample config")

The config file has three main sections. The "*general*" section specifies the run name, which is user specific. The "*architecture_presets*" section describes the parameter of the systolic array hardware to simulate.
The "*run_presets*" section specifies if the simulator should run with user specified bandwidth, or should it calculate the optimal bandwidth for stall free execution. Set `TimeLinearModel` to `TPUv4` or `TPUv6e` to convert compute cycles into time estimates using hardware-specific linear models, or to `None` to disable the conversion.

The detailed documentation for the config file could be found **here (TBD)**

### Topology file

The topology file is a *CSV* file that describes the layers of the workload. By default, SCALE-Sim reads each layer as a GEMM operation with dimensions M, N, K, as shown below.

![sample mnk topo](https://github.com/scalesim-project/scale-sim-v2/blob/doc/anand/readme/documentation/resources/topo-mnk-file-example.png "sample mnk topo")

SCALE-Sim also accepts convolution layers. Each row has at least 8 values, including the layer name.

![sample topo](https://github.com/scalesim-project/scale-sim-v2/blob/main/documentation/resources/topo-file-example.png "sample topo")

If any row has more than 6 values, SCALE-Sim reads the file as convolutions. Neither format requires `-i`. Use `-i gemm` or `-i conv` to override the input type.

Use uppercase `DP` anywhere in a depth-wise layer name and keep it out of ordinary layer names. In a convolution file, `Channels` gives the channel count and `Num Filter` gives the number of filters **per channel**. This example from `topologies/conv_nets/mobilenet.csv` has 32 channels and one 3×3 filter per channel.

```csv
DP_Conv2,  112, 112,    3, 3,      32,      1,     1,
```

For a `DP` row in a GEMM file, M, N, K describe one channel (output pixels, filters per channel, filter size) and the optional fifth column gives the channel count, as in `DP_conv_1,64,1,9,8,`.

Without `-t`, SCALE-Sim simulates the single GEMM layer in `topologies/GEMM_mnk/test_mnk_input.csv`.

### Simulating a PyTorch model

To simulate ResNet-18, run

```bash
python3 -m scalesim.scale --pytorch resnet18 -c configs/scale.cfg
```

SCALE-Sim creates the model without downloading weights, writes its 21 layers to `resnet18_topology.csv` in the log directory and simulates it.

Install the optional dependencies with `pip3 install -r requirements-torch.txt`. PyTorch input needs `torch`, and loading a torchvision model by name also needs `torchvision`. Other runs do not need PyTorch.

- For your own model, use `--pytorch package.module:name`. Here `name` is a `torch.nn.Module` or a class or function that returns one when called without arguments.
- Use `--input-size C,H,W` to change the default input shape of `3,224,224`. Leave out the batch dimension.
- Use either `--pytorch` or `-t`. Giving both is an error. Omitting both selects the default topology file.

To write the topology file without running the simulator, pass the model name as the first argument.

```bash
python3 -m scalesim.torch_to_topo resnet18 -p topologies/custom
```

You can also pass a model directly from Python.

```python
from scalesim.torch_to_topo import write_topology
write_topology(model, "my_model.csv", input_size=(3, 224, 224))
```

For other inputs, pass a tensor or a tuple of tensors as `example_input`.

The converter records 1-D and 2-D convolutions, fully connected layers and matrix multiplications in execution order, whether called as `torch.nn` layers, functions or with `@`. Attention produces one pair of matrix multiplication rows per query head. Because SCALE-Sim convolutions have no padding, the IFMAP dimensions include the padding the layer reads so that output sizes and MAC counts match PyTorch.

**Limits**

- The converter lists operations the topology format cannot represent, including transposed convolutions, 3-D convolutions, recurrent layers, `einsum`, `tensordot` and bilinear layers.
- If a convolution uses different strides in the two directions, conversion stops with an error naming the layer.
- For dilated convolutions, the MAC count is correct but the area read is not modeled.

See [scalesim/torch_to_topo.py](scalesim/torch_to_topo.py) for details. For models with other operations, see [StableHLO (`.mlir`) input](topologies/stablehlo/README.md).

### Output

Here is an example output dumped to stdout when running Yolo Tiny (whose configuration is in yolo_tiny.csv):
![screen_out](https://github.com/scalesim-project/scale-sim-v2/blob/doc/anand/readme/documentation/resources/output.png "std_out")

The simulator always writes summary logs to `./results/<run_name>/`. Use `-p <custom_output_directory>` to specify a different output directory.
There are four summary logs:

* COMPUTE_REPORT.csv: Layer wise logs for compute cycles, stalls, utilization percentages etc. `Total Cycles` now gives the number of cycles for the layer. In 3.0.0 it gave the index of the last cycle, one less than the cycle count.
* BANDWIDTH_REPORT.csv: Layer wise information about average and maximum bandwidths for each operand when accessing SRAM and DRAM. In `CALC` mode, `Avg OFMAP DRAM BW` is the smallest OFMAP DRAM bandwidth at which the layer runs without stalls, while in `USER` mode it is the average over the DRAM writes.
* DETAILED_ACCESS_REPORT.csv: Layer wise information about number of accesses and access cycles for each operand for SRAM and DRAM.
* TIME_REPORT.csv: Layer wise time estimations in microseconds, calculated using the configured linear model (TPUv4 or TPUv6e) based on compute cycles and spatiotemporal dimensions.

With `-s Y`, SCALE-Sim also writes cycle-accurate SRAM and DRAM traces to `<outputs_dir>/<run_name>/layer<N>/`, for example `./results/<run_name>/layer0/`.

Without trace saving, the run ends with `Traces were not saved. Use -s Y to save them.` Trace files from earlier runs in the same output directory are left in place.

## Advanced Features

### *Using Multi-core feature*

SCALE-Sim v3 introduces **multi-core simulation capabilities** to address the limitations of its predecessor, SCALE-Sim v2, which could only model single-core systolic arrays. This feature allows comprehensive modeling of modern AI accelerators equipped with multiple tensor cores, enabling researchers to simulate advanced workloads and optimize performance.

The multi-core simulator (Krittika) is now in `multi-core/` in this repository. Running `pip3 install -e .` in the repository root installs both `scalesim` and `krittika`. Launch the simulator with `python3 -m krittika`. Activation layers (`relu`, `tanh`, `batch_norm`, `softmax`) run on vector cores. For detailed setup and usage instructions, refer to [multi-core/README.md](multi-core/README.md).

### *Using Sparsity feature*

SCALE-Sim v3 introduces advanced support for layer-wise and row-wise sparsity. For detailed information about sparsity features and usage, refer to the ```README_Sparsity.md``` file.

Key features include:
- Layer-wise sparsity with customizable configurations
- Row-wise sparsity with N:M ratio support
- Support for different sparse representations (CSR, CSC, Blocked ELLPACK)
- Detailed sparsity reports and metrics

### *Using Ramulator feature*

SCALE-sim v3 integrates a detailed memory model with the systolic array computation. Users can evaluate:
- Stall cycles due to data load from memory
- Bank conflicts
- Different memory types (DDR3, DDR4, etc.)
- Various memory configurations (channels, rows, etc.)

For detailed setup and usage instructions, refer to the ```README_ramulator.md``` file.

### *Using Accelergy feature*

SCALE-Sim v3 integrates with Accelergy for energy and power estimation. The Accelergy flow is now in the main branch. This feature allows:
- Energy estimation of systolic array architectures
- Power analysis
- Integration with CACTI and Aladdin plugins for accurate estimation

For setup and usage instructions, refer to [README_accelergy.md](README_accelergy.md).

### *Using TPU latency models and StableHLO input*

SCALE-Sim converts compute cycles into time using latency models calibrated on TPUs. Select the model with `TimeLinearModel` in `[run_presets]`. The latency models need no extra packages.

You can pass a StableHLO (`.mlir`) file as the topology. Reading these files requires `jax` and `jaxlib`, which you can install with `pip3 install -r requirements-tpu.txt`.

```bash
python3 -m scalesim.scale -c configs/tpuv4.cfg -t topologies/stablehlo/mixed_ops_example.mlir -p <output dir>
```

SCALE-Sim simulates convolutions and matrix multiplications and uses per-operator latency models for other operators such as activations. The report lists operators without a model, such as pooling (`reduce_window`), and counts their time as 0.

For details, see [topologies/stablehlo/README.md](topologies/stablehlo/README.md) and [scalesim/latency_model/linear_model/README.md](scalesim/latency_model/linear_model/README.md).

### *Using Layout feature*

SCALE-Sim v3 supports advanced memory layout configurations for on-chip buffers. The layout feature enables:

- **Custom Data Organization**: Specify different data layouts for ifmap and filter tensors
- **Bank Conflict Evaluation**: Model realistic memory access patterns and bank conflicts
- **Multi-bank Support**: Configure number of memory banks and ports per bank
- **Layout Specification**: Define layouts through three key parameters:
  - `intraline_factor`: Specifies elements per line for each dimension
  - `intraline_order`: Controls dimension ordering within a line
  - `interline_order`: Controls dimension ordering across lines

Use the `[layout]` section of the config file to configure the on-chip SRAM buffers.

- `IfmapCustomLayout` / `FilterCustomLayout` enable custom layouts in `USER` bandwidth mode.
- `IfmapSRAMBankNum` / `FilterSRAMBankNum` set the number of banks.
- `IfmapSRAMBankPort` / `FilterSRAMBankPort` set the number of ports per bank.
- `IfmapSRAMBankBandwidth` / `FilterSRAMBankBandwidth` set the number of words in one SRAM line across all banks. This must be a multiple of the number of banks.

`Bandwidth` in `[architecture_presets]` sets the DRAM bandwidth for every operand. Pass the layout CSV file with `-l`. It contains one row per layer in the order of the topology file.

For detailed information about layout features and usage, refer to [README_layout.md](README_layout.md).

## Detailed Documentation

Detailed documentation about the tool can be found **here (TBD)**. You can refer to the SCALE-Sim v3 paper (to be published at ISPASS'25):

Raj, R., Banerjee, S., Chandra, N., Wan, Z., Tong, J., Samajdhar, A., & Krishna, T.; **"SCALE-Sim v3: A modular cycle-accurate systolic accelerator simulator for end-to-end system analysis."** arXiv preprint arXiv:2504.15377 (2025) [\[pdf\]](https://ieeexplore.ieee.org/document/11096402)

We also recommend referring to the following papers for previous versions of SCALE-Sim.

[1] Samajdar, A., Joseph, J. M., Zhu, Y., Whatmough, P., Mattina, M., & Krishna, T.; **"A systematic methodology for characterizing scalability of DNN accelerators using SCALE-sim"**. In 2020 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS). [\[pdf\]](https://ieeexplore.ieee.org/document/9238602)

[2] Samajdar, A., Zhu, Y., Whatmough, P., Mattina, M., & Krishna, T.;  **"Scale-sim: Systolic cnn accelerator simulator."** arXiv preprint arXiv:1811.02883 (2018). [\[pdf\]](https://arxiv.org/abs/1811.02883)



## Citing this work

If you found this tool useful, please use the following bibtex to cite us

```
@inproceedings{raj2025scale,
  title={SCALE-Sim v3: A modular cycle-accurate systolic accelerator simulator for end-to-end system analysis},
  author={Raj, Ritik and Banerjee, Sarbartha and Chandra, Nikhil and Wan, Zishen and Tong, Jianming and Samajdhar, Ananda and Krishna, Tushar},
  booktitle={2025 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)},
  pages={186--200},
  year={2025},
  organization={IEEE}
}

@inproceedings{samajdar2020systematic,
  title={A systematic methodology for characterizing scalability of DNN accelerators using SCALE-sim},
  author={Samajdar, Ananda and Joseph, Jan Moritz and Zhu, Yuhao and Whatmough, Paul and Mattina, Matthew and Krishna, Tushar},
  booktitle={2020 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)},
  pages={58--68},
  year={2020},
  organization={IEEE}
}

@article{samajdar2018scale,
  title={SCALE-Sim: Systolic CNN Accelerator Simulator},
  author={Samajdar, Ananda and Zhu, Yuhao and Whatmough, Paul and Mattina, Matthew and Krishna, Tushar},
  journal={arXiv preprint arXiv:1811.02883},
  year={2018}
}

```

## Contributing to the project

We are happy for your contributions and would love to merge new features into our stable codebase. To ensure continuity within the project, please consider the following workflow.

When contributing to this repository, please first discuss the change you wish to make via issue,
email, or any other method with the owners of this repository before making a change.

### Pull Request Process

1. Ensure any install or build dependencies are removed before the end of the layer when doing a
   build. Please do not commit temporary files to the repo.
2. Update the documentation in the documentation/-folder with details of changes to the interface, this includes new environment
   variables, exposed ports, useful file locations and container parameters.
3. Add a tutorial how to use your new feature in form of a jupyter notebook to the documentation, as well. This makes sure that others can use your code!
4. Add test cases to our unit test system for your contribution. See [test/README.md](test/README.md).
5. Increase the version numbers in any example's files and the README.md to the new version that this
   Pull Request would represent. The versioning scheme we use is [SemVer](http://semver.org/). Add your changes to the CHANGELOG.md. Address the issue numbers that you are solving.
6. You may merge the Pull Request in once you have the sign-off of two other developers, or if you
   do not have permission to do that, you may request the second reviewer to merge it for you.


## Developers

Dev/Maintainer:
* Ritik Raj (@ritikraj7)


Advisors
* Ananda Samajdar (@AnandS09)
* Tushar Krishna

v3 Contributers/Collaborators
* Sarbartha Banerjee - Ramulator feature (@iamsarbartha)
* Nikhil Chandra - Sparsity feature (@NikhilChandraNcbs)
* Zishen Wan - Accelergy feature (@zishenwan)
* Jianming Tong - SRAM Layout feature (@JianmingTONG)


v2 Contributers/Collaborators
* Jan Moritz Joseph (@jmjos)
* Yuhao Zhu
* Paul Whatmough
* Vineet Nadella
* Sachit Kuhar


