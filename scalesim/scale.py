"""
This file is the main script for running SCALE-Sim with the given topology and configuration files.
It handles argument parsing and execution.

Now supports StableHLO MLIR files as input with non-compute operation latency prediction!
"""

import argparse
import os
import sys

# Allow "python3 scalesim/scale.py" in a checkout that is not installed: run as a script,
# Python puts the scalesim/ folder on the import path instead of the repository root.
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scalesim.scale_sim import scalesim  # pylint: disable=wrong-import-position

# Import StableHLO converter if available
try:
    from scalesim.stablehlo_converter import convert_mlir_if_needed
    STABLEHLO_AVAILABLE = True
except ImportError:
    STABLEHLO_AVAILABLE = False
    # Fallback if converter not available
    def convert_mlir_if_needed(topology_file, inp_type, logpath, config_file=None):
        return topology_file, inp_type, False


DEFAULT_TOPOLOGY = "./topologies/GEMM_mnk/test_mnk_input.csv"


def topology_from_pytorch_model(model_spec, input_size, logpath):
    """
    Write the topology file of a PyTorch model into the log dir and return its path.

    PyTorch is imported here only, so that every other run works without it. See
    scalesim/torch_to_topo.py for what `model_spec` can be and how a model becomes rows.
    """
    from scalesim import torch_to_topo  # pylint: disable=import-outside-toplevel
    try:
        size = tuple(int(dim) for dim in input_size.split(','))
    except ValueError:
        print(f"ERROR: --input-size takes whole numbers separated by commas, not "
              f"'{input_size}'", file=sys.stderr)
        sys.exit(1)

    file_name = model_spec.replace(':', '_').replace('.', '_') + '_topology.csv'
    target = os.path.join(logpath, file_name)
    try:
        model = torch_to_topo.load_model(model_spec)
        count, not_converted = torch_to_topo.write_topology(model, target, input_size=size)
    except (ImportError, ValueError, TypeError, AttributeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"PyTorch model '{model_spec}': wrote {count} layers to {target}")
    for kind, number in sorted(not_converted.items()):
        print(f"Not converted: {number} x {kind} (the topology format cannot express it)")
    return target


def main(argv=None):
    """Run SCALE-Sim from the command line (argv defaults to sys.argv[1:])."""
    parser = argparse.ArgumentParser(
        description="SCALE-Sim: Systolic CNN Accelerator Simulator\n"
                    "Supports StableHLO MLIR files as input.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic simulation with CSV topology
  python3 -m scalesim.scale -t topology.csv -c config.cfg

  # Simulate from StableHLO MLIR file (auto-converts and predicts non-compute latencies)
  python3 -m scalesim.scale -t model.mlir -c config.cfg

  # Simulate a PyTorch model: a torchvision model by name, or your own as package.module:name
  python3 -m scalesim.scale --pytorch resnet18 -c config.cfg
"""
    )
    parser.add_argument('-t', metavar='Topology file', type=str,
                        default=None,
                        help="Path to the topology file (.csv or .mlir) "
                             f"(default: {DEFAULT_TOPOLOGY})"
                        )
    parser.add_argument('--pytorch', metavar='model', type=str,
                        default='',
                        help="Simulate a PyTorch model in place of a topology file: a "
                             "torchvision model name (for example resnet18), or "
                             "package.module:name for your own torch.nn.Module. Its "
                             "topology file is written to the log dir. Needs PyTorch "
                             "(pip install -r requirements-torch.txt)"
                        )
    parser.add_argument('--input-size', metavar='C,H,W', type=str,
                        default='3,224,224',
                        help="With --pytorch: shape of one input of the model, without the batch "
                             "dimension (default: 3,224,224)"
                        )
    parser.add_argument('-l', metavar='Layout file', type=str,
                        default="./layouts/conv_nets/test.csv",
                        help="Path to the layout file"
                        )
    parser.add_argument('-c', metavar='Config file', type=str,
                        default="./configs/scale.cfg",
                        help="Path to the config file"
                        )
    parser.add_argument('-p', metavar='log dir', type=str,
                        default="./results/",
                        help="Path to log dir"
                        )
    parser.add_argument('-i', metavar='input type', type=str,
                        default="auto",
                        help="Type of input topology: gemm, conv, or auto (default: auto, "
                             "which reads the file as gemm unless its rows have the columns "
                             "of a convolution)"
                        )
    parser.add_argument('-s', metavar='save trace', type=str,
                        default="N",
                        help="Save the SRAM and DRAM traces: Y or N (default: N). They can "
                             "take many GB"
                        )
    parser.add_argument('-j', '--jobs', metavar='N', type=int,
                        default=1,
                        help="Simulate up to N layers at the same time, on N CPU cores; 0 for "
                             "all cores (default: 1). Each of them needs its own memory"
                        )
    parser.add_argument('-b', '--bypass', action='store_true',
                        help="Bypass the cycle-accurate compute simulation and use "
                             "the closed-form analytical cycle model (fast; emits "
                             "COMPUTE_REPORT.csv + TIME_REPORT.csv, no traces)"
                        )

    args = parser.parse_args(argv)
    if args.pytorch and args.t is not None:
        parser.error("give a topology file (-t) or a PyTorch model (--pytorch), not both")
    if args.jobs < 0:
        parser.error("-j takes a number of layers, or 0 for all CPU cores")
    topology = args.t if args.t is not None else DEFAULT_TOPOLOGY
    layout = args.l
    config = args.c
    logpath = args.p
    inp_type = args.i.lower()
    save_trace = args.s.upper()
    bypass_compute = args.bypass

    if args.pytorch:
        # One step: write the model's topology file, then simulate it
        topology = topology_from_pytorch_model(args.pytorch, args.input_size, logpath)
        inp_type = 'conv'

    # Convert MLIR file if needed (automatically handles non-compute operations)
    topology, inp_type, was_converted = convert_mlir_if_needed(
        topology,
        inp_type,
        logpath,
        config
    )
    
    # Determine input type. None: it is recognized from the topology file
    GEMM_INPUT = {'gemm': True, 'conv': False}.get(inp_type)

    if save_trace == 'Y':
        save_space = False
    else:
        save_space = True
   

    s = scalesim(save_disk_space=save_space,
                 verbose=True,
                 config=config,
                 topology=topology,
                 layout=layout,
                 input_type_gemm=GEMM_INPUT,
                 bypass_compute=bypass_compute,
                 jobs=args.jobs or os.cpu_count() or 1
                 )
    s.run_scale(top_path=logpath)
    if save_space and not bypass_compute:
        print("Traces were not saved. Use -s Y to save them.")

    # Consolidate compute + non-compute into one unified TIME_REPORT.csv in the
    # run's inner directory (no-op for plain CSV-topology runs).
    try:
        from scalesim.total_time_report import write_total_time_report
        run_dir = os.path.join(logpath, s.config.get_run_name())
        generation = s.config.get_time_linear_model()
        if write_total_time_report(logpath, run_dir, generation=generation):
            print(f"Unified time report: {os.path.join(run_dir, 'TIME_REPORT.csv')}")
    except Exception as e:
        print(f"Warning: could not write unified time report: {e}")

    return s


if __name__ == '__main__':
    main()
