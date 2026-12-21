"""
Command line of the multi-core simulator (Krittika):

    python3 -m krittika -c <config file> -t <topology file> [-p <partition file>] [-o <output dir>]

Reports are written to <output dir>/traces/. See multi-core/README.md.
"""

import argparse
import os

from krittika.simulator import Simulator

# The multi-core folder of a source checkout, which holds the example inputs
EXAMPLES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def str_to_bool(text):
    """True/False for command-line values such as True, false, yes, 0."""
    value = str(text).strip().lower()
    if value in ('true', 't', 'yes', 'y', '1'):
        return True
    if value in ('false', 'f', 'no', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f"expected True or False, got '{text}'")


def main(argv=None):
    """
        Input parameters:
        -t : Path to topology file
        -c : Path to config file
        -p : Path to partition file (Not needed if partition mode is auto)
        -o : Path to log dump directory
        --verbose: Verbosity of the run (Default: True)
        --savetrace: If True then saves the traces (Default: False)
    """
    parser = argparse.ArgumentParser(description='Krittika: multi-core ML accelerator simulator')

    parser.add_argument('-t', metavar='Topology file', type=str,
                        default=os.path.join(EXAMPLES_DIR, 'topologies', 'test.csv'),
                        help='Path to the topology CSV file'
                        )

    parser.add_argument('-c', metavar='Config file', type=str,
                        default=os.path.join(EXAMPLES_DIR, 'configs', 'krittika.cfg'),
                        help='Path to the config file'
                        )

    parser.add_argument('-p', metavar='Partition file', type=str,
                        default=os.path.join(EXAMPLES_DIR, 'partitions', 'temp_part.csv'),
                        help='Path to the partition file (used when partition strategy = USER)'
                        )

    parser.add_argument('-o', metavar='Top path', type=str,
                        default='./test_run_outputs',
                        help='Path to the log dump directory'
                        )

    parser.add_argument('--verbose', metavar='Verbosity', type=str_to_bool,
                        default=True,
                        help='Flag to change the verbosity of the run (True/False)'
                        )

    parser.add_argument('--savetrace', metavar='Save traces', type=str_to_bool,
                        default=False,
                        help='Flag to indicate if the traces should be saved (True/False)'
                        )

    args = parser.parse_args(argv)

    krittika = Simulator()
    krittika.set_params(
        config_filename=args.c,
        workload_filename=args.t,
        custom_partition_filename=args.p,
        reports_dir_path=args.o,
        verbose=args.verbose,
        save_traces=args.savetrace
    )

    krittika.run()

    print('Krittika Run Done')
    return krittika


if __name__ == '__main__':
    main()
