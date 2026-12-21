"""
Launcher for the multi-core simulator from a source checkout:

    python3 krittika-sim.py -c <config file> -t <topology file>

Same command line as "python3 -m krittika" (see krittika_sim.py).
"""

import os
import sys

# Run as a script, Python puts this folder on the import path instead of its parent
# (which holds the krittika package) and the repository root (which holds scalesim).
MULTI_CORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in (os.path.dirname(MULTI_CORE_DIR), MULTI_CORE_DIR):
    if folder not in sys.path:
        sys.path.insert(0, folder)

from krittika.krittika_sim import main  # pylint: disable=wrong-import-position

if __name__ == '__main__':
    main()
