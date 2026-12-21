"""
Launcher for running SCALE-Sim from the repository root:

    python3 scale.py -c <config file> -t <topology file> -p <output dir>

It is the same command line as "python3 -m scalesim.scale" (see scalesim/scale.py).
"""

from scalesim.scale import main

if __name__ == '__main__':
    main()
