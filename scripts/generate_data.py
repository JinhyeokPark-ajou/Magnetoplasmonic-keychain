#!/usr/bin/env python
"""Generate the synthetic training set.

Images are written to ``data/`` relative to the current working directory.
Generation settings live in ``magnetoplasmonic/simulation/dataset.py``.
"""
from magnetoplasmonic.simulation.dataset import main

if __name__ == "__main__":
    main()
