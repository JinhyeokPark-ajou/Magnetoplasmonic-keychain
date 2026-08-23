#!/usr/bin/env python
"""Simulate the magnetic field and plasmonic patterns for an eight-character key.

Outputs are written to ``outputs/<KEY>/`` relative to the current working
directory. Run ``python scripts/simulate.py --help`` for all options.
"""
from magnetoplasmonic.simulation.cli import main

if __name__ == "__main__":
    main()
