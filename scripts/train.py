#!/usr/bin/env python
"""Train the tag readout network.

Reads its dataset from ``data/`` and writes TensorBoard logs to ``runs/``,
both relative to the current working directory. Hyperparameters and the
Optuna search settings are configured at the top of
``magnetoplasmonic/decoder/train.py``.
"""
from magnetoplasmonic.decoder.train import main

if __name__ == "__main__":
    main()
