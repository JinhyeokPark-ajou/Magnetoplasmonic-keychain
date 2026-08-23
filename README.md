# Magnetoplasmonic Keychains

Supplementary code for **"Magnetoplasmonic keychains for multiplexed
polarization-encoded tags"**.

This repository provides the computational workflow for simulating and decoding plasmonic tags. It includes magnetic-field calculations for eight-magnet configurations, conversion of the simulated fields into polarization-dependent plasmonic color patterns and plasmonic tags, and a deep-learning network for recovering the eight-magnet configuration from full tags or subsets of observed pixels. A training script, an inference API, and a documented procedure for reproducing the performance figures are also provided.
The model supports decoding from partial observations, so a tag can be
decoded even when only a subset of pixels is observed.

## Subsystems

- [`magnetoplasmonic/simulation/`](magnetoplasmonic/simulation/README.md) — the `magpylib`-based physics: turns an eight-magnet configuration into magnetic-field maps, plasmonic color patterns, plasmonic tag images, and the synthetic training data.
- [`magnetoplasmonic/decoder/`](magnetoplasmonic/decoder/README.md) — the `torch`-based deep-learning network: recovers the eight-magnet configuration from a full tag or a subset of observed pixels, plus training and inference.

## Orientation states of eight magnets

| Code | Meaning |
|------|---------|
| I | Inward |
| O | Outward |
| L | Left |
| R | Right |
| N | Normal |
| B | Blank |

A global flip (I<->O together with L<->R) produces an equivalent MP orientation pattern and is therefore counted as correct, except for magnetic configurations containing N, where the flipped states are distinguishable.

## Installation

```bash
pip install -e .
```

The `-e` is required: the package resolves `templates/` and `configs/` relative
to your clone, so a non-editable install would not find them.

or with conda:

```bash
conda env create -f environment.yml
conda activate mpk
pip install -e .
```

If `python` is not on your PATH, substitute `python3` in the commands below.

The released results were produced with Python 3.10.12, PyTorch 2.4.0, and a
CUDA-capable GPU.

### Windows

Two extra steps are needed on Windows.

The `torch` wheel published on PyPI is CPU-only, so `torch.cuda.is_available()`
returns `False` even on a machine with an NVIDIA GPU. To use the GPU, reinstall
the CUDA build after `pip install -e .`:

```bash
pip install torch==2.4.0 torchvision==0.19.0 \
  --index-url https://download.pytorch.org/whl/cu121
```

PyTorch 2.4.0 also looks for `libomp140.x86_64.dll`, which current Windows
installations no longer ship, and fails to import with
`OSError: [WinError 126] ... fbgemm.dll`. PyTorch bundles a compatible OpenMP
runtime, so copying it under the expected name resolves this:

```bash
python -c "import torch,os,shutil;d=os.path.join(os.path.dirname(torch.__file__),'lib');shutil.copy(os.path.join(d,'libiomp5md.dll'),os.path.join(d,'libomp140.x86_64.dll'))"
```

## Where commands run and where output lands

- Repository assets (`templates/`, `configs/`) resolve against the clone, so `scripts/*.py` entry points work from any directory.
- Paths you pass in (e.g. `examples/...`, `weights/...` in the snippets) are relative to where you run Python — run from the repository root.
- Generated output (`outputs/`, `attn_maps/`, `inference_results.png`, `runs/`, `data/`, training's `weights/<EXPERIMENT_NAME>/`, `magnet_inverse.db`) lands relative to the working directory.
- `scripts/download_weights.py` stores the checkpoint inside the repository at `weights/` unless `--dest` overrides it.
- `scripts/train.py` reads its dataset from `data/` relative to the working directory, so it is not fully location-independent.

## What is where

Two subsystems, documented separately: `magnetoplasmonic/simulation/`
(magpylib physics) and `magnetoplasmonic/decoder/` (torch). Runnable entry
points are in `scripts/`.

Assets that are not self-explanatory:

- `examples/` — 19 sample tags, **each filename is its ground-truth magnetic configuration**
- `templates/holes_only.png` — alpha-channel source for grid auto-detection
- `templates/hex_template.npz` — cached 60-pixel centre coordinates
- `configs/best_model.json` — hyperparameters of the released checkpoint

## Citation

Supplementary code for "Magnetoplasmonic keychains for multiplexed
polarization-encoded tags." DOI to follow.

## License

This code is released under the MIT License. See [LICENSE](LICENSE) for the full text.
