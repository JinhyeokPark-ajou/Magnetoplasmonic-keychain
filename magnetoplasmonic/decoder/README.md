# Decoder

This subsystem (`magnetoplasmonic/decoder/`, built on `torch`) recovers an
eight-magnet configuration from a full tag or a subset of observed pixels, using a network
trained on the simulated data produced by the
[simulation subsystem](../simulation/README.md). Commands below are run from
the repository root; see the [top-level README](../../README.md) for
installation and general notes on where output lands.

## Pretrained weights

The checkpoint is distributed as a release asset so that cloning stays
fast:

```bash
python scripts/download_weights.py
```

This writes `weights/mpk_best.pth` and the matching
`weights/mpk_best_config.json`.

## Inference

```python
from magnetoplasmonic.decoder.infer import MagnetInferenceEngine

engine = MagnetInferenceEngine()
engine.load("weights/mpk_best.pth")

# Single image
result = engine.infer_image("examples/BBLRINNL.png")
print(result.pred_str)          # -> "BBLRINNL"

# A whole folder
stats = engine.run_folder("examples/")
print(f"{stats['acc']:.1f}%")
```

The first run downloads torchvision's ImageNet ResNet-34 weights (~83 MB).
They are fully replaced by the checkpoint and do not affect results, but the
download means the first inference needs network access.

By default `run_folder` writes a summary grid image (`save_grid_path`,
default `"inference_results.png"`) and a per-magnet attention map PNG for
every image (`save_attn_dir`, default `"attn_maps"`) into the current
working directory. Pass `save_grid_path`/`save_attn_dir` to change where
these go, or `save_attn_dir=None` to skip the attention maps.

By default, all 60 pixels are treated as observed. To model a partial observation, pass the subset of observed pixels:

```python
result = engine.infer_image("examples/BBLRINNL.png", visible_ids=[0, 3, 7, 12, 19])
```

## Performance

Measured on the 19 tags in `examples/`, varying how many of the 60 pixels are visible. Each tag is evaluated over 20 random visible-pixel subsets per row (the 60-pixel row has only one subset):

| Visible pixels | Accuracy |
|---------------|----------|
| 60 | 100.0% |
| 40 | 99.7% |
| 30 | 99.5% |
| 20 | 93.4% |
| 15 | 87.4% |
| 10 | 57.9% |

> These figures are measured on the 19 tags bundled in examples/. They are not the decoding threshold reported in the paper. The paper's threshold was evaluated on 120,000 simulated tags and was defined as the minimum number of observed pixels required to exceed 95% identification accuracy, so the two results are not directly comparable.

Accuracy is the fraction of trials in which the predicted eight-magnet configuration is counted as correct, including the globally flipped equivalent where applicable. To reproduce these figures:

```python
import glob, os, random
from magnetoplasmonic.decoder.infer import MagnetInferenceEngine, FLIP_DICT

engine = MagnetInferenceEngine()
engine.load("weights/mpk_best.pth")
files = sorted(glob.glob("examples/*.png"))

def correct(pred, gt):
    if pred == gt:
        return True
    if any(c == "N" for c in gt):        # flip is distinguishable, so not allowed
        return False
    return pred == "".join(FLIP_DICT.get(c, c) for c in gt)

random.seed(0)
for k in [60, 40, 30, 20, 15, 10]:
    hits = trials = 0
    for path in files:
        gt = os.path.basename(path).split(".")[0]
        for _ in range(1 if k == 60 else 20):
            visible = sorted(random.sample(range(60), k))
            pred = engine.infer_image(path, visible_ids=visible, return_attn=False).pred_str
            hits += correct(pred, gt)
            trials += 1
    print(f"{k:2d} pixels: {hits / trials * 100:.1f}%")
```

The decoding threshold reported in the paper was evaluated on a larger simulated evaluation set of 120,000 tags that is not distributed with this repository; an equivalent dataset can be generated with `scripts/generate_data.py` (see the [simulation docs](../simulation/README.md#synthetic-training-data-generation)).

## Model

`MagnetInverseNet` (21.6M parameters):

1. A ResNet-34 backbone extracts a feature map from the full tag image.
2. Features are sampled at the 60 sensor-pixel centres, giving one token per pixel.
3. Self-attention lets the sensor tokens exchange information.
4. Eight learned magnet queries aggregate the sensor tokens by cross-attention.
5. A linear head predicts one of six states for each magnet position.

Pixels that are not visible are masked out of the image before the backbone
runs, which is how the network learns to cope with partial observations.

## Training

Run `scripts/generate_data.py` first (see the [simulation
docs](../simulation/README.md#synthetic-training-data-generation)) — training
reads its input from `data/`, which that step creates.

Training splits the generated dataset by UID into 80% train and 20%
validation, so a dataset of *N* images trains on roughly 0.8*N* of them.

```bash
python scripts/train.py
```

By default this runs a 30-trial Optuna hyperparameter search
(`USE_OPTUNA = True` in `magnetoplasmonic/decoder/train.py`); set
`USE_OPTUNA = False` at the top of that file to perform a single training run
instead.

Hyperparameters and the Optuna search settings are configured at the top of
`magnetoplasmonic/decoder/train.py`. Training progress can be followed with
`tensorboard --logdir=runs/`.

The released checkpoint's hyperparameters are recorded in
`configs/best_model.json`.
