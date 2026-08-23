import os
# Enable the MPS fallback (ops unsupported on Mac MPS automatically fall back to CPU).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import math
import json
import random
from dataclasses import dataclass

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import torch

from .model import MagnetInverseNet
from .data import get_inference_transform, compute_cell_label_map
from .hexgrid import prepare_centers_for_image_path
from .visualize import visualize_attention_per_magnet

# Add Mac MPS support.
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")  # Mac M1/M2/M3
else:
    DEVICE = torch.device("cpu")

IDX_TO_CHAR = {0: 'I', 1: 'L', 2: 'O', 3: 'R', 4: 'N', 5: 'B'}

FLIP_DICT = {
    'I': 'O',
    'O': 'I',
    'L': 'R',
    'R': 'L',
    'N': 'N',
    'B': 'B',
}

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_load_pil(path: str, bg_color: tuple = (255, 255, 255)) -> Image.Image:
    """Fill a transparent PNG background with the given colour and convert to RGB."""
    img = Image.open(path)
    if img.mode == "RGBA":
        background = Image.new("RGB", img.size, bg_color)
        background.paste(img, mask=img.split()[3])
        return background
    return img.convert("RGB")


def decode_prediction(logits: torch.Tensor) -> str:
    """logits: (1,8,6) -> 'ILOR...'"""
    preds = logits.argmax(dim=2).squeeze(0).tolist()
    return "".join([IDX_TO_CHAR[p] for p in preds])


def load_model_from_weight(weight_path: str, device: torch.device = DEVICE):
    """Read the _config.json sharing weight_path's prefix, build the model, then load the weights."""
    prefix, _ = os.path.splitext(weight_path)
    config_path = prefix + "_config.json"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config JSON not found: {config_path}")

    with open(config_path, "r") as f:
        config = json.load(f)

    print("Loaded config:", config)

    print("Using MagnetInverseNet (full image CNN)")
    model = MagnetInverseNet(
        num_cells=config["num_cells"],
        num_magnets=config["num_magnets"],
        num_orientations=config["num_orientations"],
        hidden_dim=config["hidden_dim"],
        self_layers=config["self_layers"],
        cross_heads=config["cross_heads"],
        dropout=config.get("dropout", 0.1),
        backbone_name=config.get("backbone", "resnet18"),
    ).to(device)

    model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
    model.eval()
    return model, config


def judge_prediction(pred_str: str, gt_str: str):
    """Compare a predicted string against ground truth, applying flip equivalence."""
    has_no_N = all(c != 'N' for c in gt_str)
    flipped_gt = ''.join(FLIP_DICT.get(c, c) for c in gt_str)

    if pred_str == gt_str:
        return dict(correct=True, exact=True, flip_eq=False, flip_allowed=has_no_N, flipped_gt=flipped_gt)
    if has_no_N and (pred_str == flipped_gt):
        return dict(correct=True, exact=False, flip_eq=True, flip_allowed=has_no_N, flipped_gt=flipped_gt)
    return dict(correct=False, exact=False, flip_eq=False, flip_allowed=has_no_N, flipped_gt=flipped_gt)


def make_cell_mask(num_cells: int, visible_ids: list[int], device: torch.device = DEVICE):
    mask = torch.zeros(1, num_cells, dtype=torch.bool, device=device)
    if visible_ids:
        idx = torch.tensor(visible_ids, device=device, dtype=torch.long)
        mask[0, idx] = True
    return mask


@dataclass
class InferResult:
    pred_str: str
    gt_str: str | None
    judge: dict | None
    logits: torch.Tensor
    attn_weights: torch.Tensor | None
    centers_sorted: np.ndarray
    centers_norm: torch.Tensor
    cell_mask: torch.Tensor | None


class MagnetInferenceEngine:
    """Inference engine reusable from either a script or a CLI."""

    def __init__(self, device: torch.device = DEVICE, seed: int = DEFAULT_SEED):
        self.device = device
        self.seed = seed
        set_seed(seed)
        self.model = None
        self.config = None
        self.tf = get_inference_transform()

    def load(self, weight_path: str):
        self.model, self.config = load_model_from_weight(weight_path, device=self.device)
        return self.model, self.config

    @property
    def num_cells(self):
        if self.config is None:
            return 60
        return int(self.config.get("num_cells", 60))

    def infer_image(
        self,
        img_path: str,
        visible_ids: list[int] | None = None,
        random_mask: bool = False,
        min_visible_cells: int = 20,
        cell_radius: int = 12,
        return_attn: bool = True,
    ) -> InferResult:
        if self.model is None or self.config is None:
            raise RuntimeError("Model is not loaded. Call engine.load(weight_path) first.")

        img_pil = safe_load_pil(img_path)
        img_tensor = self.tf(img_pil).unsqueeze(0).to(self.device)

        centers_sorted, centers_norm, orig_H, orig_W = prepare_centers_for_image_path(
            img_path,
            expected_n=self.num_cells,
            out_H=224,
            out_W=224,
            device=self.device
        )
        if centers_sorted is None or len(centers_sorted) == 0 or centers_norm is None:
            raise RuntimeError("Hexagon detection failed")

        cell_mask = None
        cell_label_map = None
        if random_mask:
            visible = min_visible_cells
            perm = torch.randperm(self.num_cells, device=self.device)[:visible]
            cell_mask = torch.zeros(1, self.num_cells, dtype=torch.bool, device=self.device)
            cell_mask[0, perm] = True
        elif visible_ids is not None:
            cell_mask = make_cell_mask(self.num_cells, visible_ids, device=self.device)
        else:
            # Training always masks the image, which also zeroes the
            # background outside every pixel. Defaulting to "all pixels
            # visible" keeps inference in the distribution the model saw.
            cell_mask = torch.ones(1, self.num_cells, dtype=torch.bool, device=self.device)

        # When masking is used, compute cell_label_map (the same hexagonal masking used in training).
        if cell_mask is not None:
            cell_id_map = compute_cell_label_map(img_path)
            if cell_id_map is not None:
                # Resize to 224x224.
                cell_id_map = cv2.resize(
                    cell_id_map, (224, 224), interpolation=cv2.INTER_NEAREST
                )
                cell_label_map = torch.from_numpy(cell_id_map).long().unsqueeze(0).to(self.device)

        with torch.no_grad():
            if return_attn:
                logits, attn_weights = self.model(
                    img_tensor,
                    centers_norm,
                    return_attn=True,
                    cell_mask=cell_mask,
                    cell_radius=cell_radius,
                    cell_label_map=cell_label_map,
                )
            else:
                logits = self.model(
                    img_tensor, centers_norm, return_attn=False,
                    cell_mask=cell_mask, cell_radius=cell_radius, cell_label_map=cell_label_map
                )
                attn_weights = None

        pred_str = decode_prediction(logits)
        gt_str = None
        judge = None
        base = os.path.basename(img_path)
        if len(base) >= 8:
            gt_str = base[:8]
            judge = judge_prediction(pred_str, gt_str)

        return InferResult(
            pred_str=pred_str,
            gt_str=gt_str,
            judge=judge,
            logits=logits,
            attn_weights=attn_weights,
            centers_sorted=centers_sorted,
            centers_norm=centers_norm,
            cell_mask=cell_mask
        )

    def monte_carlo(
        self,
        img_path: str,
        n_visible: int = 20,
        m_trials: int = 100,
        seed: int | None = None,
    ):
        """Estimate accuracy by repeating n random-visible trials m times on the same image."""
        if seed is not None:
            set_seed(seed)

        total = 0
        exact = 0
        flip = 0

        base = os.path.basename(img_path)
        gt_str = base[:8] if len(base) >= 8 else None

        for _ in range(m_trials):
            ids = random.sample(range(self.num_cells), k=min(n_visible, self.num_cells))
            res = self.infer_image(img_path, visible_ids=ids, random_mask=False, return_attn=False)
            if gt_str is None or res.gt_str is None or res.judge is None:
                continue
            total += 1
            if res.judge["correct"]:
                if res.judge["exact"]:
                    exact += 1
                elif res.judge["flip_eq"]:
                    flip += 1

        acc = (exact + flip) / total * 100.0 if total > 0 else 0.0
        return dict(total=total, exact=exact, flip=flip, acc=acc)

    def run_folder(
        self,
        test_dir: str,
        limit: int | None = None,
        random_mask: bool = False,
        min_visible_cells: int = 20,
        cell_radius: int = 12,
        visible_ids: list[int] | None = None,
        save_grid_path: str = "inference_results.png",
        save_attn_dir: str | None = "attn_maps",
    ):
        """Run inference over every PNG in a folder and save a summary grid."""
        if self.model is None or self.config is None:
            raise RuntimeError("Model is not loaded. Call engine.load(weight_path) first.")

        files = sorted([f for f in os.listdir(test_dir) if f.endswith(".png")])
        if limit is not None:
            files = files[:limit]

        n = len(files)
        if n == 0:
            raise RuntimeError("No test PNG files found.")

        max_cols = 5
        rows = math.ceil(n / max_cols)
        plt.figure(figsize=(15, 4 * rows))

        results = []
        exact_correct_count = 0
        flip_correct_count = 0

        for i, fname in enumerate(files):
            path = os.path.join(test_dir, fname)
            res = self.infer_image(
                path,
                visible_ids=visible_ids,
                random_mask=random_mask,
                min_visible_cells=min_visible_cells,
                cell_radius=cell_radius,
                return_attn=True
            )

            if res.gt_str is not None and res.judge is not None:
                if res.judge["exact"]:
                    exact_correct_count += 1
                    results.append(True)
                elif res.judge["flip_eq"]:
                    flip_correct_count += 1
                    results.append(True)
                else:
                    results.append(False)

            # Save attention.
            if save_attn_dir and res.attn_weights is not None:
                sample_attn = res.attn_weights[0]  # (heads,8,N)
                save_prefix = os.path.splitext(fname)[0]
                visualize_attention_per_magnet(
                    safe_load_pil(path),
                    res.centers_norm,
                    sample_attn,
                    save_prefix,
                    out_dir=save_attn_dir,
                    cell_mask=res.cell_mask
                )

            # grid subplot
            ax = plt.subplot(rows, max_cols, i + 1)
            img_pil = safe_load_pil(path)
            ax.imshow(img_pil)

            if res.judge is None:
                color = "red"
                title = f"Pred:{res.pred_str}"
            else:
                if res.judge["exact"]:
                    color = "green"
                elif res.judge["flip_eq"]:
                    color = "blue"
                else:
                    color = "red"
                title = f"GT:{res.gt_str}\nPred:{res.pred_str}"

            ax.set_title(title, color=color)
            ax.axis('off')

        plt.tight_layout()
        plt.savefig(save_grid_path, dpi=150)
        plt.close()

        total = len(results)
        total_correct = sum(results) if results else 0
        acc = total_correct / total * 100.0 if total > 0 else 0.0

        return dict(
            save_grid_path=save_grid_path,
            total=total,
            correct=total_correct,
            acc=acc,
            exact=exact_correct_count,
            flip=flip_correct_count,
        )
