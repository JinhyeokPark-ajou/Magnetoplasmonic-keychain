import os
import json
import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.amp import autocast, GradScaler

# cuDNN optimisation (auto-selects the best algorithm when the input size is fixed).
torch.backends.cudnn.benchmark = True

from tqdm import tqdm
import optuna

from .model import MagnetInverseNet
from .data import MagnetDataset, get_fast_transforms, GPUAugmentation
from .hexgrid import normalize_centers, load_or_build_template

SEED = 42

# ─────────────────── Experiment name / paths ───────────────────
EXPERIMENT_NAME = "v2_aug"  # experiment name (used as the folder name)
WEIGHTS_DIR = f"./weights/{EXPERIMENT_NAME}"  # weights output folder
RUNS_DIR = f"./runs/{EXPERIMENT_NAME}"        # TensorBoard log folder
DATA_DIR = "./data"                           # training data folder

# ─────────────────── Optuna settings ───────────────────
USE_OPTUNA = True                             # True: Optuna search, False: single training run
OPTUNA_DB = "sqlite:///magnet_inverse.db"
STUDY_NAME = f"magnet_inverse_{EXPERIMENT_NAME}"  # for a new experiment
OPTUNA_TRIALS = 30                           # number of Optuna trials
OPTUNA_EPOCHS = 7                            # short epoch count for search (full training uses DEFAULT_CONFIG["epochs"])

# ─────────────────── Training settings ───────────────────
DEFAULT_CONFIG = {
    # MagnetInverseNet model
    "batch_size": 32,
    "lr": 2.5e-4,
    "epochs": 20,
    "hidden_dim": 128,
    "self_layers": 2,
    "cross_heads": 8,
    "num_cells": 60,
    "num_magnets": 8,
    "num_orientations": 6,
    # Early Stopping
    "early_stop_patience": 3,
    "early_stop_delta": 1e-4,
    # Random masking range
    "min_visible_cells": 10,
    "max_visible_cells": 60,
    # Model-specific parameters
    "cell_radius": 12,         # tag-pixel masking radius, in image pixels
    "backbone": "resnet34",
    # Regularisation parameters
    "dropout": 0.1,
    "weight_decay": 1e-4,
    "label_smoothing": 0.0,
    # Optimizer & Scheduler
    "optimizer": "adamw",      # adam, adamw, sgd
    "scheduler": "cosine",     # plateau, cosine
    "max_grad_norm": 1.0,      # gradient clipping (0 disables it)
}

# ╔══════════════════════════════════════════════════════════════════╗
# ║              End of settings (no need to touch below)              ║
# ╚══════════════════════════════════════════════════════════════════╝

# I=0, L=1, O=2, R=3, N=4, B=5
# Opposite-orientation mapping: I<->O, L<->R, N<->N, B<->B
FLIP_MAP = torch.tensor([2, 3, 0, 1, 4, 5])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Enable TensorFloat32 (improves performance on RTX 30/40 series GPUs).
torch.set_float32_matmul_precision('high')

IDX_TO_CHAR = {0: 'I', 1: 'L', 2: 'O', 3: 'R', 4: 'N', 5: 'B'}


# ===================== Utilities =====================

def generate_cell_mask_vectorized(B, num_cells, min_visible, max_visible, device):
    """
    Vectorized pixel-mask generation (beta distribution, no for loop).

    Returns: (B, num_cells) bool tensor
    """
    # Sample the visible count from a beta(1.5, 3) distribution (skewed low).
    beta_samples = torch.from_numpy(
        np.random.beta(1.5, 3, size=B)
    ).float().to(device)  # (B,)

    visible_counts = (beta_samples * (max_visible - min_visible)).int() + min_visible  # (B,)

    # Generate a random ordering for each sample.
    rand_scores = torch.rand(B, num_cells, device=device)  # (B, num_cells)

    # Set only visible_counts entries to True per sample.
    # Rank via argsort, and keep only ranks below visible_counts.
    ranks = rand_scores.argsort(dim=1).argsort(dim=1)  # (B, num_cells)
    cell_mask = ranks < visible_counts.unsqueeze(1)  # (B, num_cells)

    return cell_mask


def generate_cell_mask_for_validation(B, num_cells, min_visible, max_visible, device):
    """
    Generate a pixel mask for validation (uniform distribution, 10-20 pixels).

    Requires fixing the seed before the call to get identical results across epochs/runs.
    Returns: (B, num_cells) bool tensor
    """
    # Choose the visible count uniformly between 10 and 20.
    visible_counts = torch.randint(min_visible, max_visible + 1, (B,), device=device)  # (B,)

    # Generate a random ordering for each sample.
    rand_scores = torch.rand(B, num_cells, device=device)  # (B, num_cells)

    # Set only visible_counts entries to True per sample.
    ranks = rand_scores.argsort(dim=1).argsort(dim=1)  # (B, num_cells)
    cell_mask = ranks < visible_counts.unsqueeze(1)  # (B, num_cells)

    return cell_mask


def get_curriculum_visible_range(epoch, total_epochs, base_min=10, base_max=60):
    """
    Curriculum learning: adjust the visible range as a function of epoch.

    Early on: show more pixels (easier) -> later: show fewer pixels (harder).

    Returns: (min_visible, max_visible)
    """
    progress = epoch / max(total_epochs - 1, 1)  # 0 -> 1

    # min_visible: 50 -> 10 (linear decrease).
    min_visible = int(50 - 40 * progress)
    min_visible = max(base_min, min_visible)

    return min_visible, base_max


def unnormalize_for_vis(img_tensor):
    """
    img_tensor: (3,H,W); reverses ImageNet normalisation.
    """
    mean = torch.tensor([0.485, 0.456, 0.406], device=img_tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=img_tensor.device).view(3, 1, 1)
    img = img_tensor * std + mean
    return torch.clamp(img, 0.0, 1.0)


def figure_attention_overlay(img_tensor, centers_norm, attn_for_one_sample, magnet_id=0):
    """
    img_tensor: (3,H,W) on device
    centers_norm: (1,N,1,2) on device
    attn_for_one_sample: (num_heads, 8, N) or (8,N) numpy/torch
    """
    if isinstance(attn_for_one_sample, torch.Tensor):
        attn_np = attn_for_one_sample.detach().cpu().numpy()
    else:
        attn_np = attn_for_one_sample

    # Average over heads.
    if attn_np.ndim == 3:  # (heads,8,N)
        attn_np = attn_np.mean(axis=0)  # (8,N)
    heat = attn_np[magnet_id]  # (N,)

    img = unnormalize_for_vis(img_tensor).cpu().permute(1, 2, 0).numpy()
    H, W = img.shape[:2]

    cn = centers_norm[0, :, 0, :].detach().cpu().numpy()  # (N,2), (y_norm,x_norm) in [-1,1]
    y_norm = cn[:, 0]
    x_norm = cn[:, 1]

    ys = (y_norm + 1) / 2 * (H - 1)
    xs = (x_norm + 1) / 2 * (W - 1)

    fig = plt.figure(figsize=(4, 4))
    plt.imshow(img)
    sc = plt.scatter(xs, ys, c=heat, cmap="jet", s=60)
    plt.axis('off')
    plt.title(f"Magnet {magnet_id} Attention")
    plt.colorbar(sc, fraction=0.046, pad=0.04)
    return fig


def compute_set_accuracy(logits, labels, flip_map=None):
    """Set-level accuracy with physical flip equivalence.

    logits: (B, 8, 6), labels: (B, 8)
    flip_map: (6,) tensor mapping each class to its opposite

    A global flip (I<->O, L<->R) describes the same physical state, so it
    counts as correct - except for samples containing N, where the flip is
    not equivalent. For eligible samples the orientation matching more
    magnets is adopted.
    """
    preds = logits.argmax(dim=2)  # (B,8)

    # If flip is not used, this is just vanilla accuracy.
    if flip_map is None:
        correct_sets = (preds == labels).all(dim=1).float().mean().item()
        correct_magnets = (preds == labels).float().mean().item()
        return correct_sets, correct_magnets

    flipped_labels = flip_map[labels]  # (B,8)

    # Whether each sample contains no N(4) at all: (B,)
    has_no_N = (labels != 4).all(dim=1)  # True -> eligible for flip-equivalence

    # Per-magnet match against the original / flipped orientation.
    eq_orig = (preds == labels)            # (B,8)
    eq_flip = (preds == flipped_labels)    # (B,8)

    # Number of magnets matched in the original / flipped orientation.
    orig_cnt = eq_orig.sum(dim=1)          # (B,)
    flip_cnt = eq_flip.sum(dim=1)          # (B,)

    # Flip is forbidden for samples containing N -> force flip_cnt to -1 so
    # the original orientation is always chosen for them.
    flip_cnt = torch.where(
        has_no_N,
        flip_cnt,
        torch.full_like(flip_cnt, -1)
    )

    # Decide, per sample, which orientation to adopt.
    choose_orig = (orig_cnt >= flip_cnt)   # (B,)
    choose_flip = (~choose_orig) & has_no_N  # (B,) & no-N

    # Reshape to (B,1) for broadcasting.
    choose_orig = choose_orig.view(-1, 1)  # (B,1)
    choose_flip = choose_flip.view(-1, 1)  # (B,1)

    zeros = torch.zeros_like(eq_orig)      # (B,8)

    # Use the match result of the chosen orientation as magnet_correct.
    magnet_correct = torch.where(
        choose_orig,       # samples where the whole set is judged against the original orientation
        eq_orig,
        torch.where(
            choose_flip,   # samples where the whole set is judged against the flipped orientation
            eq_flip,
            zeros          # neither chosen (essentially never happens): treat all as incorrect
        )
    )  # (B,8)

    # Set accuracy: all 8 magnets correct under the chosen orientation.
    correct_sets = magnet_correct.all(dim=1).float().mean().item()
    # Magnet accuracy: fraction of magnets correct under the chosen orientation.
    correct_magnets = magnet_correct.float().mean().item()

    return correct_sets, correct_magnets


def compute_attn_entropy(attn_weights):
    """
    attn_weights: (B, num_heads, 8, N)
    """
    # Measure entropy using the head-averaged attention.
    p = attn_weights.mean(dim=1)  # (B,8,N)
    ent = -(p * (p + 1e-9).log()).sum(dim=2).mean()  # scalar
    return ent.item()


# ===================== Training function =====================

def train_model(config, trial=None):
    # --- Experiment name / TensorBoard ---
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"trial_{trial.number}" if trial is not None else f"exp_{timestamp}"
    log_dir = os.path.join(RUNS_DIR, exp_name)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    print(f"Start training: {exp_name}")
    print(f"Config: {config}")

    # flip map to device
    flip_map = FLIP_MAP.to(DEVICE)

    # --- Template loading/generation ---
    centers, orig_H, orig_W = load_or_build_template()
    centers_norm_template = normalize_centers(centers, orig_H, orig_W)  # (1,N,1,2)
    centers_norm_template = centers_norm_template.to(DEVICE)

    # --- Dataset & UID-based split ---
    # Use GPU augmentation: only minimal CPU-side transforms, augmentation is batched on the GPU.
    train_tf, val_tf = get_fast_transforms()
    gpu_augment = GPUAugmentation().to(DEVICE)
    base_ds = MagnetDataset(DATA_DIR, transform=None)

    image_files = base_ds.image_files  # list of filenames

    # UID (first 8 characters of the filename) -> list of indices.
    uid_to_indices = {}
    for idx, fname in enumerate(image_files):
        uid = fname[:8]
        uid_to_indices.setdefault(uid, []).append(idx)

    uid_list = sorted(uid_to_indices.keys())
    np.random.seed(SEED)  # for a reproducible train/val split
    np.random.shuffle(uid_list)

    num_val_uids = max(1, int(len(uid_list) * 0.2))  # at least 1 UID goes to val
    val_uids = set(uid_list[:num_val_uids])
    train_uids = set(uid_list[num_val_uids:])

    train_indices = [idx for uid in train_uids for idx in uid_to_indices[uid]]
    val_indices = [idx for uid in val_uids for idx in uid_to_indices[uid]]

    print("UID-based split")
    print(f"  Train UIDs: {len(train_uids)}, Val UIDs: {len(val_uids)}")
    print(f"  Train images: {len(train_indices)}, Val images: {len(val_indices)}")

    train_base = MagnetDataset(DATA_DIR, transform=train_tf, return_cell_labels=True)
    val_base = MagnetDataset(DATA_DIR, transform=val_tf, return_cell_labels=True)

    train_ds = torch.utils.data.Subset(train_base, train_indices)
    val_ds = torch.utils.data.Subset(val_base, val_indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=10,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=False,
    )

    # --- Model (MagnetInverseNet: full-image CNN + grid_sample) ---
    model = MagnetInverseNet(
        num_cells=config["num_cells"],
        num_magnets=config["num_magnets"],
        num_orientations=config["num_orientations"],
        hidden_dim=config["hidden_dim"],
        self_layers=config["self_layers"],
        cross_heads=config["cross_heads"],
        dropout=config.get("dropout", 0.1),
        backbone_name=config.get("backbone", "resnet18"),
    ).to(DEVICE)

    # PyTorch 2.0+ compile optimisation (disabled - unstable with dynamic shapes).
    # if hasattr(torch, 'compile'):
    #     model = torch.compile(model)
    #     print("🚀 torch.compile() applied")

    # reduction='none' to get a per-sample loss; label_smoothing is supported.
    label_smoothing = config.get("label_smoothing", 0.0)
    criterion = nn.CrossEntropyLoss(reduction='none', label_smoothing=label_smoothing)

    weight_decay = config.get("weight_decay", 0.0)
    optimizer_name = config.get("optimizer", "adamw")

    if optimizer_name == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=weight_decay)
    elif optimizer_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=config["lr"], weight_decay=weight_decay, momentum=0.9)
    else:  # adam
        optimizer = optim.Adam(model.parameters(), lr=config["lr"], weight_decay=weight_decay)

    scheduler_name = config.get("scheduler", "plateau")
    if scheduler_name == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    elif scheduler_name == "onecycle":
        total_steps = len(train_loader) * config["epochs"]
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config["lr"] * 10,  # max_lr is 10x the initial lr
            total_steps=total_steps,
            pct_start=0.3,  # 30% warmup
            anneal_strategy='cos'
        )
    else:  # plateau
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.3, patience=2)

    # AMP (Mixed Precision) - roughly 1.5-2x faster with FP16.
    scaler = GradScaler('cuda')
    use_amp = True

    # --- config JSON & weight path ---
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    weight_prefix = os.path.join(WEIGHTS_DIR, exp_name)
    with open(weight_prefix + "_config.json", "w") as f:
        json.dump(config, f, indent=4)

    best_val_set_acc = 0.0
    global_step = 0          # train step
    val_global_step = 0      # val step (for the live curve)

    # Early-stopping variables.
    patience = config.get("early_stop_patience", 3)
    min_delta = config.get("early_stop_delta", 1e-4)
    epochs_no_improve = 0

    base_min_visible = config.get("min_visible_cells", 10)
    base_max_visible = config.get("max_visible_cells", 60)
    num_cells = config["num_cells"]
    use_curriculum = config.get("use_curriculum", False)
    total_epochs = config["epochs"]

    # ===================== Validation function (for mid-epoch checkpoints) =====================
    def run_validation(epoch, val_checkpoint_idx, log_attention=False):
        """
        Runs validation.
        val_checkpoint_idx: which checkpoint within the epoch (0=25%, 1=50%, 2=75%, 3=100%)
        - Intermediate checkpoints (0,1,2): run only 25% of validation (quick check).
        - End of epoch (3): run full validation.
        """
        nonlocal best_val_set_acc, epochs_no_improve, val_global_step

        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        val_set_acc_sum = 0.0
        val_mag_acc_sum = 0.0

        attention_logged = False

        # For reproducible validation masking.
        val_min_visible = 10
        val_max_visible = 20
        np.random.seed(SEED + 1000 + epoch * 4 + val_checkpoint_idx)
        torch.manual_seed(SEED + 1000 + epoch * 4 + val_checkpoint_idx)

        checkpoint_names = ["25%", "50%", "75%", "100%"]
        checkpoint_name = checkpoint_names[val_checkpoint_idx]

        # Run only 25% of validation at intermediate checkpoints.
        is_full_validation = (val_checkpoint_idx == 3)
        total_val_batches = len(val_loader)
        max_batches = total_val_batches if is_full_validation else max(1, total_val_batches // 4)

        with torch.no_grad():
            for batch_idx, (imgs, labels, cell_label_maps) in enumerate(tqdm(val_loader, desc=f"Val E{epoch+1} {checkpoint_name}", total=max_batches)):
                if batch_idx >= max_batches:
                    break
                imgs = imgs.to(DEVICE)
                labels = labels.to(DEVICE)
                cell_label_maps = cell_label_maps.to(DEVICE)

                B = imgs.size(0)
                centers_norm = centers_norm_template.repeat(B, 1, 1, 1)

                cell_mask = generate_cell_mask_for_validation(
                    B, num_cells, val_min_visible, val_max_visible, DEVICE
                )

                with autocast('cuda', enabled=use_amp):
                    logits, attn_weights = model(
                        imgs,
                        centers_norm,
                        return_attn=True,
                        cell_mask=cell_mask,
                        cell_radius=config.get("cell_radius", 12),
                        cell_label_map=cell_label_maps,
                    )

                preds = logits.argmax(dim=2)
                flipped_labels = flip_map[labels]
                has_no_N = (labels != 4).all(dim=1)

                eq_orig = (preds == labels)
                eq_flip = (preds == flipped_labels)

                orig_cnt = eq_orig.sum(dim=1)
                flip_cnt = eq_flip.sum(dim=1)

                flip_cnt = torch.where(
                    has_no_N,
                    flip_cnt,
                    torch.full_like(flip_cnt, -1)
                )

                choose_orig = (orig_cnt >= flip_cnt)
                choose_flip = (~choose_orig) & has_no_N

                choose_orig_2d = choose_orig.view(-1, 1)
                choose_flip_2d = choose_flip.view(-1, 1)

                effective_labels = torch.where(
                    choose_orig_2d,
                    labels,
                    torch.where(choose_flip_2d, flipped_labels, labels)
                )

                out_for_loss = logits.permute(0, 2, 1)
                loss_per_magnet = criterion(out_for_loss, effective_labels)
                batch_loss = loss_per_magnet.mean()

                val_loss_sum += batch_loss.item() * B
                val_samples += B

                writer.add_scalar("loss/val_step", batch_loss.item(), val_global_step)
                val_global_step += 1

                batch_set_acc, batch_mag_acc = compute_set_accuracy(
                    logits, labels, flip_map=flip_map
                )
                val_set_acc_sum += batch_set_acc * B
                val_mag_acc_sum += batch_mag_acc * B

                # Log attention (only at the end of the epoch).
                if log_attention and not attention_logged and B > 0:
                    img0 = imgs[0]
                    attn0 = attn_weights[0]
                    for m_id in range(config["num_magnets"]):
                        fig = figure_attention_overlay(img0, centers_norm[0:1], attn0, magnet_id=m_id)
                        writer.add_figure(f"attention_val/magnet_{m_id}", fig, epoch)
                    attention_logged = True

        val_loss = val_loss_sum / val_samples if val_samples > 0 else 0.0
        val_set_acc = val_set_acc_sum / val_samples if val_samples > 0 else 0.0
        val_mag_acc = val_mag_acc_sum / val_samples if val_samples > 0 else 0.0

        print(
            f"[Epoch {epoch+1} {checkpoint_name}] "
            f"Val Loss: {val_loss:.4f}, "
            f"Set Acc: {val_set_acc:.3f}, "
            f"Magnet Acc: {val_mag_acc:.3f}"
        )

        # Log against global_step (gives a more precise graph).
        writer.add_scalar("loss/val", val_loss, global_step)
        writer.add_scalar("acc_val/set_flipaware", val_set_acc, global_step)
        writer.add_scalar("acc_val/magnet_flipaware", val_mag_acc, global_step)

        model.train()  # switch back to train mode
        return val_set_acc

    def handle_validation_result(val_set_acc, epoch, is_epoch_end=False):
        """Process a validation result: save the best model, run early stopping, etc."""
        nonlocal best_val_set_acc, epochs_no_improve

        improved = (val_set_acc - best_val_set_acc) > min_delta

        if improved:
            best_val_set_acc = val_set_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), weight_prefix + ".pth")
            print(f"Best model saved: {weight_prefix}.pth (set_acc={best_val_set_acc:.3f})")
        elif is_epoch_end:
            # Early stopping is counted only at the end of an epoch.
            epochs_no_improve += 1
            print(
                f"No improvement for {epochs_no_improve} epoch(s) "
                f"(best={best_val_set_acc:.3f}, current={val_set_acc:.3f})"
            )

        return improved

    # ===================== Epoch Loop =====================
    for epoch in range(config["epochs"]):
        model.train()
        running_loss = 0.0

        # ====== Curriculum learning: adjust the visible range per epoch ======
        if use_curriculum:
            min_visible_cells, max_visible_cells = get_curriculum_visible_range(
                epoch, total_epochs, base_min_visible, base_max_visible
            )
            if epoch == 0 or (epoch + 1) % 5 == 0:
                print(f"Curriculum: visible range = {min_visible_cells}~{max_visible_cells}")
        else:
            min_visible_cells, max_visible_cells = base_min_visible, base_max_visible
        # ============================================================

        # Compute the checkpoints for mid-epoch validation.
        total_steps_in_epoch = len(train_loader)
        val_checkpoints = [
            int(total_steps_in_epoch * 0.25),
            int(total_steps_in_epoch * 0.50),
            int(total_steps_in_epoch * 0.75),
        ]
        next_checkpoint_idx = 0
        step_in_epoch = 0

        for imgs, labels, cell_label_maps in tqdm(train_loader, desc=f"Train Epoch {epoch+1}"):
            imgs = imgs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)  # (B,8)

            # Apply GPU augmentation (training only).
            imgs = gpu_augment(imgs)

            B = imgs.size(0)
            centers_norm = centers_norm_template.expand(B, -1, -1, -1)  # repeat -> expand (saves memory)

            # ====== Vectorized random pixel masking (beta distribution) ======
            cell_mask = generate_cell_mask_vectorized(
                B, num_cells, min_visible_cells, max_visible_cells, DEVICE
            )
            # ==================================================

            optimizer.zero_grad(set_to_none=True)  # speed optimisation

            # Forward pass under AMP autocast.
            with autocast('cuda', enabled=use_amp):
                logits, attn_weights = model(
                    imgs,
                    centers_norm,
                    return_attn=True,
                    cell_mask=cell_mask,
                    cell_radius=config.get("cell_radius", 12),
                    cell_label_map=cell_label_maps.to(DEVICE),
                )  # logits: (B,8,6)

                # ----- flip-aware loss: use whichever of orig/flip matches more -----
                preds = logits.argmax(dim=2)           # (B,8)
                flipped_labels = flip_map[labels]      # (B,8)

                has_no_N = (labels != 4).all(dim=1)    # (B,)  True -> eligible for flip

                eq_orig = (preds == labels)            # (B,8)
                eq_flip = (preds == flipped_labels)    # (B,8)

                orig_cnt = eq_orig.sum(dim=1)          # (B,)
                flip_cnt = eq_flip.sum(dim=1)          # (B,)

                # Flip is forbidden for samples containing N -> force flip_cnt to -1.
                flip_cnt = torch.where(
                    has_no_N,
                    flip_cnt,
                    torch.full_like(flip_cnt, -1)
                )

                choose_orig = (orig_cnt >= flip_cnt)        # (B,)
                choose_flip = (~choose_orig) & has_no_N     # (B,)

                choose_orig_2d = choose_orig.view(-1, 1)    # (B,1)
                choose_flip_2d = choose_flip.view(-1, 1)    # (B,1)

                # Select the "effective" label for each sample.
                effective_labels = torch.where(
                    choose_orig_2d,
                    labels,
                    torch.where(choose_flip_2d, flipped_labels, labels)
                )  # (B,8)

                out_for_loss = logits.permute(0, 2, 1)      # (B,6,8)
                loss_per_magnet = criterion(out_for_loss, effective_labels)  # (B,8)
                loss = loss_per_magnet.mean()

            # AMP backward
            scaler.scale(loss).backward()

            # Gradient clipping (applied after unscaling).
            scaler.unscale_(optimizer)
            max_grad_norm = config.get("max_grad_norm", 1.0)
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

            scaler.step(optimizer)
            scaler.update()

            # OneCycleLR steps every batch.
            if scheduler_name == "onecycle":
                scheduler.step()

            running_loss += loss.item()

            # Log (per train step).
            writer.add_scalar("loss/train", loss.item(), global_step)

            # attention entropy
            ent = compute_attn_entropy(attn_weights)
            writer.add_scalar("attention/entropy", ent, global_step)

            # flip-aware train acc (uses compute_set_accuracy).
            set_acc, mag_acc = compute_set_accuracy(logits, labels, flip_map=flip_map)
            writer.add_scalar("acc_train/set_flipaware", set_acc, global_step)
            writer.add_scalar("acc_train/magnet_flipaware", mag_acc, global_step)

            global_step += 1
            step_in_epoch += 1

            # ====== Mid-epoch validation (at 25%, 50%, 75%) ======
            # Warmup: skip the first 2 epochs, then run mid-epoch validation from epoch 3 on.
            if (epoch >= 2 and
                next_checkpoint_idx < len(val_checkpoints) and
                step_in_epoch >= val_checkpoints[next_checkpoint_idx]):
                val_set_acc = run_validation(epoch, next_checkpoint_idx, log_attention=False)
                handle_validation_result(val_set_acc, epoch, is_epoch_end=False)
                next_checkpoint_idx += 1
            # ======================================================

        avg_train_loss = running_loss / len(train_loader)
        print(f"[Epoch {epoch+1}] Train Loss: {avg_train_loss:.4f}")

        # ===================== End-of-epoch validation (100%) =====================
        val_set_acc = run_validation(epoch, 3, log_attention=True)  # 3 = 100%
        handle_validation_result(val_set_acc, epoch, is_epoch_end=True)

        # Scheduler step (excluded here for OneCycleLR, which steps every batch).
        if scheduler_name == "cosine":
            scheduler.step()
        elif scheduler_name == "plateau":
            scheduler.step(val_set_acc)
        # onecycle already calls step() every batch.

        # Check early stopping.
        if epochs_no_improve >= patience:
            print(
                f"Early stopping triggered at epoch {epoch+1} "
                f"(patience={patience})"
            )
            break

        # Optuna pruning
        if trial is not None:
            trial.report(val_set_acc, epoch)
            if trial.should_prune():
                writer.close()
                raise optuna.exceptions.TrialPruned()

    writer.close()
    return best_val_set_acc


# ===================== Optuna Objective =====================

def objective(trial):
    config = {
        # Hyperparameter search for the MagnetInverseNet model.
        # ─────────────────── Core parameters ───────────────────
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),  # AMP allows a larger batch
        "lr": trial.suggest_float("lr", 5e-5, 1e-3, log=True),
        "epochs": trial.suggest_int("epochs", 10, 30),

        # ─────────────────── Model architecture ───────────────────
        "hidden_dim": trial.suggest_categorical("hidden_dim", [128, 256]),
        "self_layers": trial.suggest_int("self_layers", 1, 4),
        "cross_heads": trial.suggest_categorical("cross_heads", [4, 8]),
        "backbone": trial.suggest_categorical("backbone", [
            "resnet18", "resnet34", "resnet50"
        ]),

        # ─────────────────── Regularisation ───────────────────
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.1),

        # ─────────────────── Optimizer & Scheduler ───────────────────
        "optimizer": "adamw",  # fixed to AdamW (generally better than Adam or SGD)
        "scheduler": trial.suggest_categorical("scheduler", ["plateau", "cosine", "onecycle"]),
        "max_grad_norm": trial.suggest_float("max_grad_norm", 0.5, 5.0),

        # ─────────────────── Masking ───────────────────
        "min_visible_cells": 10,
        "max_visible_cells": 60,
        "cell_radius": 12,  # unused when hexagonal masking is active (kept for fallback)

        # ─────────────────── Fixed values ───────────────────
        "num_cells": 60,
        "num_magnets": 8,
        "num_orientations": 6,
        "early_stop_patience": 2,
        "early_stop_delta": 1e-4,
    }

    acc = train_model(config, trial=trial)
    return acc


# ===================== main =====================

def main():
    if USE_OPTUNA:
        print(f"Optuna hyperparameter search mode (epochs=10-30, trials={OPTUNA_TRIALS})")
        study = optuna.create_study(
            study_name=STUDY_NAME,
            storage=OPTUNA_DB,
            direction="maximize",
            load_if_exists=True,
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=3,   # let only 3 trials complete first
                n_warmup_steps=1,     # give each trial 1 epoch of grace
            )
        )
        study.optimize(objective, n_trials=OPTUNA_TRIALS)

        print("\nBest Params:", study.best_params)
        print(f"Best Score: {study.best_value:.4f}")
        print(f"Best Epochs: {study.best_params.get('epochs', 'N/A')}")
    else:
        print("Single training run mode")
        best_acc = train_model(DEFAULT_CONFIG, trial=None)
        print(f"Final best val set acc: {best_acc:.3f}")


if __name__ == "__main__":
    main()

# ============================================================
# Convenience wrapper
# ============================================================

class MagnetTrainer:
    """A thin wrapper around train_model() for easy use from a script or application."""

    def __init__(self, device=DEVICE):
        self.device = device

    def train(self, config: dict, trial=None):
        return train_model(config, trial=trial)

    def run_optuna(self, n_trials: int = 30):
        if not USE_OPTUNA:
            raise RuntimeError("USE_OPTUNA is False. Check the settings at the top of train.py.")
        study = optuna.create_study(
            study_name=STUDY_NAME,
            storage=OPTUNA_DB,
            direction="maximize",
            load_if_exists=True,
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=3,   # let only 3 trials complete first
                n_warmup_steps=1,     # give each trial 1 epoch of grace
            )
        )
        study.optimize(objective, n_trials=n_trials)
        return study.best_params, study.best_value
