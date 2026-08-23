import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import torch


def unnormalize_for_vis(img_tensor: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalization."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=img_tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=img_tensor.device).view(3, 1, 1)
    img = img_tensor * std + mean
    return torch.clamp(img, 0.0, 1.0)


def figure_attention_overlay(img_tensor, centers_norm, attn_for_one_sample, magnet_id=0):
    """Attention overlay figure for TensorBoard/Matplotlib."""
    if isinstance(attn_for_one_sample, torch.Tensor):
        attn_np = attn_for_one_sample.detach().cpu().numpy()
    else:
        attn_np = attn_for_one_sample

    if attn_np.ndim == 3:  # (heads,8,N)
        attn_np = attn_np.mean(axis=0)  # (8,N)
    heat = attn_np[magnet_id]  # (N,)

    img = unnormalize_for_vis(img_tensor).cpu().permute(1, 2, 0).numpy()
    H, W = img.shape[:2]

    cn = centers_norm[0, :, 0, :].detach().cpu().numpy()  # (N,2) (y_norm,x_norm)
    ys = (cn[:, 0] + 1) / 2 * (H - 1)
    xs = (cn[:, 1] + 1) / 2 * (W - 1)

    fig = plt.figure(figsize=(4, 4))
    plt.imshow(img)
    sc = plt.scatter(xs, ys, c=heat, cmap="jet", s=60)
    plt.axis('off')
    plt.title(f"Magnet {magnet_id} Attention")
    plt.colorbar(sc, fraction=0.046, pad=0.04)
    return fig


def visualize_attention_per_magnet(
    img_pil: Image.Image,
    centers_norm: torch.Tensor,
    attn_for_sample: torch.Tensor,
    save_prefix: str,
    out_dir: str = "attn_maps",
    cell_mask: torch.Tensor | None = None,
):
    """Save a per-magnet attention overlay PNG."""
    os.makedirs(out_dir, exist_ok=True)

    img_np = np.array(img_pil)
    H, W = img_np.shape[:2]

    cn = centers_norm[0, :, 0, :].detach().cpu().numpy()  # (N,2)
    ys = (cn[:, 0] + 1) / 2 * (H - 1)
    xs = (cn[:, 1] + 1) / 2 * (W - 1)

    attn_np = attn_for_sample.detach().cpu().numpy()  # (heads,8,N)
    attn_np = attn_np.mean(axis=0)  # (8,N)

    if cell_mask is not None:
        cm = cell_mask[0].detach().cpu().numpy().astype(bool)
        visible_idx = cm
        masked_idx = ~cm
    else:
        visible_idx = np.ones(xs.shape, dtype=bool)
        masked_idx = ~visible_idx

    # Use the same vmin/vmax across all 8 plots.
    attn_visible = attn_np[:, visible_idx]  # (8, num_visible)
    vmin = float(attn_visible.min())
    vmax = float(attn_visible.max())

    for m in range(attn_np.shape[0]):
        heat = attn_np[m]  # (N,)
        fig = plt.figure(figsize=(4,4))
        plt.imshow(img_np)

        if masked_idx.any():
            plt.scatter(xs[masked_idx], ys[masked_idx],
                        facecolors='none', edgecolors='white',
                        linewidths=1.5, s=120, marker='x',
                        label='masked pixel')

        sc = plt.scatter(xs[visible_idx], ys[visible_idx],
                         c=heat[visible_idx], cmap="jet", s=80,
                         vmin=vmin, vmax=vmax)

        plt.axis('off')
        plt.title(f"Magnet {m} Attention")
        plt.colorbar(sc, fraction=0.046, pad=0.04)

        out_path = os.path.join(out_dir, f"{save_prefix}_mag{m}.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()


def render_cell_overlay(
    img_pil: Image.Image,
    centers_sorted: np.ndarray,
    selected_ids: list[int] | None = None,
    masked_ids: list[int] | None = None,
    radius: int = 8
) -> Image.Image:
    """Overlay pixel-center IDs and show selected/masked state."""
    selected = set(selected_ids or [])
    masked = set(masked_ids or [])

    img = img_pil.copy().convert("RGB")
    draw = ImageDraw.Draw(img)

    # font: optional (system-dependent). If fails, PIL uses default.
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except Exception:
        font = None

    for idx, (y, x) in enumerate(centers_sorted):
        x = float(x); y = float(y)
        color = (255, 255, 0)  # yellow
        if idx in selected:
            color = (0, 255, 0)  # green
        if idx in masked:
            color = (255, 0, 0)  # red

        # circle
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=2)

        # X for masked
        if idx in masked:
            draw.line((x-radius, y-radius, x+radius, y+radius), fill=color, width=2)
            draw.line((x-radius, y+radius, x+radius, y-radius), fill=color, width=2)

        # id text
        draw.text((x+radius+2, y-radius-2), str(idx), fill=color, font=font)

    return img
