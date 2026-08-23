import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image, ImageFilter
from torchvision import transforms
import numpy as np
import cv2

# Kornia for GPU-accelerated augmentation
import kornia.augmentation as K

# Filename character -> training label (integer 0-5) mapping.
# I=0, L=1, O=2, R=3, N=4, B=5
CHAR_TO_IDX = {'I': 0, 'L': 1, 'O': 2, 'R': 3, 'N': 4, 'B': 5}


def compute_cell_label_map(img_path: str, thresh: int = 10) -> tuple:
    """
    Extract the hexagonal tag-pixel regions from an image and build a label map + pixel-ID map.

    Returns:
        cell_id_map: (H, W) int32 array, background=-1, tag-pixel ID (0-59) each image pixel belongs to
    """
    from .hexgrid import detect_hex_cells_fast, sort_hex_grid

    img_raw = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img_raw is None:
        return None

    H, W = img_raw.shape[:2]

    # Handle the alpha channel.
    if img_raw.ndim == 3 and img_raw.shape[2] == 4:
        bgr = img_raw[:, :, :3]
        alpha = img_raw[:, :, 3:4].astype(np.float32) / 255.0
        img_bgr = (bgr.astype(np.float32) * alpha).astype(np.uint8)
    elif img_raw.ndim == 2:
        img_bgr = cv2.cvtColor(img_raw, cv2.COLOR_GRAY2BGR)
    else:
        img_bgr = img_raw

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, bin_mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Connected components
    num_labels, labels, _, centroids = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)

    # Detect and sort the pixel centres.
    centers, _ = detect_hex_cells_fast(img_path)
    if centers is None or len(centers) == 0:
        return np.full((H, W), -1, dtype=np.int32)

    centers = sort_hex_grid(centers, expected_n=60)
    centers = np.asarray(centers, dtype=np.float32)  # (N, 2) [y, x]

    # Map each label's centroid to the nearest pixel ID.
    label_to_cell_id = {}
    for label_idx in range(1, num_labels):  # 0 is the background.
        cx, cy = centroids[label_idx]  # (x, y)
        # Find the nearest pixel centre.
        dists = (centers[:, 0] - cy)**2 + (centers[:, 1] - cx)**2
        nearest_cell_id = int(np.argmin(dists))
        if dists[nearest_cell_id] < 900:  # within 30px
            label_to_cell_id[label_idx] = nearest_cell_id

    # Convert the label map into a pixel-ID map.
    cell_id_map = np.full((H, W), -1, dtype=np.int32)
    for label_idx, cell_id in label_to_cell_id.items():
        cell_id_map[labels == label_idx] = cell_id

    return cell_id_map


class MagnetDataset(Dataset):
    def __init__(self, data_dir, transform=None, return_cell_labels=True, target_size=224):
        self.data_dir = data_dir
        self.transform = transform
        self.return_cell_labels = return_cell_labels
        self.target_size = target_size
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(
                f"Training data directory not found: {data_dir}. "
                "Run 'python scripts/generate_data.py' first."
            )
        self.image_files = [f for f in os.listdir(data_dir) if f.endswith('.png')]

        # Caching: precompute the pixel label maps (optional).
        self._cell_label_cache = {}

    def __len__(self):
        return len(self.image_files)

    def _get_cell_id_map(self, file_path: str) -> torch.Tensor:
        """Fetch or compute the pixel-ID map (resized to 224x224)."""
        if file_path in self._cell_label_cache:
            return self._cell_label_cache[file_path]

        cell_id_map = compute_cell_label_map(file_path)
        if cell_id_map is None:
            # On failure, fill with -1 everywhere (no masking).
            cell_id_map = np.full((self.target_size, self.target_size), -1, dtype=np.int32)
        else:
            # Resize with nearest-neighbour interpolation (preserves pixel IDs).
            cell_id_map = cv2.resize(
                cell_id_map,
                (self.target_size, self.target_size),
                interpolation=cv2.INTER_NEAREST
            )

        cell_id_tensor = torch.from_numpy(cell_id_map).long()

        # Cache it.
        if len(self._cell_label_cache) < 5000:
            self._cell_label_cache[file_path] = cell_id_tensor

        return cell_id_tensor

    def __getitem__(self, idx):
        filename = self.image_files[idx]
        file_path = os.path.join(self.data_dir, filename)

        # 1. Load the image (cv2 is ~2x faster than PIL).
        image = cv2.imread(file_path, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # BGR -> RGB

        # 2. Parse the label (filename: ORBROOON_uuid.png -> "ORBROOON").
        label_str = filename.split('_')[0]

        label_indices = [CHAR_TO_IDX[c] for c in label_str]
        label_tensor = torch.tensor(label_indices, dtype=torch.long)

        # 3. Apply preprocessing (CV2FastTransform takes a numpy input).
        if self.transform:
            image = self.transform(image)
        else:
            # Without a transform, convert directly to a tensor.
            image = cv2.resize(image, (self.target_size, self.target_size))
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        # 4. Optionally return the pixel-ID map.
        if self.return_cell_labels:
            cell_id_map = self._get_cell_id_map(file_path)
            return image, label_tensor, cell_id_map

        return image, label_tensor


def _get_cell_mask(x: torch.Tensor, threshold: float = 0.08) -> torch.Tensor:
    """Extract the tag-pixel region mask (image pixels whose brightness exceeds the threshold)."""
    if x.dim() == 3:
        brightness = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
    else:
        brightness = x
    return (brightness > threshold).float()


class CellRimLight:
    """
    Bright rim-light effect along pixel edges.
    Reproduces the way illumination brightens pixel edges in real photographs.
    """
    def __init__(self, rim_width=3, intensity_range=(0.2, 0.5), p=0.8, mask_threshold=0.08):
        self.rim_width = rim_width
        self.intensity_range = intensity_range
        self.p = p
        self.mask_threshold = mask_threshold

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape
        cell_mask = _get_cell_mask(x, self.mask_threshold)

        # Extract the boundary of the pixel mask (via erosion).
        cell_mask_np = cell_mask.numpy()
        kernel = np.ones((self.rim_width, self.rim_width), np.uint8)
        eroded = cv2.erode(cell_mask_np.astype(np.uint8), kernel, iterations=1)
        rim_mask = cell_mask_np - eroded.astype(np.float32)
        rim_mask = torch.from_numpy(rim_mask).float()

        intensity = torch.empty(1).uniform_(self.intensity_range[0], self.intensity_range[1]).item()

        # Add brightness to the rim region.
        rim_mask = rim_mask.unsqueeze(0).expand(C, H, W)
        x = x + rim_mask * intensity * (1.0 - x)
        return x.clamp(0.0, 1.0)


class DirectionalCellHighlight:
    """
    Highlight inside a pixel driven by an illumination direction.
    Produces one-sided brightening and colour wash-out inside the pixel.
    """
    def __init__(self, intensity_range=(0.15, 0.4), washout_range=(0.2, 0.5), p=0.8, mask_threshold=0.08):
        self.intensity_range = intensity_range
        self.washout_range = washout_range
        self.p = p
        self.mask_threshold = mask_threshold

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape
        cell_mask = _get_cell_mask(x, self.mask_threshold)

        # Random illumination direction.
        angle = torch.rand(1).item() * 2 * np.pi

        # Build a directional gradient.
        yy = torch.linspace(-1, 1, H).view(H, 1).expand(H, W)
        xx = torch.linspace(-1, 1, W).view(1, W).expand(H, W)

        # Gradient along the illumination direction.
        gradient = xx * np.cos(angle) + yy * np.sin(angle)
        gradient = (gradient + 1) / 2  # normalise to 0-1
        gradient = gradient ** 1.5  # make the effect more extreme

        intensity = torch.empty(1).uniform_(self.intensity_range[0], self.intensity_range[1]).item()
        washout = torch.empty(1).uniform_(self.washout_range[0], self.washout_range[1]).item()

        # Apply only within the pixel region.
        highlight_map = gradient * cell_mask * intensity
        highlight_map = highlight_map.unsqueeze(0).expand(C, H, W)

        # Increase brightness + wash out colour (toward white).
        x = x + highlight_map * (1.0 - x)

        # Wash-out effect: reduce saturation in the brightened areas.
        gray = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
        gray = gray.unsqueeze(0).expand(C, H, W)
        washout_mask = (gradient * cell_mask * washout).unsqueeze(0).expand(C, H, W)
        x = x * (1 - washout_mask) + gray * washout_mask

        return x.clamp(0.0, 1.0)


class HyperbolicStreakHighlight:
    """
    Hyperbola-shaped white streak highlights at random orientations inside the pixel.
    Uses an sech(x) profile to reproduce a reflection pattern stretched along one direction.
    """
    def __init__(self, num_streaks=(10, 25), intensity_range=(0.3, 0.7),
                 length_range=(0.03, 0.08), width_range=(0.008, 0.02),
                 p=0.8, mask_threshold=0.08):
        self.num_streaks = num_streaks
        self.intensity_range = intensity_range
        self.length_range = length_range  # size along the long axis
        self.width_range = width_range    # size along the short axis
        self.p = p
        self.mask_threshold = mask_threshold

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape
        cell_mask = _get_cell_mask(x, self.mask_threshold)

        n_streaks = torch.randint(self.num_streaks[0], self.num_streaks[1] + 1, (1,)).item()

        yy = torch.linspace(0, 1, H).view(H, 1).expand(H, W)
        xx = torch.linspace(0, 1, W).view(1, W).expand(H, W)

        highlight_map = torch.zeros(H, W)

        for _ in range(n_streaks):
            # Random centre point.
            cx = torch.rand(1).item()
            cy = torch.rand(1).item()

            # Random orientation (angle).
            angle = torch.rand(1).item() * np.pi  # 0 to pi

            # Random size.
            length = torch.empty(1).uniform_(self.length_range[0], self.length_range[1]).item()
            width = torch.empty(1).uniform_(self.width_range[0], self.width_range[1]).item()
            intensity = torch.empty(1).uniform_(self.intensity_range[0], self.intensity_range[1]).item()

            # Rotate coordinates about the centre.
            dx = xx - cx
            dy = yy - cy

            # Rotation transform.
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            dx_rot = dx * cos_a + dy * sin_a   # long-axis direction
            dy_rot = -dx * sin_a + dy * cos_a  # short-axis direction

            # Hyperbolic-secant profile: sech(x) = 1/cosh(x).
            # Long axis: smooth decay via the sech function.
            # Short axis: fast decay via a Gaussian.
            streak = 1.0 / torch.cosh(dx_rot / length * 3) * torch.exp(-(dy_rot / width)**2 * 2)
            streak = streak * intensity

            highlight_map = torch.maximum(highlight_map, streak)

        # Apply only within the pixel region.
        highlight_map = highlight_map * cell_mask
        highlight_map = highlight_map.unsqueeze(0).expand(C, H, W)

        # Blend toward white.
        x = x + highlight_map * (1.0 - x)
        return x.clamp(0.0, 1.0)


class CellCenterHighlight:
    """
    Radial highlight centred on each pixel's centre point.
    Reproduces illumination that focuses at the pixel centre.
    """
    def __init__(self, num_centers=(8, 20), intensity_range=(0.3, 0.7),
                 radius_range=(0.02, 0.05), p=0.8, mask_threshold=0.08):
        self.num_centers = num_centers
        self.intensity_range = intensity_range
        self.radius_range = radius_range
        self.p = p
        self.mask_threshold = mask_threshold

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape
        cell_mask = _get_cell_mask(x, self.mask_threshold)

        # Find the centre points from the pixel mask (via connected components).
        cell_mask_np = (cell_mask.numpy() * 255).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cell_mask_np, connectivity=8)

        yy = torch.linspace(0, 1, H).view(H, 1).expand(H, W)
        xx = torch.linspace(0, 1, W).view(1, W).expand(H, W)

        highlight_map = torch.zeros(H, W)

        # Place a highlight at each pixel centre.
        for i in range(1, min(num_labels, self.num_centers[1] + 1)):
            cx, cy = centroids[i]
            cx_norm = cx / W
            cy_norm = cy / H

            radius = torch.empty(1).uniform_(self.radius_range[0], self.radius_range[1]).item()
            intensity = torch.empty(1).uniform_(self.intensity_range[0], self.intensity_range[1]).item()

            dist_sq = ((xx - cx_norm)**2 + (yy - cy_norm)**2) / (radius**2)
            spot = torch.exp(-dist_sq * 2) * intensity
            highlight_map = torch.maximum(highlight_map, spot)

        # Apply only within the pixel region.
        highlight_map = highlight_map * cell_mask
        highlight_map = highlight_map.unsqueeze(0).expand(C, H, W)

        # Add a colour wash-out effect.
        x = x + highlight_map * (1.0 - x)

        return x.clamp(0.0, 1.0)


class RandomLowFreqBlotches:
    """
    Upsamples low-resolution noise and multiplies it in, producing large
    blotch/patch-like texture.
    Applied only within pixel regions.
    """
    def __init__(self, scale=0.4, patch_size=24, p=0.9, mask_threshold=0.08):
        self.scale = scale
        self.patch_size = patch_size
        self.p = p
        self.mask_threshold = mask_threshold

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape

        # Pixel mask (keep the original).
        cell_mask = _get_cell_mask(x, self.mask_threshold).unsqueeze(0).expand(C, H, W)
        original = x.clone()

        h_small = max(2, H // self.patch_size)
        w_small = max(2, W // self.patch_size)

        noise_small = torch.randn(1, 1, h_small, w_small) * self.scale
        noise = F.interpolate(
            noise_small, size=(H, W),
            mode="bilinear", align_corners=False
        )[0]

        blotch_mask = 1.0 + noise
        blotch_mask = blotch_mask.clamp(0.4, 1.6)

        if C > 1:
            blotch_mask = blotch_mask.expand(C, H, W)

        modified = x * blotch_mask
        # Apply only within the pixel region.
        x = torch.where(cell_mask > 0.5, modified, original)
        return x.clamp(0.0, 1.0)


class ColorBleed:
    """Softens colour boundaries to simulate a real camera's chromatic aberration / bleeding effect."""
    def __init__(self, blur_range=(1, 3), p=0.7):
        self.blur_range = blur_range
        self.p = p

    def __call__(self, img: Image.Image):
        if torch.rand(1).item() > self.p:
            return img
        radius = torch.randint(self.blur_range[0], self.blur_range[1] + 1, (1,)).item()
        return img.filter(ImageFilter.GaussianBlur(radius=radius))


class UnevenLighting:
    """Uneven-lighting effect - simulates non-uniform illumination in a real shooting environment."""
    def __init__(self, intensity=0.3, p=0.8):
        self.intensity = intensity
        self.p = p

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape

        # Lighting gradient arriving from a random direction.
        direction = torch.rand(1).item() * 2 * np.pi
        cx, cy = torch.rand(2).tolist()

        yy = torch.linspace(0, 1, H).view(H, 1).expand(H, W)
        xx = torch.linspace(0, 1, W).view(1, W).expand(H, W)

        # Build the gradient.
        gradient = (xx - cx) * np.cos(direction) + (yy - cy) * np.sin(direction)
        gradient = gradient * self.intensity + 1.0
        gradient = gradient.clamp(0.7, 1.3)

        x = x * gradient.unsqueeze(0)
        return x.clamp(0.0, 1.0)


class LocalHighlight:
    """Localised highlight/reflection effect. Applied only within the pixel region."""
    def __init__(self, num_spots=(1, 4), intensity=0.2, size_range=(0.05, 0.15), p=0.6, mask_threshold=0.08):
        self.num_spots = num_spots
        self.intensity = intensity
        self.size_range = size_range
        self.p = p
        self.mask_threshold = mask_threshold

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape
        cell_mask = _get_cell_mask(x, self.mask_threshold)
        n_spots = torch.randint(self.num_spots[0], self.num_spots[1] + 1, (1,)).item()

        highlight = torch.zeros(H, W)
        yy = torch.linspace(0, 1, H).view(H, 1).expand(H, W)
        xx = torch.linspace(0, 1, W).view(1, W).expand(H, W)

        for _ in range(n_spots):
            cx, cy = torch.rand(2).tolist()
            size = torch.empty(1).uniform_(self.size_range[0], self.size_range[1]).item()

            dist = ((xx - cx)**2 + (yy - cy)**2) / (size**2)
            spot = torch.exp(-dist) * self.intensity * torch.rand(1).item()
            highlight = highlight + spot

        # Apply only within the pixel region.
        highlight = highlight * cell_mask
        highlight = highlight.unsqueeze(0).expand(C, H, W)
        x = x + highlight
        return x.clamp(0.0, 1.0)


class DesaturatePartial:
    """Partial desaturation - simulates the muted colours of a real photograph."""
    def __init__(self, factor_range=(0.5, 0.9), p=0.7):
        self.factor_range = factor_range
        self.p = p

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        factor = torch.empty(1).uniform_(self.factor_range[0], self.factor_range[1]).item()

        # RGB -> Grayscale (luminance)
        gray = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
        gray = gray.unsqueeze(0).expand_as(x)

        # Reduce saturation.
        x = x * factor + gray * (1 - factor)
        return x.clamp(0.0, 1.0)


class SaturateEnhance:
    """Saturation increase - simulates the vivid colours of real photographs (sim-to-real). Applied only within the pixel region."""
    def __init__(self, factor_range=(1.2, 1.8), p=0.7, mask_threshold=0.08):
        self.factor_range = factor_range
        self.p = p
        self.mask_threshold = mask_threshold

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape
        cell_mask = _get_cell_mask(x, self.mask_threshold).unsqueeze(0).expand(C, H, W)

        factor = torch.empty(1).uniform_(self.factor_range[0], self.factor_range[1]).item()

        # RGB -> Grayscale (luminance)
        gray = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
        gray = gray.unsqueeze(0).expand_as(x)

        # Increase saturation: push away from gray (only within the pixel region).
        enhanced = gray + (x - gray) * factor
        x = torch.where(cell_mask > 0.5, enhanced, x)
        return x.clamp(0.0, 1.0)


class CellInternalHighlight:
    """
    Simulates highlight/reflection patterns inside a pixel.
    Reproduces the optical reflection effects visible inside each pixel in real photographs.
    """
    def __init__(self, num_highlights=(3, 8), intensity_range=(0.15, 0.4),
                 size_range=(0.02, 0.06), p=0.8):
        self.num_highlights = num_highlights
        self.intensity_range = intensity_range
        self.size_range = size_range
        self.p = p

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape

        # Generate several small highlights (simulates internal pixel reflections).
        n_highlights = torch.randint(self.num_highlights[0], self.num_highlights[1] + 1, (1,)).item()

        highlight_map = torch.zeros(H, W)
        yy = torch.linspace(0, 1, H).view(H, 1).expand(H, W)
        xx = torch.linspace(0, 1, W).view(1, W).expand(H, W)

        for _ in range(n_highlights):
            cx = torch.rand(1).item()
            cy = torch.rand(1).item()
            size = torch.empty(1).uniform_(self.size_range[0], self.size_range[1]).item()
            intensity = torch.empty(1).uniform_(self.intensity_range[0], self.intensity_range[1]).item()

            # Gaussian-shaped highlight.
            dist_sq = ((xx - cx)**2 + (yy - cy)**2) / (size**2)
            spot = torch.exp(-dist_sq) * intensity
            highlight_map = highlight_map + spot

        # Apply the highlight (increase brightness).
        highlight_map = highlight_map.unsqueeze(0).expand(C, H, W)
        x = x + highlight_map * (1.0 - x)  # weaker effect in already-bright areas
        return x.clamp(0.0, 1.0)


class WhiteSpecularHighlight:
    """
    Strong white specular-reflection highlights.
    Reproduces the bright white reflection points seen in real photographs.
    Applied only within the pixel region.
    """
    def __init__(self, num_spots=(8, 20), intensity_range=(0.5, 1.0),
                 size_range=(0.008, 0.025), p=0.9, mask_threshold=0.08):
        self.num_spots = num_spots
        self.intensity_range = intensity_range
        self.size_range = size_range
        self.p = p
        self.mask_threshold = mask_threshold

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape

        # Extract the pixel mask.
        cell_mask = _get_cell_mask(x, self.mask_threshold)

        n_spots = torch.randint(self.num_spots[0], self.num_spots[1] + 1, (1,)).item()

        yy = torch.linspace(0, 1, H).view(H, 1).expand(H, W)
        xx = torch.linspace(0, 1, W).view(1, W).expand(H, W)

        highlight_map = torch.zeros(H, W)

        for _ in range(n_spots):
            cx = torch.rand(1).item()
            cy = torch.rand(1).item()
            size = torch.empty(1).uniform_(self.size_range[0], self.size_range[1]).item()
            intensity = torch.empty(1).uniform_(self.intensity_range[0], self.intensity_range[1]).item()

            # Small, strong Gaussian spot.
            dist_sq = ((xx - cx)**2 + (yy - cy)**2) / (size**2)
            spot = torch.exp(-dist_sq * 2) * intensity
            highlight_map = torch.maximum(highlight_map, spot)

        # Apply only within the pixel region.
        highlight_map = highlight_map * cell_mask
        highlight_map = highlight_map.unsqueeze(0).expand(C, H, W)
        x = x + highlight_map * (1.0 - x)
        return x.clamp(0.0, 1.0)


class GrainNoise:
    """
    Film/sensor grain noise.
    Reproduces the noise texture seen in real photographs.
    Applied only within the pixel region.
    """
    def __init__(self, intensity_range=(0.03, 0.08), p=0.9, mask_threshold=0.08):
        self.intensity_range = intensity_range
        self.p = p
        self.mask_threshold = mask_threshold

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape

        # Extract the pixel mask.
        cell_mask = _get_cell_mask(x, self.mask_threshold)
        cell_mask = cell_mask.unsqueeze(0).expand(C, H, W)

        intensity = torch.empty(1).uniform_(self.intensity_range[0], self.intensity_range[1]).item()
        noise = torch.randn_like(x) * intensity

        # Apply noise only within the pixel region.
        x = x + noise * cell_mask
        return x.clamp(0.0, 1.0)


class CellEdgeGradient:
    """
    Pixel-edge gradient effect.
    Reproduces pixels that are not perfectly flat, darkening toward the edges as in real photographs.
    """
    def __init__(self, num_cells=(5, 12), darken_range=(0.1, 0.3),
                 cell_size_range=(0.04, 0.08), p=0.6):
        self.num_cells = num_cells
        self.darken_range = darken_range
        self.cell_size_range = cell_size_range
        self.p = p

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape

        n_cells = torch.randint(self.num_cells[0], self.num_cells[1] + 1, (1,)).item()

        vignette_map = torch.ones(H, W)
        yy = torch.linspace(0, 1, H).view(H, 1).expand(H, W)
        xx = torch.linspace(0, 1, W).view(1, W).expand(H, W)

        for _ in range(n_cells):
            cx = torch.rand(1).item()
            cy = torch.rand(1).item()
            cell_size = torch.empty(1).uniform_(self.cell_size_range[0], self.cell_size_range[1]).item()
            darken = torch.empty(1).uniform_(self.darken_range[0], self.darken_range[1]).item()

            # Compute the distance from the pixel centre.
            dist = torch.sqrt((xx - cx)**2 + (yy - cy)**2)

            # Within the pixel region, darken progressively toward the edge.
            cell_mask = (dist < cell_size).float()
            edge_factor = (dist / cell_size).clamp(0, 1)
            local_darken = 1.0 - darken * edge_factor * cell_mask

            vignette_map = vignette_map * local_darken

        vignette_map = vignette_map.unsqueeze(0).expand(C, H, W)
        x = x * vignette_map
        return x.clamp(0.0, 1.0)


class ContrastEnhance:
    """Contrast increase - simulates the high contrast of real photographs."""
    def __init__(self, factor_range=(1.1, 1.4), p=0.6):
        self.factor_range = factor_range
        self.p = p

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        factor = torch.empty(1).uniform_(self.factor_range[0], self.factor_range[1]).item()

        # Increase contrast about the midpoint (0.5).
        x = (x - 0.5) * factor + 0.5
        return x.clamp(0.0, 1.0)


class ChromaticShift:
    """Small per-channel shift - chromatic aberration effect."""
    def __init__(self, max_shift=2, p=0.5):
        self.max_shift = max_shift
        self.p = p

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        C, H, W = x.shape
        result = x.clone()

        for c in range(C):
            shift_y = torch.randint(-self.max_shift, self.max_shift + 1, (1,)).item()
            shift_x = torch.randint(-self.max_shift, self.max_shift + 1, (1,)).item()
            result[c] = torch.roll(x[c], shifts=(shift_y, shift_x), dims=(0, 1))

        return result


class WhiteBalanceShift:
    """White-balance shift - an overall change in colour tone."""
    def __init__(self, intensity=0.15, p=0.7):
        self.intensity = intensity
        self.p = p

    def __call__(self, x: torch.Tensor):
        if torch.rand(1).item() > self.p:
            return x

        # Apply a different scale factor to each RGB channel.
        r_scale = 1.0 + (torch.rand(1).item() - 0.5) * 2 * self.intensity
        g_scale = 1.0 + (torch.rand(1).item() - 0.5) * 2 * self.intensity
        b_scale = 1.0 + (torch.rand(1).item() - 0.5) * 2 * self.intensity

        x[0] = x[0] * r_scale
        x[1] = x[1] * g_scale
        x[2] = x[2] * b_scale

        return x.clamp(0.0, 1.0)


def get_transforms():
    """Heavy augmentation that narrows the sim-to-real gap.

    Mirrors the characteristics of real photographs:
    - vivid colour (increased saturation)
    - rim light along pixel edges from illumination
    - directional highlights and colour wash-out
    - radial highlight at the pixel centre
    - white specular reflections
    - grain noise, applied only inside pixels

    Every effect is confined to pixel regions; the black grid mask survives.
    """
    train_transform = transforms.Compose([
        # 1. Resize.
        transforms.Resize((224, 224)),

        # 2. Colour bleeding (applied at the PIL-image stage).
        ColorBleed(blur_range=(1, 2), p=0.5),

        # 3. Blur (camera focus issues) - lower probability.
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 1.0))
        ], p=0.3),

        # 4. Colour distortion.
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.3,  # increase contrast
            saturation=0.4,  # stronger saturation variation
            hue=0.08
        ),

        # 5. Convert to tensor.
        transforms.ToTensor(),

        # 6. Increase saturation (the vivid colours of real photographs).
        SaturateEnhance(factor_range=(1.2, 1.5), p=0.7),

        # 7. Pixel-edge rim light <- newly added.
        CellRimLight(rim_width=3, intensity_range=(0.2, 0.4), p=0.7),

        # 8. Directional pixel highlight + wash-out <- newly added.
        DirectionalCellHighlight(intensity_range=(0.12, 0.3), washout_range=(0.1, 0.3), p=0.7),

        # 9. Pixel-centre highlight <- newly added.
        CellCenterHighlight(intensity_range=(0.25, 0.5), radius_range=(0.012, 0.03), p=0.7),

        # 10. Increase contrast.
        ContrastEnhance(factor_range=(1.1, 1.25), p=0.6),

        # 11. White specular highlight.
        WhiteSpecularHighlight(num_spots=(10, 25), intensity_range=(0.4, 0.8),
                               size_range=(0.005, 0.015), p=0.8),

        # 12. White-balance shift.
        WhiteBalanceShift(intensity=0.1, p=0.5),

        # 13. Uneven lighting (mild).
        UnevenLighting(intensity=0.12, p=0.4),

        # 14. Low-frequency blotch noise.
        RandomLowFreqBlotches(scale=0.25, patch_size=6, p=0.5),

        # 15. Chromatic aberration (subtle per-channel shift).
        ChromaticShift(max_shift=1, p=0.3),

        # 16. Grain noise <- strengthened.
        GrainNoise(intensity_range=(0.04, 0.09), p=0.9),

        # 16. Normalisation (ImageNet).
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    # Transform for validation/testing (no augmentation).
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_transform, val_transform


def get_inference_transform():
    """Inference transform (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    ])


class CV2FastTransform:
    """Fast cv2-based transform (converts directly to a tensor without PIL)."""
    def __init__(self, size=224, normalize=False):
        self.size = size
        self.normalize = normalize
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __call__(self, image):
        # image: numpy array (H, W, C) RGB, uint8
        # Resize
        if image.shape[0] != self.size or image.shape[1] != self.size:
            image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_LINEAR)

        # To tensor: (H, W, C) -> (C, H, W), [0, 1]
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))  # HWC -> CHW

        if self.normalize:
            image = (image - self.mean.reshape(3, 1, 1)) / self.std.reshape(3, 1, 1)

        return torch.from_numpy(image.copy())  # copy for contiguous memory


def get_fast_transforms():
    """
    Minimal CPU transform for GPU augmentation - fast cv2-based loading.
    Converts directly from numpy to a tensor without PIL.
    """
    train_transform = CV2FastTransform(size=224, normalize=False)  # normalisation happens on the GPU
    val_transform = CV2FastTransform(size=224, normalize=True)  # val is normalised here

    return train_transform, val_transform


class GPUAugmentation(nn.Module):
    """
    Kornia-based GPU data augmentation.
    Reproduces the same effects as the original CPU augmentation, batched on the GPU.
    """
    def __init__(self):
        super().__init__()

        # Base Kornia augmentation.
        self.color_jitter = K.ColorJitter(
            brightness=0.25,
            contrast=0.25,
            saturation=0.3,
            hue=0.1,
            p=0.8
        )

        self.gaussian_blur = K.RandomGaussianBlur(
            kernel_size=(3, 7),
            sigma=(0.1, 1.5),
            p=0.5
        )

        # Normalisation.
        self.normalize = K.Normalize(
            mean=torch.tensor([0.485, 0.456, 0.406]),
            std=torch.tensor([0.229, 0.224, 0.225])
        )

        # Custom augmentation parameters.
        self.desaturate_factor_range = (0.6, 0.95)
        self.desaturate_p = 0.7

        self.wb_intensity = 0.12
        self.wb_p = 0.6

        self.uneven_intensity = 0.25
        self.uneven_p = 0.7

        self.highlight_num_spots = (1, 3)
        self.highlight_intensity = 0.15
        self.highlight_size_range = (0.05, 0.12)
        self.highlight_p = 0.5

        self.blotch_scale = 0.5
        self.blotch_patch_size = 4
        self.blotch_p = 0.8

        self.chromatic_max_shift = 1
        self.chromatic_p = 0.4

        self.noise_std = 0.06

    def _desaturate_partial(self, x: torch.Tensor) -> torch.Tensor:
        """Partial desaturation (batched)."""
        B, C, H, W = x.shape
        device = x.device

        # Per-sample probability mask.
        mask = torch.rand(B, 1, 1, 1, device=device) < self.desaturate_p

        # Per-sample factor.
        factor = torch.empty(B, 1, 1, 1, device=device).uniform_(
            self.desaturate_factor_range[0], self.desaturate_factor_range[1]
        )

        # Compute grayscale.
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        gray = gray.expand(-1, C, -1, -1)

        # Apply the saturation reduction.
        result = x * factor + gray * (1 - factor)
        return torch.where(mask, result, x).clamp(0, 1)

    def _white_balance_shift(self, x: torch.Tensor) -> torch.Tensor:
        """White-balance shift (batched)."""
        B, C, H, W = x.shape
        device = x.device

        mask = torch.rand(B, 1, 1, 1, device=device) < self.wb_p

        # Per-channel scale.
        scales = 1.0 + (torch.rand(B, C, 1, 1, device=device) - 0.5) * 2 * self.wb_intensity

        result = x * scales
        return torch.where(mask, result, x).clamp(0, 1)

    def _uneven_lighting(self, x: torch.Tensor) -> torch.Tensor:
        """Uneven-lighting effect (batched)."""
        B, C, H, W = x.shape
        device = x.device

        mask = torch.rand(B, 1, 1, 1, device=device) < self.uneven_p

        # Build the coordinate grid.
        yy = torch.linspace(0, 1, H, device=device).view(1, 1, H, 1).expand(B, 1, H, W)
        xx = torch.linspace(0, 1, W, device=device).view(1, 1, 1, W).expand(B, 1, H, W)

        # Random direction and centre.
        direction = torch.rand(B, 1, 1, 1, device=device) * 2 * np.pi
        cx = torch.rand(B, 1, 1, 1, device=device)
        cy = torch.rand(B, 1, 1, 1, device=device)

        # Build the gradient.
        gradient = (xx - cx) * torch.cos(direction) + (yy - cy) * torch.sin(direction)
        gradient = gradient * self.uneven_intensity + 1.0
        gradient = gradient.clamp(0.7, 1.3)

        result = x * gradient
        return torch.where(mask, result, x).clamp(0, 1)

    def _local_highlight(self, x: torch.Tensor) -> torch.Tensor:
        """Localised highlight effect (batched)."""
        B, C, H, W = x.shape
        device = x.device

        mask = torch.rand(B, 1, 1, 1, device=device) < self.highlight_p

        # Build the coordinate grid.
        yy = torch.linspace(0, 1, H, device=device).view(1, H, 1).expand(B, H, W)
        xx = torch.linspace(0, 1, W, device=device).view(1, 1, W).expand(B, H, W)

        highlight = torch.zeros(B, 1, H, W, device=device)

        # Repeat up to the max spot count (simplified: same count for every sample).
        n_spots = torch.randint(self.highlight_num_spots[0], self.highlight_num_spots[1] + 1, (1,)).item()

        for _ in range(n_spots):
            cx = torch.rand(B, 1, 1, device=device)
            cy = torch.rand(B, 1, 1, device=device)
            size = torch.empty(B, 1, 1, device=device).uniform_(
                self.highlight_size_range[0], self.highlight_size_range[1]
            )
            intensity = torch.rand(B, 1, 1, device=device) * self.highlight_intensity

            dist = ((xx - cx)**2 + (yy - cy)**2) / (size**2)
            spot = torch.exp(-dist) * intensity
            highlight = highlight + spot.unsqueeze(1)

        result = x + highlight
        return torch.where(mask, result, x).clamp(0, 1)

    def _low_freq_blotches(self, x: torch.Tensor) -> torch.Tensor:
        """Low-frequency blotch noise (batched)."""
        B, C, H, W = x.shape
        device = x.device

        mask = torch.rand(B, 1, 1, 1, device=device) < self.blotch_p

        h_small = max(2, H // self.blotch_patch_size)
        w_small = max(2, W // self.blotch_patch_size)

        noise_small = torch.randn(B, 1, h_small, w_small, device=device) * self.blotch_scale
        noise = F.interpolate(noise_small, size=(H, W), mode='bilinear', align_corners=False)

        blotch_mask = (1.0 + noise).clamp(0.4, 1.6)
        result = x * blotch_mask

        return torch.where(mask, result, x).clamp(0, 1)

    def _chromatic_shift(self, x: torch.Tensor) -> torch.Tensor:
        """Chromatic aberration effect (batched)."""
        B, C, H, W = x.shape
        device = x.device

        mask = torch.rand(B, device=device) < self.chromatic_p

        result = x.clone()
        for c in range(C):
            shift_y = torch.randint(-self.chromatic_max_shift, self.chromatic_max_shift + 1, (1,)).item()
            shift_x = torch.randint(-self.chromatic_max_shift, self.chromatic_max_shift + 1, (1,)).item()
            shifted = torch.roll(x[:, c], shifts=(shift_y, shift_x), dims=(1, 2))
            result[:, c] = torch.where(mask.view(-1, 1, 1), shifted, x[:, c])

        return result

    def _add_noise(self, x: torch.Tensor) -> torch.Tensor:
        """Add high-frequency noise."""
        noise = torch.randn_like(x) * self.noise_std
        return (x + noise).clamp(0, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) tensor, in [0, 1]
        Returns:
            the augmented tensor (normalisation included)
        """
        # 1. Base Kornia augmentation.
        x = self.gaussian_blur(x)
        x = self.color_jitter(x)

        # 2. Custom augmentation (batched on the GPU).
        x = self._desaturate_partial(x)
        x = self._white_balance_shift(x)
        x = self._uneven_lighting(x)
        x = self._local_highlight(x)
        x = self._low_freq_blotches(x)
        x = self._chromatic_shift(x)
        x = self._add_noise(x)

        # 3. Normalisation.
        x = self.normalize(x)

        return x
