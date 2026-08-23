import os
from typing import Tuple
import numpy as np
import cv2
import torch

from .. import paths

# ============================================================
# Fast hex pixel detection
# ============================================================
def detect_hex_cells_fast(
    img_path,
    thresh=10,
    min_area=200,
    area_tolerance=0.5,
    downscale=0.7
):
    """Fast hexagonal-pixel candidate detection based on connected components.

    Returns:
        centers: (N,2) in (y,x) pixel coords
        areas: (N,) or None
    """
    # Handle transparent PNGs: read with IMREAD_UNCHANGED to check the alpha channel.
    img_raw = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img_raw is None:
        raise FileNotFoundError(img_path)

    # If an alpha channel is present, composite onto a black background (for pixel detection - bright-region detection).
    if img_raw.ndim == 3 and img_raw.shape[2] == 4:
        # BGRA -> split off the alpha channel.
        bgr = img_raw[:, :, :3]
        alpha = img_raw[:, :, 3:4].astype(np.float32) / 255.0
        # Composite onto a black background (0,0,0) - needed for threshold-based detection.
        img_bgr = (bgr.astype(np.float32) * alpha).astype(np.uint8)
    elif img_raw.ndim == 2:
        # Grayscale -> convert to BGR.
        img_bgr = cv2.cvtColor(img_raw, cv2.COLOR_GRAY2BGR)
    else:
        img_bgr = img_raw

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if downscale != 1.0:
        small = cv2.resize(gray, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA)
    else:
        small = gray

    _, bin_mask = cv2.threshold(small, thresh, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    N, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)

    areas = stats[1:, cv2.CC_STAT_AREA]
    centers = centroids[1:]  # (x,y)

    valid = areas >= min_area
    if valid.sum() == 0:
        return np.zeros((0, 2)), None

    areas = areas[valid]
    centers = centers[valid]

    mean_area = areas.mean()
    lower = mean_area * (1.0 - area_tolerance)
    upper = mean_area * (1.0 + area_tolerance)
    uniform = (areas >= lower) & (areas <= upper)
    centers = centers[uniform]

    if downscale != 1.0:
        centers = centers / downscale

    # (x,y) -> (y,x)
    if len(centers) > 0:
        centers = np.stack([centers[:, 1], centers[:, 0]], axis=1)

    return centers, areas


# ============================================================
# Sort hex grid (assume 60 = 6 rows x 10 cols)
# ============================================================
def sort_hex_grid(centers, expected_n=60):
    """Sort the hexagonal pixels into a consistent order."""
    N = len(centers)
    if N == 0:
        return centers

    centers = np.asarray(centers)

    if N != expected_n:
        idx = np.lexsort((centers[:, 1], centers[:, 0]))
        return centers[idx]

    idx_y = np.argsort(centers[:, 0])
    centers_sorted = centers[idx_y]

    rows = []
    per_row = expected_n // 6  # 10
    for i in range(6):
        row = centers_sorted[i * per_row:(i + 1) * per_row]
        row = row[np.argsort(row[:, 1])]
        rows.append(row)

    return np.vstack(rows)


# ============================================================
# centers -> grid_sample normalized coords
# ============================================================
def normalize_centers(centers, orig_H, orig_W, out_H=224, out_W=224):
    """centers (y,x) in original pixels -> (1,N,1,2) in [-1,1] (y,x)."""
    centers = np.asarray(centers, dtype=np.float32)
    ys = centers[:, 0] * (out_H / orig_H)
    xs = centers[:, 1] * (out_W / orig_W)

    y_norm = (ys / (out_H - 1)) * 2.0 - 1.0
    x_norm = (xs / (out_W - 1)) * 2.0 - 1.0

    coords = np.stack([y_norm, x_norm], axis=1)  # (N,2)
    coords_t = torch.tensor(coords, dtype=torch.float32)
    return coords_t.unsqueeze(0).unsqueeze(2)     # (1,N,1,2)


# ============================================================
# Template auto build / load
# ============================================================
def auto_build_hex_template(data_dir="./data", save_path=paths.HEX_TEMPLATE, holes_path=paths.HOLES_PNG):
    """Auto-generate a template from the first PNG in data_dir or from holes_only.png, and save it as an npz."""
    print("hex_template.npz not found -> attempting auto-generation...")

    img_path = None

    # 1st priority: holes_only.png (best for alpha-channel-based detection).
    if holes_path and os.path.exists(holes_path):
        img_path = holes_path
        print(f"Using holes_only.png: {holes_path}")
    else:
        # 2nd priority: the first PNG in data_dir.
        if os.path.isdir(data_dir):
            for f in os.listdir(data_dir):
                if f.endswith(".png"):
                    img_path = os.path.join(data_dir, f)
                    break

    if img_path is None:
        raise RuntimeError("No PNG found for template auto-generation (holes_only.png or data_dir)")

    img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image for template: {img_path}")
    orig_H, orig_W = img_bgr.shape[:2]

    centers, _ = detect_hex_cells_fast(img_path)
    if len(centers) == 0:
        raise RuntimeError("Hex detection failed during template auto-build")

    centers_sorted = sort_hex_grid(centers)
    np.savez(save_path, centers=centers_sorted, orig_H=orig_H, orig_W=orig_W)
    print(f"hex_template.npz auto-generation complete -> {save_path}")

    return centers_sorted, orig_H, orig_W


def load_or_build_template(template_path=paths.HEX_TEMPLATE, data_dir="./data", holes_path=paths.HOLES_PNG):
    """Load the template (npz) if it exists; otherwise auto-generate it from data_dir or holes_only.png."""
    if os.path.exists(template_path):
        print(f"Found {template_path} -> loading it.")
        data = np.load(template_path)
        centers = data["centers"]
        orig_H = int(data["orig_H"])
        orig_W = int(data["orig_W"])
        return centers, orig_H, orig_W

    centers, orig_H, orig_W = auto_build_hex_template(
        data_dir=data_dir, save_path=template_path, holes_path=holes_path
    )
    return centers, orig_H, orig_W


# ============================================================
# Template alignment from detected pixels
# ============================================================
def find_nearest_template_matches(
    detected_centers: np.ndarray,
    scaled_tmpl: np.ndarray,
    max_dist_ratio: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the nearest template pixel for each detected pixel.

    Args:
        detected_centers: (N, 2) [y, x]
        scaled_tmpl: (60, 2) [y, x] - the roughly scaled template
        max_dist_ratio: maximum allowed distance, as a ratio of the average spacing

    Returns:
        det_matched: matched detected-pixel coordinates (M, 2)
        tmpl_matched: matched template-pixel coordinates (M, 2)
        tmpl_indices: matched template indices (M,)
    """
    from scipy.spatial.distance import cdist

    # Compute the average distance between template pixels (used as the threshold).
    tmpl_dists = cdist(scaled_tmpl, scaled_tmpl)
    np.fill_diagonal(tmpl_dists, np.inf)
    avg_spacing = np.min(tmpl_dists, axis=1).mean()
    max_dist = avg_spacing * max_dist_ratio

    # Find the nearest template pixel for each detected pixel.
    dists = cdist(detected_centers, scaled_tmpl)  # (N, 60)
    nearest_idx = np.argmin(dists, axis=1)  # (N,)
    nearest_dist = dists[np.arange(len(detected_centers)), nearest_idx]  # (N,)

    # Keep only matches whose distance is within the threshold.
    valid = nearest_dist < max_dist

    # If multiple detections match the same template pixel, keep only the closest one.
    det_matched = []
    tmpl_matched = []
    tmpl_indices = []
    used_tmpl = set()

    # Process in order of increasing distance.
    order = np.argsort(nearest_dist)
    for i in order:
        if not valid[i]:
            continue
        tidx = nearest_idx[i]
        if tidx in used_tmpl:
            continue
        used_tmpl.add(tidx)
        det_matched.append(detected_centers[i])
        tmpl_matched.append(scaled_tmpl[tidx])
        tmpl_indices.append(tidx)

    if len(det_matched) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,), dtype=int)

    return (
        np.array(det_matched, dtype=np.float32),
        np.array(tmpl_matched, dtype=np.float32),
        np.array(tmpl_indices, dtype=int),
    )


def estimate_initial_scale_from_spacing(
    detected_centers: np.ndarray,
    tmpl_centers: np.ndarray,
) -> Tuple[float, float]:
    """Compare the spacing of detected pixels against template pixels to estimate an initial scale.

    Returns:
        (scale_y, scale_x)
    """
    from scipy.spatial.distance import cdist

    def get_median_nn_dist(pts):
        if len(pts) < 2:
            return 0.0
        dists = cdist(pts, pts)
        np.fill_diagonal(dists, np.inf)
        nn_dists = np.min(dists, axis=1)
        return float(np.median(nn_dists))

    det_spacing = get_median_nn_dist(detected_centers)
    tmpl_spacing = get_median_nn_dist(tmpl_centers)

    if tmpl_spacing < 1e-6 or det_spacing < 1e-6:
        return 1.0, 1.0

    scale = det_spacing / tmpl_spacing
    return scale, scale


def estimate_initial_transform_bbox(
    detected_centers: np.ndarray,
    tmpl_centers: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Estimate a transform that fits the bounding box of the detected pixels to the template.

    Returns:
        (scale_y, scale_x, offset_y, offset_x)
    """
    if len(detected_centers) < 2:
        return 1.0, 1.0, 0.0, 0.0

    # Extent of the detected pixels.
    det_min_y, det_min_x = detected_centers.min(axis=0)
    det_max_y, det_max_x = detected_centers.max(axis=0)
    det_range_y = det_max_y - det_min_y
    det_range_x = det_max_x - det_min_x

    # Extent of the template pixels.
    tmpl_min_y, tmpl_min_x = tmpl_centers.min(axis=0)
    tmpl_max_y, tmpl_max_x = tmpl_centers.max(axis=0)
    tmpl_range_y = tmpl_max_y - tmpl_min_y
    tmpl_range_x = tmpl_max_x - tmpl_min_x

    # Compute the scale.
    scale_y = det_range_y / tmpl_range_y if tmpl_range_y > 1 else 1.0
    scale_x = det_range_x / tmpl_range_x if tmpl_range_x > 1 else 1.0

    # If the two axis scales disagree by more than 30% of the larger one,
    # replace both with their mean.
    if abs(scale_y - scale_x) > 0.3 * max(scale_y, scale_x):
        avg_scale = (scale_y + scale_x) / 2
        scale_y = scale_x = avg_scale

    # Offset: align the detected centre with the scaled template centre.
    det_center_y = (det_min_y + det_max_y) / 2
    det_center_x = (det_min_x + det_max_x) / 2

    tmpl_center_y = (tmpl_min_y + tmpl_max_y) / 2 * scale_y
    tmpl_center_x = (tmpl_min_x + tmpl_max_x) / 2 * scale_x

    offset_y = det_center_y - tmpl_center_y
    offset_x = det_center_x - tmpl_center_x

    return scale_y, scale_x, offset_y, offset_x


def align_template_to_detected(
    detected_centers: np.ndarray,
    tmpl_centers: np.ndarray,
    tmpl_H: int,
    tmpl_W: int,
    img_H: int,
    img_W: int,
    min_detected: int = 3,
    max_iters: int = 5,
    return_match_info: bool = False,
) -> np.ndarray | Tuple[np.ndarray, dict]:
    """Match detected pixels against template pixels and align them with an affine transformation.

    Performs ICP-style iterative alignment to improve accuracy.

    Args:
        detected_centers: detected pixel coordinates (N, 2) [y, x]
        tmpl_centers: template pixel coordinates (60, 2) [y, x]
        tmpl_H, tmpl_W: template image size
        img_H, img_W: current image size
        min_detected: minimum number of detected pixels
        max_iters: maximum number of alignment iterations
        return_match_info: if True, also return matching info

    Returns:
        aligned_centers: aligned coordinates of the 60 pixels (60, 2) [y, x]
        match_info (optional): {"num_matched": int, "method": str}
    """
    detected_centers = np.asarray(detected_centers, dtype=np.float32)
    tmpl_centers = np.asarray(tmpl_centers, dtype=np.float32)

    match_info = {"num_matched": 0, "method": "scale_only", "iterations": 0}

    # Base scale (ratio of image sizes).
    base_scale_y = img_H / tmpl_H
    base_scale_x = img_W / tmpl_W

    # If too few pixels were detected, fall back to simple scaling.
    if len(detected_centers) < min_detected:
        aligned = tmpl_centers.copy()
        aligned[:, 0] *= base_scale_y
        aligned[:, 1] *= base_scale_x
        if return_match_info:
            return aligned, match_info
        return aligned

    # Step 1: try several initialisation methods and pick the best one.

    # Method 1: spacing-based scale + centre alignment.
    spacing_scale_y, spacing_scale_x = estimate_initial_scale_from_spacing(
        detected_centers, tmpl_centers
    )
    if spacing_scale_y < 0.3 or spacing_scale_y > 3.0:
        spacing_scale_y = base_scale_y
    if spacing_scale_x < 0.3 or spacing_scale_x > 3.0:
        spacing_scale_x = base_scale_x

    init1 = tmpl_centers.copy()
    init1[:, 0] *= spacing_scale_y
    init1[:, 1] *= spacing_scale_x
    det_center = np.mean(detected_centers, axis=0)
    init1 += (det_center - np.mean(init1, axis=0))

    # Method 2: bounding-box-based transform.
    bbox_scale_y, bbox_scale_x, bbox_off_y, bbox_off_x = estimate_initial_transform_bbox(
        detected_centers, tmpl_centers
    )
    if bbox_scale_y < 0.3 or bbox_scale_y > 3.0:
        bbox_scale_y = base_scale_y
    if bbox_scale_x < 0.3 or bbox_scale_x > 3.0:
        bbox_scale_x = base_scale_x

    init2 = tmpl_centers.copy()
    init2[:, 0] = init2[:, 0] * bbox_scale_y + bbox_off_y
    init2[:, 1] = init2[:, 1] * bbox_scale_x + bbox_off_x

    # Method 3: image-size-ratio scale + centre alignment.
    init3 = tmpl_centers.copy()
    init3[:, 0] *= base_scale_y
    init3[:, 1] *= base_scale_x
    init3 += (det_center - np.mean(init3, axis=0))

    # Check the match count for each initialisation and pick the best one.
    best_init = init1
    best_matches = 0

    for init_candidate in [init1, init2, init3]:
        matched, _, _ = find_nearest_template_matches(
            detected_centers, init_candidate, max_dist_ratio=0.8
        )
        if len(matched) > best_matches:
            best_matches = len(matched)
            best_init = init_candidate

    current_aligned = best_init.copy()

    # Step 2: ICP-style iterative alignment.
    best_aligned = current_aligned.copy()
    best_num_matches = 0

    for iteration in range(max_iters):
        # Find matches.
        det_matched, tmpl_matched, _ = find_nearest_template_matches(
            detected_centers, current_aligned, max_dist_ratio=0.5
        )

        if len(det_matched) < 3:
            break

        # Update when more matches are found.
        if len(det_matched) > best_num_matches:
            best_num_matches = len(det_matched)
            match_info["num_matched"] = best_num_matches
            match_info["iterations"] = iteration + 1

        # Estimate the affine transformation.
        src_pts = tmpl_matched[:, ::-1].reshape(-1, 1, 2)  # [x, y]
        dst_pts = det_matched[:, ::-1].reshape(-1, 1, 2)   # [x, y]

        # Estimate with RANSAC.
        M, inliers = cv2.estimateAffinePartial2D(
            src_pts, dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=12.0,
            maxIters=1000,
            confidence=0.99
        )

        used_method = "affine_partial"
        if M is None or inliers is None or inliers.sum() < 3:
            # Fall back to the full affine model if the partial one fails.
            M, inliers = cv2.estimateAffine2D(
                src_pts, dst_pts,
                method=cv2.RANSAC,
                ransacReprojThreshold=15.0,
                maxIters=1000,
                confidence=0.99
            )
            used_method = "affine_full"

        if M is None:
            match_info["method"] = "center_align"
            break

        match_info["method"] = used_method

        # Apply the transform (to current_aligned - coordinates already scaled).
        aligned_xy = current_aligned[:, ::-1]  # [x, y]
        ones = np.ones((len(aligned_xy), 1), dtype=np.float32)
        aligned_h = np.hstack([aligned_xy, ones])
        transformed_xy = (M @ aligned_h.T).T
        new_aligned = transformed_xy[:, ::-1].astype(np.float32)  # [y, x]

        # Convergence check (stop if the change from the previous iteration is small).
        diff = np.abs(new_aligned - current_aligned).mean()
        current_aligned = new_aligned
        best_aligned = new_aligned.copy()

        if diff < 1.0:  # Converged if the average change is under 1 pixel.
            break

    if return_match_info:
        return best_aligned, match_info
    return best_aligned


# ============================================================
# Global template cache
# ============================================================
_TEMPLATE_CACHE = {
    "centers": None,
    "orig_H": None,
    "orig_W": None,
}


def get_or_build_template(template_path=paths.HEX_TEMPLATE, data_dir: str = "./data"):
    """Fetch the template from the cache, or load/generate it."""
    global _TEMPLATE_CACHE

    if _TEMPLATE_CACHE["centers"] is not None:
        return _TEMPLATE_CACHE["centers"], _TEMPLATE_CACHE["orig_H"], _TEMPLATE_CACHE["orig_W"]

    centers, orig_H, orig_W = load_or_build_template(template_path, data_dir)
    _TEMPLATE_CACHE["centers"] = centers
    _TEMPLATE_CACHE["orig_H"] = orig_H
    _TEMPLATE_CACHE["orig_W"] = orig_W

    return centers, orig_H, orig_W


def set_template_cache(centers: np.ndarray, orig_H: int, orig_W: int):
    """Set the template cache directly from outside."""
    global _TEMPLATE_CACHE
    _TEMPLATE_CACHE["centers"] = np.asarray(centers, dtype=np.float32)
    _TEMPLATE_CACHE["orig_H"] = int(orig_H)
    _TEMPLATE_CACHE["orig_W"] = int(orig_W)


# ============================================================
# Convenience: prepare centers for a given image path
# ============================================================
def prepare_centers_for_image_path(
    img_path: str,
    expected_n: int = 60,
    out_H: int = 224,
    out_W: int = 224,
    device: torch.device | None = None,
    use_template_fallback: bool = True,
    template_path=paths.HEX_TEMPLATE,
    data_dir: str = "./data",
):
    """Generate centers_sorted and centers_norm from a single image path.

    Falls back to the template if fewer pixels than expected_n are detected.

    Returns:
        centers_sorted: (N,2) numpy, (y,x) in original pixels
        centers_norm: (1,N,1,2) torch float in [-1,1] (y,x)
        orig_H, orig_W: original image size
    """
    # Check the image size.
    img_raw = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img_raw is None:
        raise FileNotFoundError(img_path)

    # If an alpha channel is present, composite onto a black background (for pixel detection).
    if img_raw.ndim == 3 and img_raw.shape[2] == 4:
        bgr = img_raw[:, :, :3]
        alpha = img_raw[:, :, 3:4].astype(np.float32) / 255.0
        img_bgr = (bgr.astype(np.float32) * alpha).astype(np.uint8)
    elif img_raw.ndim == 2:
        img_bgr = cv2.cvtColor(img_raw, cv2.COLOR_GRAY2BGR)
    else:
        img_bgr = img_raw

    orig_H, orig_W = img_bgr.shape[:2]

    # Attempt pixel detection.
    centers, _ = detect_hex_cells_fast(img_path)
    detected_n = len(centers) if centers is not None else 0

    # Fall back to the template if detection fails or finds too few pixels.
    if detected_n < expected_n and use_template_fallback:
        try:
            tmpl_centers, tmpl_H, tmpl_W = get_or_build_template(template_path, data_dir)

            # Scale the template coordinates to match the current image size.
            if tmpl_H != orig_H or tmpl_W != orig_W:
                scale_y = orig_H / tmpl_H
                scale_x = orig_W / tmpl_W
                centers_sorted = tmpl_centers.copy()
                centers_sorted[:, 0] *= scale_y
                centers_sorted[:, 1] *= scale_x
            else:
                centers_sorted = tmpl_centers.copy()

            centers_sorted = np.asarray(centers_sorted, dtype=np.float32)
        except Exception as e:
            # If the template also fails, fall back to whatever was detected.
            if detected_n > 0:
                centers_sorted = sort_hex_grid(centers, expected_n=expected_n)
            else:
                return np.zeros((0, 2), dtype=np.float32), None, orig_H, orig_W
    else:
        if detected_n == 0:
            return np.zeros((0, 2), dtype=np.float32), None, orig_H, orig_W
        centers_sorted = sort_hex_grid(centers, expected_n=expected_n)

    centers_norm = normalize_centers(
        centers_sorted,
        orig_H=orig_H,
        orig_W=orig_W,
        out_H=out_H,
        out_W=out_W
    )
    if device is not None:
        centers_norm = centers_norm.to(device)
    return centers_sorted, centers_norm, orig_H, orig_W
