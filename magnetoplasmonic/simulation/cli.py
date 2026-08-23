"""Generate a magnetic-field plot and circular plasmonic color patterns.

Example
-------
python scripts/simulate.py --key IIORORIL

Outputs are written to ``outputs/<KEY>/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import magpylib as mag
import matplotlib.colors as mcol
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle
from PIL import Image

from .. import paths
from . import physics
from .physics import (
    CHAR_TO_CODE,
    INNER_RADIUS,
    M0,
    NUM_MAGNETS,
    OUTER_RADIUS,
    SIDE_LEN,
    THICKNESS,
    rot,
)
from .palettes import (
    CIRCULAR_DUAL_POLARIZER_COLORS_HEX,
    CIRCULAR_SINGLE_OUTPUT_0_COLORS_HEX,
    CIRCULAR_SINGLE_OUTPUT_90_COLORS_HEX,
    DEFAULT_DUAL_OUTPUT_ANGLE,
    DUAL_GAMMA,
    DUAL_TAU,
    DUAL_Z_ALIGNED_COLOR,
    PLASMONIC_TAG_GAMMA,
    PLASMONIC_TAG_TAU,
    PLASMONIC_TAG_Z_ALIGNED_COLOR,
    SINGLE_GAMMA,
    SINGLE_TAU,
    SINGLE_Z_ALIGNED_COLOR,
    TAG_DUAL_OUTPUT_POLARIZER_PALETTES,
    TAG_SINGLE_OUTPUT_0_COLORS_HEX,
    TAG_SINGLE_OUTPUT_90_COLORS_HEX,
)


# -----------------------------------------------------------------------------
# Simulation parameters
# -----------------------------------------------------------------------------
# Geometry constants, CHAR_TO_CODE, and rot() now live in physics.py, the
# module shared with dataset.py. They are re-exported above so existing
# callers of magnetoplasmonic.simulation.cli.<NAME> keep working.

# A small transparent margin makes the disk fill almost the entire saved image.
DISK_PADDING = 0.03
# Colour-map disk radius. This is independent of the physical magnet-ring radius.
DEFAULT_DISK_RADIUS = 1.9

# Original plasmonic-tag mask settings from scripts/generate_data.py.
DEFAULT_MASK_SCALE = 0.5
DEFAULT_MASK_RES_FACTOR = 2
DEFAULT_TEMPLATE_DIR = paths.TEMPLATES_DIR
DEFAULT_Z_PLANE = 1.2
DEFAULT_TAG_Z_PLANE = 0.5
# The supplied/original tag algorithm maps its whole mask canvas to -3.5..3.5.
PLASMONIC_TAG_GRID_LIMIT = OUTER_RADIUS + 2.0


def validate_key(code_string: str) -> str:
    """Validate and normalise an eight-character magnetic configuration."""
    key = code_string.strip().upper()

    if len(key) != NUM_MAGNETS:
        raise ValueError(
            f"A magnetic configuration must contain exactly {NUM_MAGNETS} characters: {key!r}"
        )

    invalid = sorted(set(key) - set(CHAR_TO_CODE))
    if invalid:
        raise ValueError(
            "Unsupported orientation code(s): "
            + ", ".join(invalid)
            + ". Allowed codes are I, L, O, R, N, and B."
        )

    return key


def create_magnets(code_string: str):
    """Create Magpylib magnets and plotting metadata for one magnetic configuration."""
    key = validate_key(code_string)
    arrangement = [CHAR_TO_CODE[char] for char in key]

    sites = physics.ring_geometry()
    magnets = physics.create_magnets(arrangement)

    metadata = []

    for site, code in zip(sites, arrangement):
        cx, cy = site["x"], site["y"]
        frame_angle = site["frame_angle"]
        inward = site["inward"]

        # B: blocked position. Draw the frame but do not create a magnet.
        if code == 6:
            metadata.append(
                {
                    "x": cx,
                    "y": cy,
                    "vector": np.zeros(2),
                    "frame_angle": frame_angle,
                    "normal": False,
                    "blocked": True,
                }
            )
            continue

        # N: magnetisation normal to the xy plane (+z).
        if code == 5:
            metadata.append(
                {
                    "x": cx,
                    "y": cy,
                    "vector": np.zeros(2),
                    "frame_angle": frame_angle,
                    "normal": True,
                    "blocked": False,
                }
            )
            continue

        # I, L, O, R: in-plane magnetisation.
        magnet_vector = rot(inward, (code - 1) * 90)
        metadata.append(
            {
                "x": cx,
                "y": cy,
                "vector": magnet_vector,
                "frame_angle": frame_angle,
                "normal": False,
                "blocked": False,
            }
        )

    return magnets, metadata


def calculate_magnetic_field(
    code_string: str,
    z_plane: float = DEFAULT_Z_PLANE,
    grid_res: int = 500,
    grid_margin: float = 0.5,
):
    """Calculate Bx, By, and Bz once on the xy observation plane."""
    key = validate_key(code_string)
    magnets, metadata = create_magnets(key)

    grid_limit = OUTER_RADIUS + grid_margin
    x_values = np.linspace(-grid_limit, grid_limit, grid_res)
    y_values = np.linspace(-grid_limit, grid_limit, grid_res)
    X, Y = np.meshgrid(x_values, y_values)

    positions = np.column_stack(
        [
            X.ravel(),
            Y.ravel(),
            np.full(X.size, z_plane),
        ]
    )

    if magnets:
        B = mag.getB(magnets, positions, sumup=True)
    else:
        # Handles the all-blocked key BBBBBBBB.
        B = np.zeros((positions.shape[0], 3), dtype=float)

    Bx, By, Bz = [B[:, axis].reshape(X.shape) for axis in range(3)]

    return {
        "key": key,
        "X": X,
        "Y": Y,
        "Bx": Bx,
        "By": By,
        "Bz": Bz,
        "magnets": magnets,
        "metadata": metadata,
        "z_plane": z_plane,
        "grid_res": grid_res,
        "grid_limit": grid_limit,
    }


def draw_magnet_background(ax, field, alpha: float = 0.6):
    """Draw the rings, magnet frames, and orientation indicators."""
    ax.set_aspect("equal")
    ax.add_patch(
        Circle((0, 0), OUTER_RADIUS, fill=False, edgecolor="black", alpha=alpha)
    )
    ax.add_patch(
        Circle((0, 0), INNER_RADIUS, fill=False, edgecolor="black", alpha=alpha)
    )

    for item in field["metadata"]:
        cx = item["x"]
        cy = item["y"]
        vector = item["vector"]

        frame = Rectangle(
            (-SIDE_LEN / 2, -SIDE_LEN / 2),
            SIDE_LEN,
            SIDE_LEN,
            color="gray",
            alpha=0.8 * alpha,
        )
        frame.set_transform(
            plt.matplotlib.transforms.Affine2D()
            .rotate_deg(item["frame_angle"])
            .translate(cx, cy)
            + ax.transData
        )
        ax.add_patch(frame)

        if item["blocked"]:
            ax.plot(
                cx,
                cy,
                marker="x",
                markersize=14,
                markeredgewidth=3,
                color="red",
            )
        elif item["normal"]:
            ax.plot(cx, cy, "o", ms=8, mfc="red", mec="black")
        else:
            unit = vector / np.linalg.norm(vector)
            arrow_length = 0.3
            start_x = cx - unit[0] * arrow_length / 2
            start_y = cy - unit[1] * arrow_length / 2
            ax.arrow(
                start_x,
                start_y,
                unit[0] * arrow_length,
                unit[1] * arrow_length,
                head_width=0.07,
                head_length=0.07,
                fc="red",
                ec="red",
                linewidth=4,
                length_includes_head=True,
            )

    limit = field["grid_limit"]
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.axis("off")


def save_magnetic_field_plot(field, output_path: Path, show: bool = False):
    """Save the in-plane Bx/By streamline plot."""
    fig, ax = plt.subplots(figsize=(7, 7), facecolor="white")
    ax.set_facecolor("white")
    draw_magnet_background(ax, field, alpha=0.6)
    ax.streamplot(
        field["X"],
        field["Y"],
        field["Bx"],
        field["By"],
        density=3,
        color="#708090",
        linewidth=1,
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    if show:
        plt.show()
    plt.close(fig)


def magnetic_field_to_plasmonic_color_patterns(
    field,
    disk_radius: float = DEFAULT_DISK_RADIUS,
):
    """Map a field using the original circular-pattern color libraries."""
    if disk_radius <= 0:
        raise ValueError("disk_radius must be greater than zero.")
    if disk_radius > field["grid_limit"]:
        raise ValueError(
            f"disk_radius={disk_radius} exceeds the calculated field range "
            f"({field['grid_limit']})."
        )

    Bx = field["Bx"]
    By = field["By"]
    Bz = field["Bz"]

    # Rod orientation is periodic over 180 degrees.
    theta = np.arctan2(By, Bx)
    theta_180 = np.degrees(np.mod(theta, np.pi))

    # Original Single mapping: fold 0–180 into the 0–90 range used by its
    # ten-color libraries.
    theta_single = np.where(theta_180 > 90.0, 180.0 - theta_180, theta_180)
    single_angle_normalised = np.clip(theta_single / 90.0, 0.0, 1.0)
    dual_angle_normalised = np.clip(theta_180 / 180.0, 0.0, 1.0)

    single_output_90_cmap = LinearSegmentedColormap.from_list(
        "circular_single_output_polarizer_90deg",
        CIRCULAR_SINGLE_OUTPUT_90_COLORS_HEX,
    )
    single_output_0_cmap = LinearSegmentedColormap.from_list(
        "circular_single_output_polarizer_0deg",
        CIRCULAR_SINGLE_OUTPUT_0_COLORS_HEX,
    )
    dual_cmap = LinearSegmentedColormap.from_list(
        "circular_dual_polarizer",
        CIRCULAR_DUAL_POLARIZER_COLORS_HEX,
    )
    single_output_90_rgb = single_output_90_cmap(single_angle_normalised)[..., :3]
    single_output_0_rgb = single_output_0_cmap(single_angle_normalised)[..., :3]
    dual_rgb = dual_cmap(dual_angle_normalised)[..., :3]

    # Smooth z-blending. Single and dual conditions use independent parameters.
    magnitude = np.sqrt(Bx**2 + By**2 + Bz**2) + 1e-12
    in_plane_ratio = np.sqrt(Bx**2 + By**2) / magnitude

    single_blend = np.maximum(
        (in_plane_ratio - SINGLE_TAU) / (1 - SINGLE_TAU),
        0.0,
    ) ** SINGLE_GAMMA
    single_blend = single_blend[..., None]
    single_z_rgb = np.array(mcol.to_rgb(SINGLE_Z_ALIGNED_COLOR))
    single_output_90_blended = (
        single_blend * single_output_90_rgb + (1 - single_blend) * single_z_rgb
    )
    single_output_0_blended = (
        single_blend * single_output_0_rgb + (1 - single_blend) * single_z_rgb
    )

    dual_blend = np.maximum(
        (in_plane_ratio - DUAL_TAU) / (1 - DUAL_TAU),
        0.0,
    ) ** DUAL_GAMMA
    dual_blend = dual_blend[..., None]
    dual_z_rgb = np.array(mcol.to_rgb(DUAL_Z_ALIGNED_COLOR))
    dual_blended = dual_blend * dual_rgb + (1 - dual_blend) * dual_z_rgb

    radius = np.sqrt(field["X"] ** 2 + field["Y"] ** 2)
    disk_mask = radius <= disk_radius

    single_output_90_disk = single_output_90_blended.copy()
    single_output_0_disk = single_output_0_blended.copy()
    dual_disk = dual_blended.copy()
    single_output_90_disk[~disk_mask] = 0.0
    single_output_0_disk[~disk_mask] = 0.0
    dual_disk[~disk_mask] = 0.0

    return {
        "single_output_polarizer_90deg": single_output_90_disk,
        "single_output_polarizer_0deg": single_output_0_disk,
        "dual_polarizer": dual_disk,
        "theta_180_deg": theta_180,
        "theta_single_deg": theta_single,
        "in_plane_ratio": in_plane_ratio,
        "disk_mask": disk_mask,
        "disk_radius": disk_radius,
    }


def save_plasmonic_color_pattern(
    rgb_pattern: np.ndarray,
    field,
    disk_mask: np.ndarray,
    disk_radius: float,
    output_path: Path,
    show: bool = False,
):
    """Save a tightly cropped circular plasmonic color pattern.

    Both polarizer conditions use this exact crop and alpha-mask procedure, so
    their canvas and physical disk diameters are identical.
    """
    crop_limit = min(field["grid_limit"], disk_radius + DISK_PADDING)
    x_values = field["X"][0, :]
    y_values = field["Y"][:, 0]
    columns = np.flatnonzero(np.abs(x_values) <= crop_limit)
    rows = np.flatnonzero(np.abs(y_values) <= crop_limit)

    if len(columns) == 0 or len(rows) == 0:
        raise RuntimeError("Circular-pattern crop is empty. Check the grid settings.")

    row_slice = slice(rows[0], rows[-1] + 1)
    column_slice = slice(columns[0], columns[-1] + 1)
    cropped_rgb = rgb_pattern[row_slice, column_slice]
    cropped_mask = disk_mask[row_slice, column_slice]

    rgb_uint8 = np.round(np.clip(cropped_rgb, 0.0, 1.0) * 255).astype(np.uint8)
    alpha_uint8 = cropped_mask.astype(np.uint8) * 255
    rgba = np.dstack([rgb_uint8, alpha_uint8])

    # Array row zero corresponds to negative y; flip it for a conventional image.
    rgba = np.flipud(rgba)
    Image.fromarray(rgba, mode="RGBA").save(output_path)

    if show:
        fig, ax = plt.subplots(figsize=(6, 6), facecolor="white")
        ax.imshow(rgba)
        ax.axis("off")
        plt.tight_layout(pad=0)
        plt.show()
        plt.close(fig)


def prepare_plasmonic_tag_masks(
    template_dir: str | Path = DEFAULT_TEMPLATE_DIR,
    mask_scale: float = DEFAULT_MASK_SCALE,
    mask_res_factor: int = DEFAULT_MASK_RES_FACTOR,
):
    """Load the original masks on the tag algorithm's high-resolution canvas.

    The supplied tag code multiplies both the resized mask and its surrounding
    canvas by ``mask_res_factor``. Thus the physical mask size remains fixed,
    while the field/color sampling resolution increases.
    """
    if mask_scale <= 0:
        raise ValueError("mask_scale must be greater than zero.")
    if mask_res_factor < 1:
        raise ValueError("mask_res_factor must be at least 1.")

    template_dir = Path(template_dir)
    structure_path = paths.asset(template_dir / "mask.png")
    circle_path = paths.asset(template_dir / "circle.png")

    structure_image = Image.open(structure_path).convert("RGBA")
    circle_image = Image.open(circle_path).convert("RGBA")

    if structure_image.size != circle_image.size:
        raise ValueError(
            "mask.png and circle.png must have identical dimensions, but got "
            f"{structure_image.size} and {circle_image.size}."
        )

    native_width, native_height = structure_image.size
    canvas_width = native_width * mask_res_factor
    canvas_height = native_height * mask_res_factor
    scaled_width = max(1, int(native_width * mask_scale * mask_res_factor))
    scaled_height = max(1, int(native_height * mask_scale * mask_res_factor))

    structure_resized = structure_image.resize(
        (scaled_width, scaled_height),
        Image.Resampling.NEAREST,
    )
    circle_resized = circle_image.resize(
        (scaled_width, scaled_height),
        Image.Resampling.NEAREST,
    )

    x_offset = (canvas_width - scaled_width) // 2
    y_offset = (canvas_height - scaled_height) // 2

    structure_mask = np.zeros((canvas_height, canvas_width), dtype=bool)
    circle_mask = np.zeros((canvas_height, canvas_width), dtype=bool)

    structure_alpha = np.asarray(structure_resized)[..., 3] > 0
    circle_alpha = np.asarray(circle_resized)[..., 3] > 0

    structure_mask[
        y_offset:y_offset + scaled_height,
        x_offset:x_offset + scaled_width,
    ] = structure_alpha
    circle_mask[
        y_offset:y_offset + scaled_height,
        x_offset:x_offset + scaled_width,
    ] = circle_alpha

    return {
        "structure_mask": structure_mask,
        "circle_mask": circle_mask,
        "canvas_size": (canvas_width, canvas_height),
        "native_template_size": (native_width, native_height),
        "mask_scale": mask_scale,
        "mask_res_factor": mask_res_factor,
        "template_dir": template_dir,
    }


def interpolate_angle_palette(
    angle_degrees: np.ndarray,
    maximum_angle: float,
    colors_hex: list[str],
) -> np.ndarray:
    """Piecewise-linearly interpolate an experimental angle/color library."""
    palette = np.asarray([mcol.to_rgb(color) for color in colors_hex])
    palette_position = np.interp(
        angle_degrees,
        np.linspace(0.0, maximum_angle, len(palette)),
        np.arange(len(palette)),
    )
    lower_index = np.clip(
        np.floor(palette_position).astype(int),
        0,
        len(palette) - 1,
    )
    upper_index = np.clip(
        np.ceil(palette_position).astype(int),
        0,
        len(palette) - 1,
    )
    fraction = (palette_position - lower_index)[..., None]
    return (
        (1.0 - fraction) * palette[lower_index]
        + fraction * palette[upper_index]
    )


def normalize_dual_output_angle(angle: int) -> int:
    """Return the 0-179 degree key used by the final Dual tag library."""
    normalized_angle = angle % 180
    if normalized_angle not in TAG_DUAL_OUTPUT_POLARIZER_PALETTES:
        available = ", ".join(
            str(value) for value in sorted(TAG_DUAL_OUTPUT_POLARIZER_PALETTES)
        )
        raise ValueError(
            f"No Dual Plasmonic-tag library for {angle} degrees. "
            f"Available library angles are: {available}. "
            "The equivalent negative angles -60 and -30 are also accepted."
        )
    return normalized_angle


def calculate_plasmonic_tag_color_map(
    code_string: str,
    tag_masks,
    z_plane: float = DEFAULT_TAG_Z_PLANE,
    dual_output_angle: int = DEFAULT_DUAL_OUTPUT_ANGLE,
):
    """Calculate final Dual and Single tag color maps on mask coordinates.

    The field is sampled once on the high-resolution tag canvas. A requested
    angle selects one of the six Dual libraries, while both Single libraries
    are mapped from the same field every time.
    """
    key = validate_key(code_string)
    dual_library_angle = normalize_dual_output_angle(dual_output_angle)
    magnets, _ = create_magnets(key)
    canvas_width, canvas_height = tag_masks["canvas_size"]

    x_values = np.linspace(
        -PLASMONIC_TAG_GRID_LIMIT,
        PLASMONIC_TAG_GRID_LIMIT,
        canvas_width,
    )
    # Descending y matches image row order and the supplied tag code.
    y_values = np.linspace(
        PLASMONIC_TAG_GRID_LIMIT,
        -PLASMONIC_TAG_GRID_LIMIT,
        canvas_height,
    )
    X, Y = np.meshgrid(x_values, y_values)

    # Only the visible circular tag region needs a field calculation. This is
    # mathematically identical to filling the complete grid and masking later.
    calculation_indices = np.flatnonzero(tag_masks["circle_mask"].ravel())
    positions = np.column_stack(
        [
            X.ravel()[calculation_indices],
            Y.ravel()[calculation_indices],
            np.full(calculation_indices.size, z_plane),
        ]
    )

    total_pixels = X.size
    Bx_flat = np.zeros(total_pixels, dtype=float)
    By_flat = np.zeros(total_pixels, dtype=float)
    Bz_flat = np.zeros(total_pixels, dtype=float)
    if magnets and calculation_indices.size:
        B = mag.getB(magnets, positions, sumup=True)
        Bx_flat[calculation_indices] = B[:, 0]
        By_flat[calculation_indices] = B[:, 1]
        Bz_flat[calculation_indices] = B[:, 2]

    Bx = Bx_flat.reshape(X.shape)
    By = By_flat.reshape(X.shape)
    Bz = Bz_flat.reshape(X.shape)

    theta_full = np.degrees(np.arctan2(By, Bx))
    theta_180 = (theta_full + 180.0) % 180.0

    # Exact piecewise-linear interpolation used by the supplied code.
    angle_rgb = interpolate_angle_palette(
        theta_180,
        180.0,
        TAG_DUAL_OUTPUT_POLARIZER_PALETTES[dual_library_angle],
    )

    magnitude = np.sqrt(Bx**2 + By**2 + Bz**2) + 1e-12
    in_plane_ratio = np.sqrt(Bx**2 + By**2) / magnitude
    blend = np.maximum(
        (in_plane_ratio - PLASMONIC_TAG_TAU) / (1.0 - PLASMONIC_TAG_TAU),
        0.0,
    ) ** PLASMONIC_TAG_GAMMA
    blend = blend[..., None]
    z_rgb = np.asarray(mcol.to_rgb(PLASMONIC_TAG_Z_ALIGNED_COLOR))
    tag_rgb = blend * angle_rgb + (1.0 - blend) * z_rgb

    # The final Single tag libraries also contain 19 values over 0–180 degrees.
    # They use the same tag-specific z blending as the selected Dual library.
    single_output_90_angle_rgb = interpolate_angle_palette(
        theta_180,
        180.0,
        TAG_SINGLE_OUTPUT_90_COLORS_HEX,
    )
    single_output_0_angle_rgb = interpolate_angle_palette(
        theta_180,
        180.0,
        TAG_SINGLE_OUTPUT_0_COLORS_HEX,
    )
    single_output_90_tag_rgb = (
        blend * single_output_90_angle_rgb
        + (1.0 - blend) * z_rgb
    )
    single_output_0_tag_rgb = (
        blend * single_output_0_angle_rgb
        + (1.0 - blend) * z_rgb
    )

    return {
        "key": key,
        "X": X,
        "Y": Y,
        "Bx": Bx,
        "By": By,
        "Bz": Bz,
        "theta_180_deg": theta_180,
        "in_plane_ratio": in_plane_ratio,
        "rgb": tag_rgb,
        "single_output_polarizer_90deg_rgb": single_output_90_tag_rgb,
        "single_output_polarizer_0deg_rgb": single_output_0_tag_rgb,
        "z_plane": z_plane,
        "grid_limit": PLASMONIC_TAG_GRID_LIMIT,
        "dual_output_angle_requested": dual_output_angle,
        "dual_library_angle": dual_library_angle,
    }


def save_plasmonic_tag(
    tag_color_map: np.ndarray,
    tag_masks,
    output_path: Path,
    show: bool = False,
):
    """Apply the original masks without resizing the calculated color map."""
    canvas_width, canvas_height = tag_masks["canvas_size"]
    expected_shape = (canvas_height, canvas_width)
    if tag_color_map.shape[:2] != expected_shape:
        raise ValueError(
            "Tag color map and mask canvas must have the same dimensions: "
            f"{tag_color_map.shape[:2]} != {expected_shape}."
        )

    pattern_uint8 = np.round(
        np.clip(tag_color_map, 0.0, 1.0) * 255
    ).astype(np.uint8)

    # Original algorithm: the structure is black and circle.png controls alpha.
    pattern_uint8[tag_masks["structure_mask"]] = [0, 0, 0]
    alpha = tag_masks["circle_mask"].astype(np.uint8) * 255
    rgba = np.dstack([pattern_uint8, alpha])

    # Crop to the non-transparent tag region, as in PIL.Image.getbbox().
    visible_rows, visible_columns = np.nonzero(alpha)
    if len(visible_rows) == 0:
        raise RuntimeError("Plasmonic-tag circle mask contains no visible pixels.")

    row_slice = slice(visible_rows.min(), visible_rows.max() + 1)
    column_slice = slice(visible_columns.min(), visible_columns.max() + 1)
    cropped_rgba = rgba[row_slice, column_slice]
    Image.fromarray(cropped_rgba, mode="RGBA").save(output_path)

    if show:
        fig, ax = plt.subplots(figsize=(6, 6), facecolor="white")
        ax.imshow(cropped_rgba)
        ax.axis("off")
        plt.tight_layout(pad=0)
        plt.show()
        plt.close(fig)


def save_numeric_results(
    field,
    plasmonic_patterns,
    output_dir: Path,
    tag_data=None,
    tag_masks=None,
):
    """Save field components and plasmonic-color intermediates for reuse."""
    numeric_results = {
        "X": field["X"],
        "Y": field["Y"],
        "Bx": field["Bx"],
        "By": field["By"],
        "Bz": field["Bz"],
        "theta_180_deg": plasmonic_patterns["theta_180_deg"],
        "theta_single_deg": plasmonic_patterns["theta_single_deg"],
        "in_plane_ratio": plasmonic_patterns["in_plane_ratio"],
        "disk_mask": plasmonic_patterns["disk_mask"],
        "disk_radius": plasmonic_patterns["disk_radius"],
        "plasmonic_color_pattern_single_output_polarizer_90deg": (
            plasmonic_patterns["single_output_polarizer_90deg"]
        ),
        "plasmonic_color_pattern_single_output_polarizer_0deg": (
            plasmonic_patterns["single_output_polarizer_0deg"]
        ),
        "plasmonic_color_pattern_dual_polarizer": plasmonic_patterns[
            "dual_polarizer"
        ],
    }

    if tag_data is not None:
        numeric_results.update(
            {
                "tag_X": tag_data["X"],
                "tag_Y": tag_data["Y"],
                "tag_Bx": tag_data["Bx"],
                "tag_By": tag_data["By"],
                "tag_Bz": tag_data["Bz"],
                "tag_theta_180_deg": tag_data["theta_180_deg"],
                "tag_in_plane_ratio": tag_data["in_plane_ratio"],
                "plasmonic_tag_source_rgb": tag_data["rgb"],
                "plasmonic_tag_single_output_polarizer_90deg_source_rgb": (
                    tag_data["single_output_polarizer_90deg_rgb"]
                ),
                "plasmonic_tag_single_output_polarizer_0deg_source_rgb": (
                    tag_data["single_output_polarizer_0deg_rgb"]
                ),
            }
        )

    np.savez_compressed(
        output_dir / "simulation_data.npz",
        **numeric_results,
    )

    metadata = {
        "key": field["key"],
        "z_plane": field["z_plane"],
        "grid_resolution": field["grid_res"],
        "grid_limit": field["grid_limit"],
        "outer_radius": OUTER_RADIUS,
        "inner_radius": INNER_RADIUS,
        "plasmonic_color_pattern_disk_radius": plasmonic_patterns["disk_radius"],
        "disk_padding": DISK_PADDING,
        "single_polarizer": {
            "angle_range_degrees": [0, 90],
            "tau": SINGLE_TAU,
            "gamma": SINGLE_GAMMA,
            "z_aligned_color": SINGLE_Z_ALIGNED_COLOR,
            "output_polarizer_90deg_palette": (
                CIRCULAR_SINGLE_OUTPUT_90_COLORS_HEX
            ),
            "output_polarizer_0deg_palette": (
                CIRCULAR_SINGLE_OUTPUT_0_COLORS_HEX
            ),
        },
        "dual_polarizer": {
            "angle_range_degrees": [0, 180],
            "tau": DUAL_TAU,
            "gamma": DUAL_GAMMA,
            "z_aligned_color": DUAL_Z_ALIGNED_COLOR,
            "palette": CIRCULAR_DUAL_POLARIZER_COLORS_HEX,
        },
    }
    if tag_masks is not None:
        metadata["plasmonic_tag"] = {
            "algorithm": (
                "original high-resolution mask-grid field sampling, 19-color "
                "angle interpolation, z-blending, and mask/circle workflow"
            ),
            "z_plane": tag_data["z_plane"] if tag_data is not None else None,
            "grid_limit": tag_data["grid_limit"] if tag_data is not None else None,
            "angle_range_degrees": [0, 180],
            "tau": PLASMONIC_TAG_TAU,
            "gamma": PLASMONIC_TAG_GAMMA,
            "z_aligned_color": PLASMONIC_TAG_Z_ALIGNED_COLOR,
            "dual_output_angle_requested": (
                tag_data["dual_output_angle_requested"]
                if tag_data is not None
                else None
            ),
            "dual_library_angle": (
                tag_data["dual_library_angle"] if tag_data is not None else None
            ),
            "available_dual_library_angles": sorted(
                TAG_DUAL_OUTPUT_POLARIZER_PALETTES
            ),
            "selected_dual_palette": (
                TAG_DUAL_OUTPUT_POLARIZER_PALETTES[
                    tag_data["dual_library_angle"]
                ]
                if tag_data is not None
                else None
            ),
            "single_polarizer_tags": {
                "generated_always": True,
                "angle_range_degrees": [0, 180],
                "output_polarizer_90deg_palette": (
                    TAG_SINGLE_OUTPUT_90_COLORS_HEX
                ),
                "output_polarizer_0deg_palette": (
                    TAG_SINGLE_OUTPUT_0_COLORS_HEX
                ),
            },
            "mask_scale": tag_masks["mask_scale"],
            "mask_resolution_factor": tag_masks["mask_res_factor"],
            "template_dir": str(tag_masks["template_dir"]),
            "native_template_size": list(tag_masks["native_template_size"]),
            "calculation_canvas_size": list(tag_masks["canvas_size"]),
        }
    (output_dir / "simulation_config.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


def simulate_single_key(
    code_string: str,
    output_root: str | Path = "outputs",
    z_plane: float = DEFAULT_Z_PLANE,
    tag_z_plane: float = DEFAULT_TAG_Z_PLANE,
    dual_output_angle: int = DEFAULT_DUAL_OUTPUT_ANGLE,
    grid_res: int = 500,
    disk_radius: float = DEFAULT_DISK_RADIUS,
    template_dir: str | Path = DEFAULT_TEMPLATE_DIR,
    mask_scale: float = DEFAULT_MASK_SCALE,
    mask_res_factor: int = DEFAULT_MASK_RES_FACTOR,
    show: bool = False,
):
    """Run magnetic-field generation followed by plasmonic color mapping."""
    key = validate_key(code_string)
    output_dir = Path(output_root) / key
    output_dir.mkdir(parents=True, exist_ok=True)

    # Expand the calculated square automatically when a larger color disk is
    # requested. The physical magnet geometry remains unchanged.
    required_margin = max(
        0.5,
        disk_radius + DISK_PADDING - OUTER_RADIUS,
    )
    field = calculate_magnetic_field(
        key,
        z_plane=z_plane,
        grid_res=grid_res,
        grid_margin=required_margin,
    )
    save_magnetic_field_plot(
        field,
        output_dir / "magnetic_field.png",
        show=show,
    )

    plasmonic_patterns = magnetic_field_to_plasmonic_color_patterns(
        field,
        disk_radius=disk_radius,
    )
    save_plasmonic_color_pattern(
        plasmonic_patterns["single_output_polarizer_90deg"],
        field,
        plasmonic_patterns["disk_mask"],
        plasmonic_patterns["disk_radius"],
        output_dir / "plasmonic_color_pattern_single_output_polarizer_90deg.png",
        show=show,
    )
    save_plasmonic_color_pattern(
        plasmonic_patterns["single_output_polarizer_0deg"],
        field,
        plasmonic_patterns["disk_mask"],
        plasmonic_patterns["disk_radius"],
        output_dir / "plasmonic_color_pattern_single_output_polarizer_0deg.png",
        show=show,
    )
    save_plasmonic_color_pattern(
        plasmonic_patterns["dual_polarizer"],
        field,
        plasmonic_patterns["disk_mask"],
        plasmonic_patterns["disk_radius"],
        output_dir / "plasmonic_color_pattern_dual_polarizer.png",
        show=show,
    )

    # Plasmonic tags are calculated on the high-resolution mask grid at z=0.5.
    # One selected Dual library and both final Single libraries are applied to
    # the same field; none is a resized circular pattern from above.
    tag_masks = prepare_plasmonic_tag_masks(
        template_dir=template_dir,
        mask_scale=mask_scale,
        mask_res_factor=mask_res_factor,
    )
    tag_data = calculate_plasmonic_tag_color_map(
        key,
        tag_masks,
        z_plane=tag_z_plane,
        dual_output_angle=dual_output_angle,
    )
    save_plasmonic_tag(
        tag_data["rgb"],
        tag_masks,
        output_dir / (
            "plasmonic_tag_dual_output_polarizer_"
            f"{dual_output_angle}deg.png"
        ),
        show=show,
    )
    save_plasmonic_tag(
        tag_data["single_output_polarizer_90deg_rgb"],
        tag_masks,
        output_dir / "plasmonic_tag_single_output_polarizer_90deg.png",
        show=show,
    )
    save_plasmonic_tag(
        tag_data["single_output_polarizer_0deg_rgb"],
        tag_masks,
        output_dir / "plasmonic_tag_single_output_polarizer_0deg.png",
        show=show,
    )

    save_numeric_results(
        field,
        plasmonic_patterns,
        output_dir,
        tag_data=tag_data,
        tag_masks=tag_masks,
    )
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the magnetic field and circular plasmonic color patterns "
            "for one eight-character magnetic configuration."
        )
    )
    parser.add_argument(
        "--key",
        required=True,
        help="Eight-character magnetic configuration using I, L, O, R, N, and B.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Root directory for generated outputs (default: outputs).",
    )
    parser.add_argument(
        "--z-plane",
        type=float,
        default=DEFAULT_Z_PLANE,
        help=(
            "Observation-plane height for the magnetic-field image and "
            f"circular color patterns (default: {DEFAULT_Z_PLANE})."
        ),
    )
    parser.add_argument(
        "--tag-z-plane",
        type=float,
        default=DEFAULT_TAG_Z_PLANE,
        help=(
            "Independent observation-plane height used only for Plasmonic "
            f"tags (default: {DEFAULT_TAG_Z_PLANE})."
        ),
    )
    parser.add_argument(
        "--dual-output-angle",
        type=int,
        default=DEFAULT_DUAL_OUTPUT_ANGLE,
        help=(
            "Output-polarizer angle selecting the Dual Plasmonic-tag "
            "library: 0, 30, 60, 90, 120, or 150 degrees. "
            "Equivalent -60/-30 inputs are accepted "
            f"(default: {DEFAULT_DUAL_OUTPUT_ANGLE})."
        ),
    )
    parser.add_argument(
        "--grid-res",
        type=int,
        default=500,
        help="Square-grid resolution (default: 500).",
    )
    parser.add_argument(
        "--disk-radius",
        type=float,
        default=DEFAULT_DISK_RADIUS,
        help=(
            "Radius of the circular color mask, independent of the physical "
            f"magnet ring (default: {DEFAULT_DISK_RADIUS})."
        ),
    )
    parser.add_argument(
        "--template-dir",
        default=str(DEFAULT_TEMPLATE_DIR),
        help=(
            "Directory containing mask.png and circle.png "
            f"(default: {DEFAULT_TEMPLATE_DIR})."
        ),
    )
    parser.add_argument(
        "--mask-scale",
        type=float,
        default=DEFAULT_MASK_SCALE,
        help=(
            "Scale applied to the original Plasmonic-tag masks "
            f"(default: {DEFAULT_MASK_SCALE})."
        ),
    )
    parser.add_argument(
        "--mask-res-factor",
        type=int,
        default=DEFAULT_MASK_RES_FACTOR,
        help=(
            "Resolution multiplier for the Plasmonic-tag mask/grid "
            f"(default: {DEFAULT_MASK_RES_FACTOR})."
        ),
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures in addition to saving them.",
    )
    return parser


def main():
    args = build_parser().parse_args()
    output_dir = simulate_single_key(
        args.key,
        output_root=args.output_dir,
        z_plane=args.z_plane,
        tag_z_plane=args.tag_z_plane,
        dual_output_angle=args.dual_output_angle,
        grid_res=args.grid_res,
        disk_radius=args.disk_radius,
        template_dir=args.template_dir,
        mask_scale=args.mask_scale,
        mask_res_factor=args.mask_res_factor,
        show=args.show,
    )
    print(f"Saved simulation outputs to: {output_dir}")


if __name__ == "__main__":
    main()
