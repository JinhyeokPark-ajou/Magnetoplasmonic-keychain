"""Shared magnet-ring physics used by both simulators.

``cli.py`` (single-key simulation and rendering) and ``dataset.py``
(bulk synthetic-dataset generation) both build the same eight-magnet ring.
This module holds the one definition of that geometry so the two callers
cannot drift apart.
"""

from __future__ import annotations

import numpy as np
import magpylib as mag


# -----------------------------------------------------------------------------
# Simulation parameters
# -----------------------------------------------------------------------------
OUTER_RADIUS = 1.5
INNER_RADIUS = 0.75
NUM_MAGNETS = 8
SIDE_LEN = 0.5
THICKNESS = 0.5
M0 = 1e6

CHAR_TO_CODE = {
    "I": 1,
    "L": 2,
    "O": 3,
    "R": 4,
    "N": 5,
    "B": 6,
}
CODE_TO_CHAR = {code: char for char, code in CHAR_TO_CODE.items()}


def rot(vector: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate a 2-D vector using the convention of the original simulation."""
    angle = np.deg2rad(degrees)
    x, y = vector
    return np.array(
        [
            np.cos(angle) * x + np.sin(angle) * y,
            -np.sin(angle) * x + np.cos(angle) * y,
        ]
    )


def ring_geometry():
    """Return the eight-site ring geometry shared by every caller.

    For each of the eight magnet sites, starting at the top and proceeding
    clockwise, this returns the centre coordinates, the inward-pointing unit
    vector, and the alternating 90/45-degree frame angle used when drawing
    the magnet's mounting frame.

    Returns
    -------
    list of dict, each with keys ``x``, ``y``, ``inward``, ``frame_angle``.
    """
    base_angles = np.linspace(
        np.pi / 2,
        np.pi / 2 - 2 * np.pi,
        NUM_MAGNETS,
        endpoint=False,
    )
    centre_radius = (OUTER_RADIUS + INNER_RADIUS) / 2

    sites = []
    for index, angle in enumerate(base_angles):
        cx = centre_radius * np.cos(angle)
        cy = centre_radius * np.sin(angle)
        inward = -np.array([np.cos(angle), np.sin(angle)])
        frame_angle = 90 if index % 2 == 0 else 45
        sites.append(
            {
                "x": cx,
                "y": cy,
                "inward": inward,
                "frame_angle": frame_angle,
            }
        )
    return sites


def create_magnets(key_or_codes):
    """Build the magpylib Cuboids for one eight-site magnetic configuration.

    Parameters
    ----------
    key_or_codes:
        Either an eight-character key string (using the ``CHAR_TO_CODE``
        letters) or a list/tuple of eight integer orientation codes.

    Code 6 (``B``, blocked) contributes no magnet. Code 5 (``N``) is
    magnetised along +z. All other codes are rotated by ``(code - 1) * 90``
    degrees from the site's inward-pointing vector.

    Returns
    -------
    list of magpylib.magnet.Cuboid
    """
    if isinstance(key_or_codes, str):
        codes = [CHAR_TO_CODE[char] for char in key_or_codes]
    else:
        codes = list(key_or_codes)

    sites = ring_geometry()

    magnets = []
    for site, code in zip(sites, codes):
        # 6 (B) is the documented "blocked" code. 0 is accepted defensively
        # for parity with the original dataset-generation code, which also
        # treated it as blocked (it never occurs among the allowed codes).
        if code in (0, 6):
            continue

        cx, cy = site["x"], site["y"]

        if code == 5:
            magnetisation = np.array([0.0, 0.0, M0])
        else:
            magnet_vector = rot(site["inward"], (code - 1) * 90)
            magnetisation = np.append(
                magnet_vector / np.linalg.norm(magnet_vector) * M0,
                0.0,
            )

        magnets.append(
            mag.magnet.Cuboid(
                magnetization=magnetisation,
                dimension=(SIDE_LEN, SIDE_LEN, THICKNESS),
            ).move([cx, cy, 0])
        )

    return magnets
