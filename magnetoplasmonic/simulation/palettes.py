"""Shared colour libraries for the magnetoplasmonic simulators.

These palettes, and their associated tau/gamma blending parameters and
z-aligned colours, are used by ``cli.py`` when rendering the documented
output images, and (for the Dual 60-degree Plasmonic-tag palette and its
blending parameters) by ``dataset.py`` when generating the synthetic
training set.
"""

from __future__ import annotations

SINGLE_Z_ALIGNED_COLOR = "#866184"
SINGLE_TAU = 0.65
SINGLE_GAMMA = 0.8

DUAL_Z_ALIGNED_COLOR = "#613A5A"
DUAL_TAU = 0.3
DUAL_GAMMA = 0.8

# Color libraries for Plasmonic color patterns (liquid)
CIRCULAR_SINGLE_OUTPUT_90_COLORS_HEX = [
    "#415972", "#415671", "#475774", "#505A77", "#5D5979",
    "#6A5E7C", "#765F81", "#7E6286", "#866388", "#866184",
]
CIRCULAR_SINGLE_OUTPUT_0_COLORS_HEX = (
    CIRCULAR_SINGLE_OUTPUT_90_COLORS_HEX[::-1]
)
CIRCULAR_DUAL_POLARIZER_COLORS_HEX = [
    "#D56B71", "#DA7173", "#D16977", "#B05567", "#73405F",
    "#352E4C", "#1F2B3C", "#2D3A3C", "#575036", "#745E3D",
    "#7E663D", "#716140", "#46483B", "#2A3A45", "#252F47",
    "#453457", "#7C4260", "#CB646E", "#DC777D",
]

# User-selectable default Dual output-polarizer angle for Plasmonic tags.
DEFAULT_DUAL_OUTPUT_ANGLE = 60

# Color libraries for Plasmonic tags (hydrogel)
TAG_DUAL_OUTPUT_POLARIZER_PALETTES = {
    120: [
        "#5F6075", "#6C667B", "#7A6778", "#856774", "#8D6C78",
        "#8B6B78", "#836875", "#736373", "#656073", "#595F77",
        "#4C5F75", "#496277", "#4C6876", "#4A6673", "#4B6876",
        "#486474", "#465F75", "#4B5D73", "#595F78",
    ],
    150: [
        "#4A5D73", "#505B72", "#5E5C72", "#6C6071", "#7A6271",
        "#84636F", "#86646E", "#826571", "#765E6E", "#685C6F",
        "#55566C", "#4A5870", "#43586C", "#455D6E", "#445C69",
        "#465D6A", "#425B68", "#465C6B", "#415469",
    ],
    0: [
        "#48585E", "#3E4D5A", "#3D4959", "#4B4A5C", "#5D4E5D",
        "#6F535E", "#855F64", "#8A5F5E", "#8C6162", "#835D62",
        "#6C535E", "#594F5E", "#454A5C", "#3D4B5B", "#40505E",
        "#48565B", "#4E5C5E", "#4F5A5A", "#455558",
    ],
    30: [
        "#C1914C", "#A07743", "#866947", "#494441", "#3C383F",
        "#594549", "#915D45", "#BB7B4F", "#BA7545", "#D08D52",
        "#C68554", "#9E674B", "#6C4C48", "#504249", "#3C393E",
        "#655242", "#8E6B43", "#A77C43", "#A87C41",
    ],
    60: [
        "#AC7060", "#B27764", "#AF7767", "#9E695F", "#7F5A5E",
        "#62505E", "#414356", "#3E4B59", "#525C5D", "#64675C",
        "#757362", "#72705E", "#68675A", "#535A5B", "#485257",
        "#444759", "#604C5B", "#845A5C", "#A3685B",
    ],
    90: [
        "#5F4956", "#6C4D56", "#735157", "#755258", "#704E56",
        "#644D59", "#524655", "#464357", "#3B4357", "#354555",
        "#354652", "#394C52", "#3A4B51", "#374950", "#354652",
        "#344353", "#374052", "#434356", "#564655",
    ],
}
TAG_SINGLE_OUTPUT_90_COLORS_HEX = [
    "#3F6072", "#475F71", "#4E5B6C", "#6F6C81", "#715E72",
    "#886880", "#A0708E", "#A26F8B", "#A3708E", "#996583",
    "#A3708E", "#A26F8B", "#A0708E", "#886880", "#715E72",
    "#6F6C81", "#4E5B6C", "#475F71", "#3F6072",
]
TAG_SINGLE_OUTPUT_0_COLORS_HEX = [
    "#996583", "#A3708E", "#A26F8B", "#A0708E", "#886880",
    "#715E72", "#6F6C81", "#4E5B6C", "#475F71", "#3F6072",
    "#475F71", "#4E5B6C", "#6F6C81", "#715E72", "#886880",
    "#A0708E", "#A26F8B", "#A3708E", "#996583",
]
PLASMONIC_TAG_Z_ALIGNED_COLOR = "#7E6680"
PLASMONIC_TAG_TAU = 0.6
PLASMONIC_TAG_GAMMA = 0.5
