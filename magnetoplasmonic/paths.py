"""Single point of truth for repository-relative paths.

Repository assets are resolved against the repository root so that every
entry point works from any working directory. User-generated outputs
(``outputs/``, ``attn_maps/``, ``runs/``, ``data/``) deliberately stay
relative to the current working directory.

This resolution assumes an editable install (``pip install -e .``), which
is what the README documents.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

TEMPLATES_DIR = REPO_ROOT / "templates"
CONFIGS_DIR = REPO_ROOT / "configs"
EXAMPLES_DIR = REPO_ROOT / "examples"
WEIGHTS_DIR = REPO_ROOT / "weights"

MASK_PNG = TEMPLATES_DIR / "mask.png"
CIRCLE_PNG = TEMPLATES_DIR / "circle.png"
HEX_TEMPLATE = TEMPLATES_DIR / "hex_template.npz"
HOLES_PNG = TEMPLATES_DIR / "holes_only.png"
BEST_CONFIG = CONFIGS_DIR / "best_model.json"
DEFAULT_CHECKPOINT = WEIGHTS_DIR / "mpk_best.pth"


def asset(path: Path) -> Path:
    """Return an asset path, failing with an actionable message if absent."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Required repository asset not found: {path}\n"
            f"Expected inside the cloned repository at {REPO_ROOT}"
        )
    return path
