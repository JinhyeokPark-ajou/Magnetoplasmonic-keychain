"""Download the pretrained checkpoint from the GitHub release.

The weights are distributed as a release asset rather than tracked in git,
so cloning stays fast. Run this once before inference:

    python scripts/download_weights.py
"""
import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

from magnetoplasmonic import paths

RELEASE_URL = (
    "https://github.com/JinhyeokPark-ajou/Magnetoplasmonic-keychain"
    "/releases/download/v1.0.0/mpk_best.pth"
)
DEST = paths.DEFAULT_CHECKPOINT
CONFIG_SRC = paths.BEST_CONFIG
EXPECTED_MB = 86.6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=RELEASE_URL, help="release asset URL")
    parser.add_argument("--dest", default=str(DEST), type=Path, help="output path")
    parser.add_argument("--force", action="store_true", help="re-download if present")
    args = parser.parse_args()

    dest = Path(args.dest)
    if dest.exists() and not args.force:
        print(f"Already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {args.url}")
        try:
            with urllib.request.urlopen(args.url) as response, open(dest, "wb") as out:
                shutil.copyfileobj(response, out)
        except OSError as exc:
            print(f"Download failed: {exc}", file=sys.stderr)
            return 1
        size_mb = dest.stat().st_size / 1e6
        print(f"Saved {dest} ({size_mb:.1f} MB, expected ~{EXPECTED_MB} MB)")

    # load_model_from_weight() reads <prefix>_config.json next to the weights.
    config_dest = dest.with_name(dest.stem + "_config.json")
    if not CONFIG_SRC.exists():
        print(f"Missing {CONFIG_SRC}; cannot write {config_dest}", file=sys.stderr)
        return 1
    config_dest.write_text(CONFIG_SRC.read_text())
    print(f"Wrote {config_dest}")

    config = json.loads(config_dest.read_text())
    print(f"Architecture: MagnetInverseNet, backbone={config['backbone']}, "
          f"hidden_dim={config['hidden_dim']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
