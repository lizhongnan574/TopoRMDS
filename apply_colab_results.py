"""One-click updater after running TopoRMDS_Unified_Colab.ipynb on Google Colab.

Usage:
    python apply_colab_results.py path/to/unified_colab_results.json
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Apply unified_colab_results.json and refresh all figures.")
    parser.add_argument("colab_json", type=Path, help="Path to downloaded unified_colab_results.json")
    args = parser.parse_args()

    if not args.colab_json.exists():
        raise FileNotFoundError(f"Not found: {args.colab_json}")

    target_json = BASE_DIR / "unified_results.json"
    shutil.copy2(args.colab_json, target_json)
    print(f"Updated {target_json} from {args.colab_json}")

    subprocess.run([sys.executable, str(BASE_DIR / "make_figures.py"), "--input", str(target_json)], check=True)
    print("All 8 figures refreshed and synced to TopoRMDS_Overleaf/figures/!")


if __name__ == "__main__":
    main()
