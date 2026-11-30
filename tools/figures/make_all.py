"""Regenerate every tutorial illustration: runs tools/figures/fig_NN.py in order.

Usage (from the repository root):
    python tools/figures/make_all.py          # all chapters
    python tools/figures/make_all.py 03 05    # selected chapters
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    wanted = set(sys.argv[1:])
    sys.path.insert(0, str(HERE))
    for script in sorted(HERE.glob("fig_*.py")):
        if wanted and script.stem.split("_")[1] not in wanted:
            continue
        print(f"== {script.name}")
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
