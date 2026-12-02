"""Build the tutorial notebooks and the shared module from the chapter sources.

Source format (``sources/NN_name.nbsrc``): a line ``%% md`` starts a Markdown cell and a
line ``%% code`` starts a code cell; everything until the next marker is the cell body.

Outputs:
    notebooks/NN_name.ipynb   one notebook per chapter (a setup cell is inserted after the
                              first Markdown cell)
    ie582_tutorial.py         every code cell whose first line is ``#| export``, in chapter
                              order (the d2l convention), so later chapters can reuse it

Usage:
    python tools/build.py            # rebuild; keeps outputs of unchanged code cells
    python tools/build.py --clean    # rebuild without any outputs
    python tools/build.py --check    # fail if generated files are out of date
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "sources"
NOTEBOOKS = ROOT / "notebooks"
MODULE = ROOT / "ie582_tutorial.py"
REPO = "ie582-fall2026/ie582-cnn-vs-vit-tutorial"
BRANCH = "main"
MARKER = re.compile(r"^%% (md|code)\s*$")
# Not "#@save" (d2l): Colab parses comments starting with "#@" as form annotations.
EXPORT_MARKER = "#| export"

logger = logging.getLogger(__name__)

SETUP_CELL = '''# Setup: run this cell first (locally or on Google Colab).
import os, sys, subprocess, pathlib

REPO = "{repo}"
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    ROOT = pathlib.Path("/content/ie582-cnn-vs-vit-tutorial")
    if not ROOT.exists():
        subprocess.run(["git", "clone", "--depth", "1",
                        f"https://github.com/{{REPO}}.git", str(ROOT)], check=True)
else:
    ROOT = pathlib.Path.cwd()
    while not (ROOT / "ie582_tutorial.py").exists() and ROOT != ROOT.parent:
        ROOT = ROOT.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

QUICK = os.environ.get("IE582_QUICK") == "1"  # set True: 2,000 images, 2 epochs per run (live demos, free Colab)
RETRAIN = False  # set True: ignore saved checkpoints and train every model again
print("repository root:", ROOT, "| Colab:", IN_COLAB, "| QUICK:", QUICK, "| RETRAIN:", RETRAIN)'''

MODULE_HEADER = '''"""Shared code for the IE 582 CNN-vs-ViT tutorial.

GENERATED FILE: do not edit. It collects every notebook code cell marked ``#| export``
(the d2l convention); edit ``sources/*.nbsrc`` and run ``python tools/build.py``.
"""
# ruff: noqa
from __future__ import annotations

'''


def parse_source(path: Path) -> list[tuple[str, str]]:
    """Split a ``.nbsrc`` file into (kind, text) cells."""
    cells: list[tuple[str, list[str]]] = []
    for line in path.read_text().splitlines():
        m = MARKER.match(line)
        if m:
            cells.append((m.group(1), []))
        elif cells:
            cells[-1][1].append(line)
        elif line.strip():
            raise ValueError(f"{path.name}: text before the first cell marker: {line!r}")
    return [(kind, "\n".join(body).strip("\n")) for kind, body in cells if "\n".join(body).strip()]


FIG_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/figures/"


def resolve_figures(text: str) -> str:
    """Markdown image links to figures/... become absolute raw-GitHub URLs (Colab cannot
    resolve paths relative to the notebook)."""
    return re.sub(r"\]\(figures/", "](" + FIG_URL, text).replace('src="figures/', 'src="' + FIG_URL)


def colab_badge(nb_name: str) -> str:
    url = f"https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/notebooks/{nb_name}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


def build_notebook(src: Path) -> tuple[nbformat.NotebookNode, list[str]]:
    cells = parse_source(src)
    nb_name = src.stem + ".ipynb"
    nb_cells, saved = [], []
    for i, (kind, text) in enumerate(cells):
        if kind == "md":
            text = resolve_figures(text)
            if i == 0:
                text = colab_badge(nb_name) + "\n\n" + text
            nb_cells.append(new_markdown_cell(text))
            if i == 0:
                setup = SETUP_CELL.format(repo=REPO)
                if src.stem.startswith("assignment"):          # no training in the assignment
                    setup = setup.split("\nQUICK = ")[0] + '\nprint("repository root:", ROOT, "| Colab:", IN_COLAB)'
                nb_cells.append(new_code_cell(setup))
        else:
            nb_cells.append(new_code_cell(text))
            if text.startswith(EXPORT_MARKER):
                saved.append(f"# ---- from {nb_name} ----\n" + text.split("\n", 1)[1].strip("\n"))
    nb = new_notebook(cells=nb_cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    })
    return nb, saved


def merge_outputs(new: nbformat.NotebookNode, old_path: Path) -> nbformat.NotebookNode:
    """Keep outputs of unchanged code cells from an executed notebook (by cell source)."""
    if not old_path.exists():
        return new
    old = nbformat.read(old_path, as_version=4)
    by_source = {c.source: c for c in old.cells if c.cell_type == "code"}
    for cell in new.cells:
        prev = by_source.get(cell.source) if cell.cell_type == "code" else None
        if prev is not None:
            cell.outputs, cell.execution_count = prev.outputs, prev.execution_count
    return new


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--clean", action="store_true",
                    help="drop all outputs (default: keep outputs of unchanged code cells)")
    args = ap.parse_args()

    NOTEBOOKS.mkdir(exist_ok=True)
    module_parts = [MODULE_HEADER]
    stale = []
    for src in sorted(SOURCES.glob("*.nbsrc")):
        nb, saved = build_notebook(src)
        out = NOTEBOOKS / (src.stem + ".ipynb")
        if not args.clean:
            nb = merge_outputs(nb, out)
        module_parts.extend(s + "\n\n" for s in saved)
        text = nbformat.writes(nb) + "\n"
        if args.check:
            if not out.exists() or [c.source for c in nbformat.read(out, as_version=4).cells] != \
                    [c.source for c in nb.cells]:
                stale.append(out.name)
        else:
            out.write_text(text)
            logger.info("wrote %s (%d cells, %d saved)", out.relative_to(ROOT), len(nb.cells), len(saved))
    module_text = "".join(module_parts).rstrip() + "\n"
    if args.check:
        if not MODULE.exists() or MODULE.read_text() != module_text:
            stale.append(MODULE.name)
        if stale:
            logger.error("out of date: %s", ", ".join(stale))
            return 1
        return 0
    MODULE.write_text(module_text)
    logger.info("wrote %s", MODULE.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
