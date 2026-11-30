"""Shared style for all tutorial illustrations (figures/NN_*.png, figures/NN_*.gif).

Every figure script in tools/figures/ imports this module so all chapters look alike.
Run all scripts with ``python tools/figures/make_all.py`` from the repository root.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "figures"
sys.path.insert(0, str(ROOT))           # so scripts can `import ie582_tutorial`

# Okabe-Ito colour-blind-safe palette, used with fixed meanings across the tutorial.
C_INPUT = "#0072B2"      # inputs / pixels / tokens
C_KERNEL = "#E69F00"     # kernels / weights / parameters
C_OUTPUT = "#009E73"     # outputs / activations
C_HIGHLIGHT = "#D55E00"  # the one element the reader should look at
C_CNN = "#555555"        # CNN-specific items
C_VIT = "#CC79A7"        # ViT-specific items
C_SKY = "#56B4E9"        # secondary accent
C_YELLOW = "#F0E442"     # secondary accent
C_LIGHT = "#EEEEEE"      # neutral fill
C_PAD = "#BBBBBB"        # padding cells

DPI = 160

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig: plt.Figure, name: str) -> Path:
    """Save a static figure as figures/<name>.png and close it."""
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print("wrote", path.relative_to(ROOT))
    return path


def save_gif(anim: animation.Animation, name: str, fps: int = 4) -> Path:
    """Save an animation as figures/<name>.gif (Pillow writer; keep files under ~2 MB)."""
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / f"{name}.gif"
    anim.save(path, writer=animation.PillowWriter(fps=fps), dpi=90)
    plt.close(anim._fig)
    print("wrote", path.relative_to(ROOT), f"({path.stat().st_size / 1e6:.2f} MB)")
    return path


def grid_cells(ax, values, x0: float, y0: float, cell: float = 1.0, color: str = "white",
               highlight=(), hl_color: str = C_HIGHLIGHT, fmt: str = "{:g}", fontsize: int = 11,
               pad: int = 0, edge: str = "black") -> None:
    """Draw a 2-D array as a grid of labelled squares with its top-left corner at (x0, y0).

    ``highlight`` is a set of (row, col) cells filled with ``hl_color``; the outer ``pad``
    rows/columns are drawn as padding cells."""
    n_r, n_c = len(values), len(values[0])
    for r in range(n_r):
        for c in range(n_c):
            is_pad = r < pad or c < pad or r >= n_r - pad or c >= n_c - pad
            fc = hl_color if (r, c) in highlight else (C_PAD if is_pad else color)
            ax.add_patch(Rectangle((x0 + c * cell, y0 - (r + 1) * cell), cell, cell,
                                   facecolor=fc, edgecolor=edge, lw=1.0,
                                   alpha=0.55 if (r, c) in highlight else 1.0))
            v = values[r][c]
            if v is not None and v != "":
                ax.text(x0 + (c + 0.5) * cell, y0 - (r + 0.5) * cell,
                        v if isinstance(v, str) else fmt.format(v),
                        ha="center", va="center", fontsize=fontsize)


def box(ax, x: float, y: float, w: float, h: float, text: str = "", fc: str = C_LIGHT,
        ec: str = "black", fontsize: int = 10, rounded: bool = True, **kw) -> None:
    """A labelled (rounded) box with its lower-left corner at (x, y)."""
    style = "round,pad=0.02,rounding_size=0.08" if rounded else "square,pad=0.0"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=fc, edgecolor=ec,
                                lw=1.2, **kw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)


def arrow(ax, x0: float, y0: float, x1: float, y1: float, color: str = "black",
          lw: float = 1.4, style: str = "-|>", **kw) -> None:
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=12,
                                 color=color, lw=lw, **kw))


def blank_axes(figsize=(8, 4), xlim=(0, 10), ylim=(0, 5)):
    """A figure with one axis in data units, no ticks or frame (for diagrams)."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def cifar_examples(n: int = 16, train: bool = True):
    """First n CIFAR-10 images as [3,32,32] tensors in [0,1], with labels (uses data/)."""
    import torchvision
    from torchvision import transforms
    ds = torchvision.datasets.CIFAR10(ROOT / "data", train=train, download=True,
                                      transform=transforms.ToTensor())
    return [ds[i][0] for i in range(n)], [ds[i][1] for i in range(n)]


def to_hwc(img):
    """[3,H,W] tensor -> HxWx3 numpy array for imshow."""
    return img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
