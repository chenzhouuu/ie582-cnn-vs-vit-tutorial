"""Illustrations for Notebook 08 (data scale and pre-training).

Writes figures/08_*.png. Numbers come from results/*/summary.json and the Notebook 08 outputs.
Run from the repository root:
    python tools/figures/make_all.py 08
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import Ellipse, Rectangle

from style import (C_CNN, C_HIGHLIGHT, C_INPUT, C_KERNEL, C_LIGHT, C_OUTPUT, C_SKY, C_VIT,
                   FIG_DIR, ROOT, arrow, blank_axes, box, cifar_examples, plt, save, to_hwc)


def acc(name: str) -> float:
    return json.loads((ROOT / "results" / name / "summary.json").read_text())["final_val_acc"]


def fig_dataset_ladder():
    """Training-set sizes on one log axis: our CIFAR-10 subsets vs the ViT paper's datasets."""
    rows = [("CIFAR-10 subset", 2_500, C_INPUT), ("CIFAR-10 subset", 5_000, C_INPUT),
            ("CIFAR-10 subset", 11_250, C_INPUT), ("CIFAR-10 subset", 22_500, C_INPUT),
            ("CIFAR-10 (our full training split)", 45_000, C_INPUT),
            ("ImageNet-1k", 1_300_000, C_VIT), ("ImageNet-21k", 14_000_000, C_VIT),
            ("JFT-300M", 303_000_000, C_VIT)]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for i, (name, n, col) in enumerate(rows):
        ax.barh(i, n, color=col, alpha=0.8, height=0.65)
        label = f"{n / 1e6:g}M" if n >= 1e6 else f"{n / 1e3:g}k"
        extra = "  (6,700 x our 45k)" if n == 303_000_000 else ""
        ax.text(n * 1.25, i, f"{label}  {name}{extra}", va="center", fontsize=9.5)
    ax.set_xscale("log")
    ax.set_xlim(1e3, 1e11)
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.set_xlabel("training images (log scale)")
    ax.axvline(45_000, color="gray", ls=":", lw=1)

    ax.set_title("Our data-scaling experiment (blue) lives four orders of magnitude below the "
                 "ViT paper's largest dataset (purple)", fontsize=10.5)
    ax.spines["left"].set_visible(False)
    save(fig, "08_dataset_ladder")


def fig_prior():
    """Schematic: inductive bias as a prior over functions, for little / some / much data."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    f_star = np.array([0.55, 0.05])
    for ax, (title, rx, ry) in zip(axes, [("few training images", 2.6, 1.7),
                                          ("more images", 1.5, 0.95),
                                          ("many images", 0.55, 0.38)]):
        ax.set_xlim(-3.3, 3.3)
        ax.set_ylim(-2.4, 2.4)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(Rectangle((-3.2, -2.3), 6.4, 4.6, fc=C_LIGHT, ec="gray"))
        ax.text(-3.1, 2.15, "all functions", fontsize=8.5, color="gray", va="top")
        ax.add_patch(Ellipse((0, 0), 5.6, 3.6, fc=C_VIT, alpha=0.18, ec=C_VIT, lw=1.5))
        ax.text(-2.4, -1.6, "ViT class\n(weak prior)", fontsize=9, color=C_VIT)
        ax.add_patch(Ellipse((-0.15, 0.0), 1.2, 0.85, fc=C_CNN, alpha=0.35, ec=C_CNN, lw=1.5))
        ax.text(-0.85, 0.0, "CNN class\n(strong prior)", fontsize=8.5, color=C_CNN, ha="right",
                va="center")
        ax.add_patch(Ellipse(tuple(f_star), 2 * rx, 2 * ry, fc="none", ec=C_OUTPUT, lw=2, ls="--"))
        ax.plot(*f_star, "*", color=C_HIGHLIGHT, ms=15, zorder=5)
        # Each learner picks some function consistent with the data inside its own class; we
        # draw a typical pick at the far side of the overlap region (worst-case-like estimate).
        vit_pick = f_star + np.array([-0.75 * rx, 0.55 * ry])
        cnn_pick = np.array([0.40, 0.03]) if rx < 1 else np.array([0.32, -0.12])
        ax.plot(*vit_pick, "o", color=C_VIT, ms=8, zorder=5)
        ax.plot(*cnn_pick, "o", color=C_CNN, ms=8, zorder=5)
        ax.set_title(title, fontsize=11)
    axes[0].text(1.5, -2.05, "functions that fit\nthe training data", fontsize=8.5, color=C_OUTPUT)
    axes[2].text(0.75, 0.35, "true function", fontsize=8.5, color=C_HIGHLIGHT)
    fig.suptitle("SCHEMATIC. Inductive bias as a prior: the CNN searches a small class near the "
                 "truth, the ViT a large one.\nWith few images, many ViT functions fit the data "
                 "(dots: a learned model); with many, the data pin down the truth, and the "
                 "CNN's class can be the limit.", fontsize=10)
    fig.tight_layout()
    save(fig, "08_inductive_bias_prior")


def fig_data_vs_steps():
    """Same data, more steps vs more data, same steps: optimizer steps and measured accuracy."""
    rows = [("5k images x 30 epochs", 5_000, 30, "cnn_n5000", "vit_p4_n5000"),
            ("5k images x 270 epochs", 5_000, 270, "cnn_n5000_steps", "vit_p4_n5000_steps"),
            ("45k images x 30 epochs", 45_000, 30, "cnn", "vit_p4")]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for i, (lab, n, ep, _, _) in enumerate(rows):
        steps = ep * math.ceil(n / 128)
        distinct = n / 45_000
        ax.barh(i, steps, color=C_KERNEL, alpha=0.35, height=0.6)
        ax.barh(i, steps * distinct, color=C_INPUT, alpha=0.85, height=0.6)
        ax.text(steps + 150, i, f"{steps:,} steps", va="center", fontsize=9.5)
    ax.set_yticks(range(3), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 13_500)
    ax.set_xlabel("optimizer steps (batch 128)")
    ax.set_title("bar = training length; dark part ~ share of distinct images\n"
                 "(relative to 45k)", fontsize=10)
    ax2 = axes[1]
    x = np.arange(3)
    cnn = [100 * acc(r[3]) for r in rows]
    vit = [100 * acc(r[4]) for r in rows]
    ax2.bar(x - 0.18, cnn, 0.36, color=C_CNN, label="SmallCNN")
    ax2.bar(x + 0.18, vit, 0.36, color=C_VIT, label="SmallViT")
    for i in range(3):
        ax2.text(i - 0.18, cnn[i] + 1, f"{cnn[i]:.1f}", ha="center", fontsize=8.5)
        ax2.text(i + 0.18, vit[i] + 1, f"{vit[i]:.1f}", ha="center", fontsize=8.5)
    ax2.set_xticks(x, ["5k x 30", "5k x 270", "45k x 30"])
    ax2.set(ylim=(40, 100), ylabel="validation accuracy (%)",
            title="more steps help a little, more images a lot")
    ax2.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, "08_data_vs_steps")


def fig_transfer():
    """Linear probe (frozen backbone) vs full fine-tuning, with our measured accuracies."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    setups = [("Linear probe", False, "ResNet-18: 87.7%\nViT-B/16: 95.0%",
               "trained weights:\n5,130 (ResNet-18)\n7,690 (ViT-B/16)"),
              ("Full fine-tuning (3 epochs)", True, "ResNet-18: 94.9%\nViT-B/16: 98.1%",
               "trained weights:\nall 11.2M (ResNet-18)\nall 85.8M (ViT-B/16)")]
    for ax, (title, train_all, result, ntrain) in zip(axes, setups):
        ax.set_xlim(0, 12.2)
        ax.set_ylim(0, 11)
        ax.axis("off")
        for k, lab in enumerate(["stem / patch embedding", "early blocks", "middle blocks",
                                 "late blocks"]):
            box(ax, 2.0, 1.6 + 1.25 * k, 4.2, 1.0, lab,
                fc=C_KERNEL if train_all else C_SKY, alpha=0.6, fontsize=9.5)
            ax.text(6.5, 2.1 + 1.25 * k, "updated" if train_all else "frozen", fontsize=9,
                    color=C_HIGHLIGHT if train_all else C_INPUT, va="center")
        ax.text(4.1, 6.75, "pre-trained on ImageNet-1k", ha="center", fontsize=9, style="italic")
        box(ax, 2.0, 7.3, 4.2, 1.0, "new linear head\n(10 classes)", fc=C_KERNEL, alpha=0.9,
            fontsize=9.5)
        ax.text(6.5, 7.8, "trained", fontsize=9, color=C_HIGHLIGHT, va="center")
        arrow(ax, 4.1, 0.6, 4.1, 1.5)
        ax.text(4.1, 0.35, "CIFAR-10 image (resized to 224x224)", ha="center", fontsize=9)
        arrow(ax, 4.1, 8.4, 4.1, 9.0)
        ax.text(4.1, 9.2, "10 logits", ha="center", fontsize=9)
        ax.text(6.1, 10.6, title, ha="center", fontsize=12, weight="bold")
        ax.text(10.1, 7.0, result, fontsize=10.5, ha="center", va="center",
                bbox=dict(fc="white", ec=C_OUTPUT, lw=1.5))
        ax.text(10.3, 5.6, ntrain, fontsize=8.5, ha="center", va="top")
    fig.suptitle("Two ways to transfer an ImageNet model to CIFAR-10 (our validation accuracies)",
                 fontsize=11)
    save(fig, "08_transfer")


def fig_resolution():
    """What the pre-trained models actually see: a 32x32 image upsampled to 224x224."""
    imgs, labels = cifar_examples(8, train=False)
    x = imgs[3][None]
    up = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)[0].clamp(0, 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    axes[0].imshow(to_hwc(x[0]), interpolation="nearest")
    axes[0].set_title("CIFAR-10 input: 32x32\n(raw pixels in [0, 1])", fontsize=10)
    axes[1].imshow(to_hwc(up))
    for k in range(1, 14):
        axes[1].axhline(16 * k - 0.5, color="white", lw=0.7)
        axes[1].axvline(16 * k - 0.5, color="white", lw=0.7)
    axes[1].set_title("bilinear upsampling to 224x224 inside the wrapper;\nViT-B/16 cuts it into "
                      "14x14 = 196 patches of 16x16 px\n(each patch covers about 2.3x2.3 original "
                      "pixels)", fontsize=9.5)
    axes[2].imshow(to_hwc(up))
    for k in range(1, 7):
        axes[2].axhline(32 * k - 0.5, color="yellow", lw=1.0)
        axes[2].axvline(32 * k - 0.5, color="yellow", lw=1.0)
    axes[2].set_title("ResNet-18 downsamples by 32: its last feature\nmap is 7x7 (each cell covers "
                      "about 4.6x4.6\noriginal pixels)", fontsize=9.5)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(0.5, 0.01, "then ImageNet normalization: (x - [0.485, 0.456, 0.406]) / "
             "[0.229, 0.224, 0.225] per channel.  Upsampling adds pixels, not information.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "08_resolution")


if __name__ == "__main__":
    fig_dataset_ladder()
    fig_prior()
    fig_data_vs_steps()
    fig_transfer()
    fig_resolution()
