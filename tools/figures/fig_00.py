"""Illustrations for Notebook 00 (setup and data)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import Rectangle

from style import (C_HIGHLIGHT, C_INPUT, C_KERNEL, C_LIGHT, C_OUTPUT, C_PAD, C_SKY, C_VIT,
                   arrow, blank_axes, box, cifar_examples, plt, save, to_hwc)

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)


def fig_tensor_layout(imgs) -> None:
    """An image is a [3,32,32] tensor; a mini-batch is [128,3,32,32]."""
    img = imgs[7]
    fig = plt.figure(figsize=(11, 3.6))
    ax0 = fig.add_axes([0.0, 0.08, 0.22, 0.8])
    ax0.imshow(to_hwc(img), interpolation="nearest")
    ax0.set_title("one CIFAR-10 image\n(32 x 32 pixels)", fontsize=10)
    ax0.axis("off")
    names, cmaps = ["red", "green", "blue"], ["Reds", "Greens", "Blues"]
    for c in range(3):
        ax = fig.add_axes([0.27 + 0.04 * c, 0.42 - 0.13 * c, 0.2, 0.5])
        ax.imshow(img[c].numpy(), cmap=cmaps[c], vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
        ax.text(0.03, 0.97, f"channel {c} ({names[c]})", transform=ax.transAxes, fontsize=8.5,
                va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    fig.text(0.37, 0.95, "tensor [3, 32, 32]  (channels, height, width), values in [0, 1]",
             ha="center", fontsize=10)
    # Mini-batch as a stack of images.
    axb = fig.add_axes([0.66, 0.05, 0.34, 0.85])
    axb.set_xlim(0, 10)
    axb.set_ylim(0, 8)
    axb.axis("off")
    for k in range(6, -1, -1):
        x, y = 1.0 + 0.45 * k, 1.0 + 0.45 * k
        axb.imshow(to_hwc(imgs[k]), extent=(x, x + 4, y, y + 4), zorder=10 - k,
                   interpolation="nearest")
        axb.add_patch(Rectangle((x, y), 4, 4, fill=False, lw=0.8, zorder=10 - k))
    axb.set_xlim(0, 10)
    axb.set_ylim(-1.2, 8)
    axb.text(5.0, -0.2, "mini-batch [128, 3, 32, 32]\n(batch, channels, height, width)",
             ha="center", va="top", fontsize=10)
    axb.text(8.0, 7.3, "... 128 images", fontsize=9, color="gray")
    save(fig, "00_tensor_layout")


def fig_split(imgs, labels, test_imgs) -> None:
    """The 50k/10k official split and our 45k/5k/10k partition, drawn to scale."""
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(-1, 61)
    ax.set_ylim(-3.4, 4.4)
    ax.axis("off")
    segs = [(0, 45, C_INPUT, "training: 45,000"), (45, 5, C_KERNEL, "val.\n5,000"),
            (50, 10, "#999999", "test: 10,000")]
    for x, w, c, name in segs:
        ax.add_patch(Rectangle((x, 0), w, 1.2, facecolor=c, edgecolor="white", lw=2))
        ax.text(x + w / 2, 0.6, name, ha="center", va="center", color="white",
                fontsize=10, fontweight="bold")
    ax.text(22.5, -0.45, "fit the weights (gradient descent)", ha="center", va="top", fontsize=9.5)
    ax.text(47.5, -0.45, "choose epochs,\nlearning rate, ...", ha="center", va="top", fontsize=9.5)
    ax.text(55, -1.95, "report once, at the end\n(locked until every decision is made)",
            ha="center", va="top", fontsize=9.5)
    ax.plot([55, 55], [-0.05, -1.85], color="#999999", lw=1)
    ax.annotate("", xy=(0, 1.55), xytext=(50, 1.55),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1))
    ax.text(25, 1.72, "official CIFAR-10 training set (50,000): fixed random split, seed 2026",
            ha="center", fontsize=9.5)
    ax.annotate("", xy=(50, 1.55), xytext=(60, 1.55),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1))
    ax.text(55, 1.72, "official test set", ha="center", fontsize=9.5)
    # Square thumbnails: 1 y-unit = (3.6/7.8) in, 1 x-unit = (11/62) in.
    h = 1.2
    w = h * (3.6 / 7.8) / (11 / 62)
    y0 = 2.55
    for k in range(10):
        x = 0.4 + k * 4.45
        ax.imshow(to_hwc(imgs[k]), extent=(x, x + w, y0, y0 + h), interpolation="nearest")
    ax.imshow(to_hwc(imgs[10]), extent=(47.5 - w / 2, 47.5 + w / 2, y0, y0 + h),
              interpolation="nearest")
    for k in range(3):
        x = 50.0 + k * 3.45
        ax.imshow(to_hwc(test_imgs[k]), extent=(x, x + w, y0, y0 + h), interpolation="nearest")
    ax.set_xlim(-1, 61)
    ax.set_ylim(-3.4, 4.4)
    ax.set_aspect("auto")
    save(fig, "00_split")


def fig_augmentation(imgs) -> None:
    """RandomCrop(32, padding=4) + horizontal flip on one image."""
    img = imgs[12]
    padded = F.pad(img, (4, 4, 4, 4))                     # 3 x 40 x 40, black border
    crops = [(0, 0), (4, 8), (8, 3)]                      # (top, left) of three 32x32 windows
    colors = [C_HIGHLIGHT, C_OUTPUT, C_VIT]
    fig = plt.figure(figsize=(12, 3.9))
    ax0 = fig.add_axes([0.0, 0.12, 0.17, 0.72])
    ax0.imshow(to_hwc(img), interpolation="nearest")
    ax0.set_title("original\n32 x 32", fontsize=10)
    ax0.axis("off")
    ax1 = fig.add_axes([0.21, 0.05, 0.25, 0.86])
    ax1.imshow(to_hwc(padded), interpolation="nearest")
    for (t, l), c in zip(crops, colors):
        ax1.add_patch(Rectangle((l - 0.5, t - 0.5), 32, 32, fill=False, ec=c, lw=2.2, ls="--"))
    ax1.set_title("1. pad 4 black pixels -> 40 x 40\n   pick a random 32 x 32 window", fontsize=10)
    ax1.axis("off")
    for j, ((t, l), c) in enumerate(zip(crops, colors)):
        crop = padded[:, t:t + 32, l:l + 32]
        for f, im in enumerate([crop, crop.flip(-1)]):
            ax = fig.add_axes([0.5 + 0.165 * j, 0.5 - 0.46 * f, 0.15, 0.38])
            ax.imshow(to_hwc(im), interpolation="nearest")
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color(c)
                s.set_linewidth(2.2)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel("crop" if f == 0 else "crop +\nflip", fontsize=9)
    fig.text(0.745, 0.95, "2. crop (each window above)   3. flip with probability 0.5",
             ha="center", fontsize=10)
    fig.text(0.745, 0.0, "all six are labelled 'horse'", ha="center", fontsize=9.5,
             color="#444444")
    save(fig, "00_augmentation")


def fig_loaders() -> None:
    """Which images each loader returns and how they are used."""
    fig, ax = blank_axes(figsize=(11, 3.6), xlim=(0, 22), ylim=(0, 7.2))
    box(ax, 0.2, 2.6, 3.6, 2.0, "CIFAR-10\ntraining file\n50,000 images", fc=C_LIGHT)
    box(ax, 0.2, 0.2, 3.6, 1.6, "CIFAR-10 test\nfile, 10,000", fc=C_LIGHT)
    rows = [(5.6, "45k training ids", C_INPUT, "RandomCrop + Flip\nshuffled",
             "'train'", "gradient descent"),
            (3.5, "45k training ids", C_INPUT, "no augmentation\nfixed order",
             "'train_clean'", "clean training accuracy"),
            (1.4, "5k validation ids", C_KERNEL, "no augmentation\nfixed order",
             "'val'", "model selection")]
    for y, ids, c, tf, name, use in rows:
        arrow(ax, 3.9, 3.6, 5.4, y + 0.6)
        box(ax, 5.5, y, 3.8, 1.2, ids, fc=c, fontsize=9.5)
        ax.texts[-1].set_color("white")
        arrow(ax, 9.4, y + 0.6, 10.4, y + 0.6)
        box(ax, 10.5, y, 4.2, 1.2, tf, fc="white", fontsize=9)
        arrow(ax, 14.8, y + 0.6, 15.8, y + 0.6)
        box(ax, 15.9, y, 2.4, 1.2, name, fc=C_SKY, fontsize=10)
        ax.text(18.6, y + 0.6, use, va="center", fontsize=9.5)
    arrow(ax, 3.9, 1.0, 15.8, 0.35, color="#888888")
    box(ax, 15.9, -0.25, 2.4, 1.0, "'test'", fc="#999999", fontsize=10)
    ax.text(18.6, 0.25, "final report only", va="center", fontsize=9.5)
    ax.set_ylim(-0.5, 7.2)
    ax.text(11, 7.0, "all loaders return raw pixels in [0, 1]; batches of shape [B, 3, 32, 32]",
            ha="center", fontsize=10)
    save(fig, "00_loaders")


def fig_normalize(imgs) -> None:
    """Standardization is the first layer of every model; data stay in [0, 1]."""
    x = torch.stack(imgs[:16])
    z = (x - MEAN) / STD
    fig = plt.figure(figsize=(12, 3.6))
    ax = fig.add_axes([0.0, 0.0, 0.55, 1.0])
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6)
    ax.axis("off")
    box(ax, 0.1, 2.3, 2.6, 1.4, "loader\npixels in [0, 1]", fc=C_INPUT, fontsize=9.5)
    ax.texts[-1].set_color("white")
    box(ax, 0.1, 0.2, 2.6, 1.4, "shift / shuffle\n(black = 0.0)", fc=C_LIGHT, fontsize=9)
    arrow(ax, 1.4, 1.65, 1.4, 2.25, color="#777777")
    ax.add_patch(Rectangle((3.4, 0.6), 9.3, 4.8, fill=False, ls="--", lw=1.4))
    ax.text(8.05, 5.6, "model (SmallCNN or SmallViT)", ha="center", fontsize=10)
    arrow(ax, 2.8, 3.0, 3.9, 3.0)
    box(ax, 4.0, 2.1, 3.2, 1.8, "Normalize\n(x - mu_c) / sigma_c\nfixed buffers", fc=C_KERNEL,
        fontsize=9.5)
    arrow(ax, 7.3, 3.0, 8.2, 3.0)
    box(ax, 8.3, 2.1, 4.0, 1.8, "conv / patch\nembedding\n...", fc=C_LIGHT, fontsize=9.5)
    axh = [fig.add_axes([0.6, 0.2, 0.17, 0.62]), fig.add_axes([0.81, 0.2, 0.17, 0.62])]
    cols = ["#D55E00", "#009E73", "#0072B2"]
    for c in range(3):
        axh[0].hist(x[:, c].flatten().numpy(), bins=40, histtype="step", color=cols[c], lw=1.4)
        axh[1].hist(z[:, c].flatten().numpy(), bins=40, histtype="step", color=cols[c], lw=1.4,
                    label=["R", "G", "B"][c])
    axh[0].set_title("before: [0, 1]", fontsize=10)
    axh[1].set_title("after: mean 0, std 1", fontsize=10)
    axh[1].legend(fontsize=8, frameon=False)
    for a in axh:
        a.set_yticks([])
        a.set_xlabel("pixel value")
    save(fig, "00_normalize")


if __name__ == "__main__":
    imgs, labels = cifar_examples(20)
    fig_tensor_layout(imgs)
    test_imgs, _ = cifar_examples(3, train=False)
    fig_split(imgs, labels, test_imgs)
    fig_augmentation(imgs)
    fig_loaders()
    fig_normalize(imgs)
