"""Illustrations for Notebook 01 (convolutions and the SmallCNN)."""
from __future__ import annotations

import numpy as np
import torch
from matplotlib import animation
from matplotlib.patches import Polygon, Rectangle

from style import (C_CNN, C_HIGHLIGHT, C_INPUT, C_KERNEL, C_LIGHT, C_OUTPUT, C_PAD, C_SKY,
                   C_VIT, arrow, blank_axes, box, cifar_examples, grid_cells, plt, save,
                   save_gif, to_hwc)

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


# --------------------------------------------------------------------------- 1.1
def fig_mlp_vs_conv() -> None:
    """Dense -> weight sharing -> locality, as 8x8 weight matrices (1-D input of 8 values)."""
    n = 8
    rng = np.random.default_rng(0)
    dense = rng.random((n, n))
    offsets = np.arange(n)[None, :] - np.arange(n)[:, None]          # j - i
    shared_vals = rng.random(2 * n - 1)
    shared = shared_vals[offsets + n - 1]
    local = np.where(np.abs(offsets) <= 1, shared, np.nan)
    fig = plt.figure(figsize=(13, 3.9))
    titles = ["fully connected\n64 free weights", "+ weight sharing\n(same weight on each diagonal)\n15 free weights",
              "+ locality (|i - j| <= 1)\n= a convolution, kernel size 3\n3 free weights"]
    for k, (m, t) in enumerate(zip([dense, shared, local], titles)):
        ax = fig.add_axes([0.01 + 0.19 * k, 0.08, 0.17, 0.62])
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("white")
        ax.imshow(m, cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(length=0)
        for i in range(n + 1):
            ax.axhline(i - 0.5, color="white" if k < 2 else "#DDDDDD", lw=0.8)
            ax.axvline(i - 0.5, color="white" if k < 2 else "#DDDDDD", lw=0.8)
        ax.set_xlabel("input position j", fontsize=9)
        if k == 0:
            ax.set_ylabel("output position i", fontsize=9)
        ax.set_title(t, fontsize=10)
        if k < 2:
            fig.text(0.19 * k + 0.19, 0.39, "\u2192", fontsize=15, ha="center", va="center")
    axb = fig.add_axes([0.66, 0.12, 0.33, 0.66])
    names = ["dense layer\n3x32x32 -> 64x32x32", "SmallCNN conv1\n3 -> 64 ch, 3x3", "SmallCNN\n(whole model)",
             "SmallViT\n(whole model)"]
    vals = [3 * 32 * 32 * 64 * 32 * 32, 3 * 64 * 9, 1_148_874, 1_212_490]
    cols = ["#999999", C_KERNEL, C_CNN, C_VIT]
    axb.barh(range(4), vals, color=cols)
    axb.set_xscale("log")
    axb.set_yticks(range(4))
    axb.set_yticklabels(names, fontsize=9)
    axb.invert_yaxis()
    for i, v in enumerate(vals):
        axb.text(v * 1.3, i, f"{v:,}", va="center", fontsize=9)
    axb.set_xlim(1e2, 3e10)
    axb.set_xlabel("number of weights (log scale)")
    axb.set_title("how many weights? (one layer vs whole models)", fontsize=10)
    save(fig, "01_mlp_vs_conv")


# --------------------------------------------------------------------------- 1.2
def gif_cross_correlation() -> None:
    """A 3x3 kernel slides over a 5x5 input and fills the 3x3 output one entry at a time."""
    X = np.array([[1, 0, 2, 1, 0], [0, 3, 1, 0, 2], [2, 1, 0, 1, 1], [1, 0, 2, 3, 0], [0, 1, 1, 0, 2]])
    K = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
    Y = np.array([[(X[i:i + 3, j:j + 3] * K).sum() for j in range(3)] for i in range(3)])
    fig, ax = plt.subplots(figsize=(9.5, 4.2))

    def draw(step: int) -> None:
        ax.clear()
        ax.set_xlim(-0.3, 15.5)
        ax.set_ylim(-2.3, 6.2)
        ax.set_aspect("equal")
        ax.axis("off")
        i, j = divmod(step, 3)
        win = {(r, c) for r in range(i, i + 3) for c in range(j, j + 3)}
        grid_cells(ax, X.tolist(), 0, 5.2, color="#DCEBF7", highlight=win, hl_color=C_KERNEL)
        ax.text(2.5, 5.6, "input X (5 x 5)", ha="center")
        ax.text(5.7, 3.1, "*", fontsize=22, ha="center", va="center")
        grid_cells(ax, K.tolist(), 6.5, 4.6, color="#FBE5C0")
        ax.text(8.0, 5.0, "kernel K (3 x 3)", ha="center")
        ax.text(10.4, 3.1, "=", fontsize=22, ha="center", va="center")
        vals = [[Y[r][c] if 3 * r + c <= step else "" for c in range(3)] for r in range(3)]
        grid_cells(ax, vals, 11.3, 4.6, color="#D4EFE6", highlight={(i, j)}, hl_color=C_HIGHLIGHT)
        ax.text(12.8, 5.0, "output Y (3 x 3)", ha="center")
        patch = X[i:i + 3, j:j + 3]
        terms = [f"{patch[r, c]}*({K[r, c]})" for r in range(3) for c in range(3)]
        ax.text(7.6, -0.9, f"Y[{i},{j}] = " + " + ".join(terms[:5]) + " +", ha="center", fontsize=9.5)
        ax.text(7.6, -1.6, " + ".join(terms[5:]) + f" = {Y[i, j]}", ha="center", fontsize=9.5,
                color=C_HIGHLIGHT)

    frames = list(range(9)) + [8, 8]
    anim = animation.FuncAnimation(fig, lambda f: draw(f), frames=frames)
    save_gif(anim, "01_cross_correlation", fps=1)


# --------------------------------------------------------------------------- 1.3
def fig_output_size() -> None:
    """Three layers of our models, with the output-size formula filled in."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    configs = [
        ("SmallCNN conv: k=3, p=1, s=1", 3, 1, 1, "(32 + 2*1 - 3) / 1 + 1 = 32", C_KERNEL),
        ("SmallCNN max-pool: k=2, p=0, s=2", 2, 0, 2, "(32 + 0 - 2) / 2 + 1 = 16", C_SKY),
        ("SmallViT patch embedding: k=4, p=0, s=4", 4, 0, 4, "(32 + 0 - 4) / 4 + 1 = 8", C_VIT),
    ]
    for ax, (title, k, p, s, formula, col) in zip(axes, configs):
        n_in = 32 + 2 * p
        n_out = (32 + 2 * p - k) // s + 1
        ax.set_xlim(-1, 32 + 2 + 20)
        ax.set_ylim(-12, 36)
        ax.set_aspect("equal")
        ax.axis("off")
        # input grid (with padding ring)
        ax.add_patch(Rectangle((0, 0), n_in, n_in, facecolor=C_PAD if p else "white", ec="none"))
        ax.add_patch(Rectangle((p, p), 32, 32, facecolor="#DCEBF7", ec="black", lw=0.8))
        for t in range(n_in + 1):
            ax.plot([t, t], [0, n_in], color="#AAAAAA", lw=0.25)
            ax.plot([0, n_in], [t, t], color="#AAAAAA", lw=0.25)
        if s > 1:   # windows tile the image
            for t in range(0, 33, s):
                ax.plot([t, t], [0, 32], color=col, lw=0.9)
                ax.plot([0, 32], [t, t], color=col, lw=0.9)
        # one window (top-left) and the next one along the row
        for w, alpha in [(0, 0.85), (s, 0.4)]:
            ax.add_patch(Rectangle((w, n_in - k), k, k, facecolor=col, alpha=alpha, ec="black", lw=1.2))
        # output grid, scaled to fit
        scale = 16 / n_out if n_out > 16 else 1.0
        cell = 16 / n_out
        ox, oy = n_in + 4, (n_in - 16) / 2 + 8
        ax.add_patch(Rectangle((ox, oy), 16, 16, facecolor="#D4EFE6", ec="black", lw=0.8))
        for t in range(n_out + 1):
            ax.plot([ox + t * cell] * 2, [oy, oy + 16], color="#AAAAAA", lw=0.25 if n_out > 16 else 0.6)
            ax.plot([ox, ox + 16], [oy + t * cell] * 2, color="#AAAAAA", lw=0.25 if n_out > 16 else 0.6)
        ax.add_patch(Rectangle((ox, oy + 16 - cell), cell, cell, facecolor=C_HIGHLIGHT, ec="black", lw=0.8))
        ax.add_patch(Rectangle((ox + cell, oy + 16 - cell), cell, cell, facecolor=C_HIGHLIGHT, alpha=0.4,
                               ec="black", lw=0.8))
        arrow(ax, n_in + 0.5, n_in - k / 2, ox + cell / 2, oy + 16 - cell / 2, color="black", lw=1.0)
        ax.text(n_in / 2, -1.5, f"input 32 x 32" + (f"\n+ padding {p} (grey)" if p else ""),
                ha="center", va="top", fontsize=9.5)
        ax.text(ox + 8, oy - 1.5, f"output {n_out} x {n_out}",
                ha="center", va="top", fontsize=9.5)
        ax.set_title(title, fontsize=10.5)
        ax.text(27, -10.5, "n_out = (n + 2p - k) / s + 1:  " + formula, ha="center", fontsize=10,
                bbox=dict(facecolor="white", edgecolor=col, boxstyle="round,pad=0.3"))
    save(fig, "01_output_size")


# --------------------------------------------------------------------------- 1.5
def fig_pooling() -> None:
    """2x2 max and average pooling on the 4x4 example of the notebook (colour = window)."""
    X = [[1, 2, 0, 0], [3, 4, 0, 1], [0, 0, 5, 6], [1, 0, 7, 8]]
    cols = [["#FDE0C5", "#C9E4F5"], ["#D6EFD8", "#F3D1E5"]]
    fig, ax = blank_axes(figsize=(10, 3.6), xlim=(-0.3, 16), ylim=(-1.4, 4.8))
    for r in range(4):
        for c in range(4):
            ax.add_patch(Rectangle((c, 3 - r), 1, 1, facecolor=cols[r // 2][c // 2], ec="black", lw=1))
            ax.text(c + 0.5, 3.5 - r, str(X[r][c]), ha="center", va="center", fontsize=12)
    ax.text(2, 4.3, "input 4 x 4", ha="center")
    mx = [[4, 1], [1, 8]]
    av = [[2.5, 0.25], [0.25, 6.5]]
    for x0, vals, name in [(7, mx, "max pooling\n2 x 2, stride 2"), (12, av, "average pooling\n2 x 2, stride 2")]:
        for r in range(2):
            for c in range(2):
                ax.add_patch(Rectangle((x0 + c * 1.2, 2.6 - r * 1.2), 1.2, 1.2, facecolor=cols[r][c],
                                       ec="black", lw=1))
                ax.text(x0 + c * 1.2 + 0.6, 3.2 - r * 1.2, f"{vals[r][c]:g}", ha="center", va="center",
                        fontsize=12)
        ax.text(x0 + 1.2, 4.3, name, ha="center", va="center", fontsize=10)
    arrow(ax, 4.3, 2.0, 6.7, 2.0, color="#777777")
    ax.annotate("", xy=(11.75, 0.9), xytext=(4.3, 0.9),
                arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.4,
                                connectionstyle="arc3,rad=0.18"))
    ax.text(8, -0.9, "each output summarizes one coloured 2 x 2 window; no parameters are learned",
            ha="center", fontsize=10)
    save(fig, "01_pooling")


# --------------------------------------------------------------------------- 1.6
def _cnn_and_image():
    import ie582_tutorial as T
    model = T.load_model("cnn").cpu().eval()
    imgs, labels = cifar_examples(300, train=False)
    # A correctly classified horse whose probability is not saturated, so small changes show.
    best = None
    for i, l in enumerate(labels):
        if CLASSES[l] != "horse":
            continue
        with torch.no_grad():
            p = model(imgs[i][None]).softmax(-1)[0]
        if p.argmax() == l and 0.6 < p[l] < 0.9:
            best = i
            break
    return model, imgs[best], labels[best]


def _features(model, x):
    with torch.no_grad():
        f1 = model.features.block1(model.normalize(x))
        logits = model(x)
    return f1, logits.softmax(-1)[0]


def fig_equivariance() -> None:
    """Shift the input: block-1 feature maps shift with it (equivariance), the class
    probabilities barely change (invariance). Trained SmallCNN, circular shift by 4 px."""
    model, img, label = _cnn_and_image()
    x0 = img[None]
    x1 = torch.roll(x0, 4, dims=-1)
    f0, p0 = _features(model, x0)
    f1, p1 = _features(model, x1)
    ch = int(f0[0].mean(dim=(1, 2)).argmax())
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.3), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    for r, (x, f, p, name) in enumerate([(x0, f0, p0, "original"), (x1, f1, p1, "shifted right by 4 px")]):
        axes[r, 0].imshow(to_hwc(x[0]), interpolation="nearest")
        axes[r, 0].set_ylabel(name, fontsize=10)
        axes[r, 1].imshow(f[0, ch].numpy(), cmap="magma", interpolation="nearest")
        for a in axes[r, :2]:
            a.set_xticks([])
            a.set_yticks([])
        for c in (0, 1):
            axes[r, c].axvline(12 + 4 * r - 0.5, color=C_HIGHLIGHT, lw=1.6, ls="--")
        axes[r, 2].barh(range(10), p.numpy(), color=[C_HIGHLIGHT if k == label else C_LIGHT
                                                     for k in range(10)], ec="black", lw=0.5)
        axes[r, 2].set_yticks(range(10))
        axes[r, 2].set_yticklabels(CLASSES, fontsize=8.5)
        axes[r, 2].invert_yaxis()
        axes[r, 2].set_xlim(0, 1)
        axes[r, 2].text(0.98, 9, f"P(horse) = {p[label]:.3f}", ha="right", fontsize=10,
                        color=C_HIGHLIGHT)
    axes[0, 0].set_title("input image", fontsize=10.5)
    axes[0, 1].set_title(f"block-1 feature map (channel {ch})\nEQUIVARIANT: moves with the input",
                         fontsize=10)
    axes[0, 2].set_title("class probabilities: APPROXIMATELY INVARIANT\n"
                         "same prediction; confidence moves a little", fontsize=10)
    axes[1, 2].set_xlabel("probability")
    fig.tight_layout()
    save(fig, "01_equivariance")


def gif_shift() -> None:
    """Slide the image 0..8 px: feature map tracks the content, probabilities stay put."""
    model, img, label = _cnn_and_image()
    x0 = img[None]
    f0, _ = _features(model, x0)
    ch = int(f0[0].mean(dim=(1, 2)).argmax())
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1, 1, 1.4]})

    def draw(s: int) -> None:
        x = torch.roll(x0, s, dims=-1)
        f, p = _features(model, x)
        for a in axes:
            a.clear()
        axes[0].imshow(to_hwc(x[0]), interpolation="nearest")
        axes[0].set_title(f"input, shifted {s} px", fontsize=10)
        axes[1].imshow(f[0, ch].numpy(), cmap="magma", interpolation="nearest")
        axes[1].set_title("block-1 feature map", fontsize=10)
        for a in axes[:2]:
            a.axvline(12 + s - 0.5, color=C_HIGHLIGHT, lw=1.5, ls="--")
            a.set_xticks([])
            a.set_yticks([])
        axes[2].barh(range(10), p.numpy(), color=[C_HIGHLIGHT if k == label else C_LIGHT for k in range(10)],
                     ec="black", lw=0.5)
        axes[2].set_yticks(range(10))
        axes[2].set_yticklabels(CLASSES, fontsize=8)
        axes[2].invert_yaxis()
        axes[2].set_xlim(0, 1)
        axes[2].set_title(f"P(horse) = {p[label]:.3f}", fontsize=10)
        fig.tight_layout()

    frames = list(range(9)) + list(range(7, 0, -1))
    save_gif(animation.FuncAnimation(fig, draw, frames=frames), "01_shift", fps=3)


# --------------------------------------------------------------------------- 1.7
LAYERS = [("conv", 3, 1, 1), ("conv", 3, 1, 1), ("pool", 2, 2, 0), ("conv", 3, 1, 1), ("conv", 3, 1, 1),
          ("pool", 2, 2, 0), ("conv", 3, 1, 1), ("conv", 3, 1, 1)]
NAMES = ["block1.conv1", "block1.conv2", "pool1", "block2.conv1", "block2.conv2", "pool2",
         "block3.conv1", "block3.conv2"]
RF = [3, 5, 6, 10, 14, 16, 24, 32]


def fig_receptive_field() -> None:
    """Left: the 1-D cone of one block-3 unit through every layer. Right: the receptive
    field after each layer drawn on an image."""
    sizes = [32]
    for kind, k, s, p in LAYERS:
        sizes.append((sizes[-1] + 2 * p - k) // s + 1)
    # backward cone of the top unit at index 3 (of 8)
    intervals = [(3, 3)]
    for (kind, k, s, p), n_in in zip(reversed(LAYERS), reversed(sizes[:-1])):
        a, b = intervals[-1]
        intervals.append((max(0, a * s - p), min(n_in - 1, b * s - p + k - 1)))
    intervals = intervals[::-1]
    fig = plt.figure(figsize=(13.5, 5.2))
    ax = fig.add_axes([0.0, 0.03, 0.6, 0.92])
    ax.set_xlim(-6.5, 33)
    ax.set_ylim(-0.8, len(sizes) - 0.2)
    ax.axis("off")
    labels = ["input"] + NAMES
    for lvl, (n, (a, b), lab) in enumerate(zip(sizes, intervals, labels)):
        w = 32 / n
        for i in range(n):
            inside = a <= i <= b
            ax.add_patch(Rectangle((i * w + 0.08, lvl - 0.28), w - 0.16, 0.56,
                                   facecolor=C_HIGHLIGHT if (lvl == len(sizes) - 1 and inside) else
                                   (C_KERNEL if inside else "#E4E4E4"), ec="none"))
        ax.text(-0.6, lvl, f"{lab} ({n})", ha="right", va="center", fontsize=9)
        if lvl > 0:
            ax.text(32.6, lvl, f"RF {RF[lvl - 1]}", va="center", fontsize=9, color=C_HIGHLIGHT)
    ax.text(16, len(sizes) - 0.35 + 0.1, "", ha="center")
    ax.set_title("units that can influence one block-3 unit (orange), layer by layer\n"
                 "(1-D slice; numbers = units per row; the cone is clipped at the image border)",
                 fontsize=10)
    img = cifar_examples(13)[0][12]
    ax2 = fig.add_axes([0.62, 0.08, 0.36, 0.84])
    ax2.imshow(to_hwc(img), interpolation="nearest")
    cmap = plt.get_cmap("plasma")
    c0 = 15.5
    for k, (r, name) in enumerate(zip(RF, NAMES)):
        ax2.add_patch(Rectangle((c0 - r / 2 - 0.0, c0 - r / 2), r, r, fill=False,
                                ec=cmap(k / (len(RF) - 1) * 0.85), lw=2.0, label=f"{name}: {r} px"))
    ax2.set_xlim(-0.8, 31.8)
    ax2.set_ylim(31.8, -0.8)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax2.set_title("theoretical receptive field after each layer", fontsize=10)
    save(fig, "01_receptive_field")


# --------------------------------------------------------------------------- 1.8
def fig_bn_ln() -> None:
    """Which entries share one mean/variance: BatchNorm2d (CNN) vs LayerNorm (ViT).
    Cube axes: x along the front face, y into the page (batch), z up."""
    fig = plt.figure(figsize=(11, 4.8))
    specs = [
        ("BatchNorm2d (SmallCNN)\none mean / variance per CHANNEL,\nshared by all images and all positions",
         ("C (channels)", "N (batch)", "H x W (positions)"), (6, 5, 6), lambda c, n, h: c == 1, C_INPUT),
        ("LayerNorm (SmallViT)\none mean / variance per TOKEN of one image,\nover its 192 features only",
         ("tokens (65)", "N (batch)", "D (192 features)"), (6, 5, 6), lambda t, n, d: t == 1 and n == 0, C_VIT),
    ]
    for k, (title, names, shape, sel, col) in enumerate(specs):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        filled = np.ones(shape, dtype=bool)
        colors = np.empty(shape, dtype=object)
        for idx in np.ndindex(shape):
            colors[idx] = col if sel(*idx) else "#F2F2F2"
        ax.voxels(filled, facecolors=colors, edgecolor="#888888", linewidth=0.4)
        ax.set_xlabel(names[0], fontsize=9.5, labelpad=-10)
        ax.set_ylabel(names[1], fontsize=9.5, labelpad=-10)
        ax.set_zlabel(names[2], fontsize=9.5, labelpad=-10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_box_aspect(shape)
        ax.view_init(elev=20, azim=-62)
        ax.set_title(title, fontsize=10)
    fig.subplots_adjust(wspace=-0.15, left=0.0, right=1.0, top=0.84, bottom=0.02)
    save(fig, "01_bn_ln")


# --------------------------------------------------------------------------- 1.9
def fig_smallcnn() -> None:
    """SmallCNN as slabs: height ~ spatial size, width ~ log(channels); params and RF per block."""
    fig, ax = blank_axes(figsize=(14, 5.2), xlim=(0, 31), ylim=(-3.8, 7.4))
    stages = [  # name, C, H, colour, shape note
        ("input", 3, 32, C_INPUT, "3 x 32 x 32"),
        ("block1", 64, 32, C_KERNEL, "64 x 32 x 32"),
        ("pool1", 64, 16, C_SKY, "64 x 16 x 16"),
        ("block2", 128, 16, C_KERNEL, "128 x 16 x 16"),
        ("pool2", 128, 8, C_SKY, "128 x 8 x 8"),
        ("block3", 256, 8, C_KERNEL, "256 x 8 x 8"),
        ("GAP", 256, 1, C_OUTPUT, "256"),
        ("linear", 10, 1, C_HIGHLIGHT, "10 logits"),
    ]
    depth, gap = 0.8, 1.15
    x, centers, prev_right = 0.4, {}, None
    for name, C, H, col, note in stages:
        if H > 1:
            w, h = 0.35 + 0.42 * np.log2(C / 2), 0.17 * H
        else:
            w, h = 0.35, 0.016 * C + 0.25
        y = 3.2 - h / 2
        ax.add_patch(Rectangle((x, y), w, h, facecolor=col, ec="black", lw=1, alpha=0.9))
        if H > 1:
            ax.add_patch(Polygon([(x, y + h), (x + depth, y + h + depth * 0.6),
                                  (x + w + depth, y + h + depth * 0.6), (x + w, y + h)],
                                 closed=True, facecolor=col, ec="black", lw=1, alpha=0.6))
            ax.add_patch(Polygon([(x + w, y), (x + w + depth, y + depth * 0.6),
                                  (x + w + depth, y + h + depth * 0.6), (x + w, y + h)],
                                 closed=True, facecolor=col, ec="black", lw=1, alpha=0.45))
        right = x + w + (depth if H > 1 else 0)
        if prev_right is not None:
            arrow(ax, prev_right + 0.1, 3.2, x - 0.1, 3.2, color="#777777", lw=1.1)
        cx = x + (w + (depth if H > 1 else 0)) / 2
        centers[name] = cx
        ax.text(cx, 7.0, name, ha="center", fontsize=10, fontweight="bold")
        ax.text(cx, 0.0, note, ha="center", va="top", fontsize=8.5)
        prev_right = right
        x = right + (2.4 if name == "block3" else gap)
    for name, text in [("block1", "2 x [conv3x3, BN, ReLU]\n38,848 params\nRF 5 px"),
                       ("block2", "2 x [conv3x3, BN, ReLU]\n221,696 params\nRF 14 px"),
                       ("block3", "2 x [conv3x3, BN, ReLU]\n885,760 params\nRF 32 px")]:
        ax.text(centers[name], -1.1, text, ha="center", va="top", fontsize=8.5,
                bbox=dict(facecolor="#FFF6E5", edgecolor=C_KERNEL, boxstyle="round,pad=0.25"))
    ax.text((centers["GAP"] + centers["linear"]) / 2, -1.1,
            "GAP: average over 8 x 8\npositions (0 params)\nLinear 256 -> 10: 2,570 params",
            ha="center", va="top", fontsize=8.5,
            bbox=dict(facecolor="#DDF2EA", edgecolor=C_OUTPUT, boxstyle="round,pad=0.25"))
    ax.text(15.5, -3.6, "total 1,148,874 parameters; max-pool 2x2 after blocks 1 and 2 only; "
            "slab height ~ spatial size, width ~ log(channels)", ha="center", fontsize=9.5)
    ax.set_xlim(0, max(31, x))
    save(fig, "01_smallcnn")


if __name__ == "__main__":
    fig_mlp_vs_conv()
    gif_cross_correlation()
    fig_output_size()
    fig_pooling()
    fig_equivariance()
    gif_shift()
    fig_receptive_field()
    fig_bn_ln()
    fig_smallcnn()
