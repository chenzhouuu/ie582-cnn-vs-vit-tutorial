"""Illustrations for Notebook 03 (the Vision Transformer).

Writes figures/03_*.png and figures/03_*.gif. Run from the repository root:
    python tools/figures/make_all.py 03
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle, Ellipse

from style import (C_CNN, C_HIGHLIGHT, C_INPUT, C_KERNEL, C_LIGHT, C_OUTPUT, C_SKY, C_VIT,
                   C_YELLOW, arrow, blank_axes, box, cifar_examples, save, save_gif, to_hwc)

IMG_INDEX = 12   # a horse; the same image Notebook 03 uses in §3.1
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship",
           "truck")


def the_image():
    imgs, labels = cifar_examples(IMG_INDEX + 1)
    return to_hwc(imgs[IMG_INDEX]), labels[IMG_INDEX]


def patches_of(img, p):
    """HxWx3 array -> list of (row, col, pxpx3 patch), row-major."""
    g = img.shape[0] // p
    return [(r, c, img[r * p:(r + 1) * p, c * p:(c + 1) * p]) for r in range(g) for c in range(g)]


def show_img(ax, img, x, y, size, grid=None, color="white", lw=1.0):
    """imshow an image with lower-left corner (x, y) and side `size` in data units."""
    ax.imshow(img, extent=(x, x + size, y, y + size), interpolation="nearest", zorder=2)
    if grid:
        for k in range(grid + 1):
            t = k * size / grid
            ax.plot([x + t, x + t], [y, y + size], color=color, lw=lw, zorder=3)
            ax.plot([x, x + size], [y + t, y + t], color=color, lw=lw, zorder=3)


def token_bar(ax, x, y, w, h, color, label="", alpha=0.75, fontsize=8):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="black", lw=0.6,
                           alpha=alpha, zorder=2))
    if label:
        ax.text(x + w / 2, y - 0.12, label, ha="center", va="top", fontsize=fontsize)


# --------------------------------------------------------------------------------------
# 3.4 The whole SmallViT on a real CIFAR-10 image
# --------------------------------------------------------------------------------------
def fig_vit_pipeline():
    img, label = the_image()
    fig, ax = blank_axes(figsize=(15, 6.4), xlim=(-0.2, 23.2), ylim=(-1.6, 8.4))
    # 1. image with 8x8 grid
    show_img(ax, img, 0, 3.2, 3.6, grid=8, color="white", lw=0.8)
    ax.text(1.8, 2.95, f"32×32 image ('{CLASSES[label]}')\ncut into 8×8 patches of 4×4",
            ha="center", va="top", fontsize=9.5)
    arrow(ax, 3.75, 5.0, 4.6, 5.0)
    # 2. sequence of patches
    pts = patches_of(img, 4)
    shown = [0, 1, 2, 3, 61, 62, 63]
    x = 4.8
    for k, idx in enumerate(shown):
        if k == 4:
            ax.text(x + 0.25, 5.0, "…", fontsize=16, ha="center", va="center")
            x += 0.6
        r, c, ptc = pts[idx]
        show_img(ax, ptc, x, 4.65, 0.7)
        ax.text(x + 0.35, 4.5, f"{idx + 1}", ha="center", va="top", fontsize=7.5)
        x += 0.85
    ax.text(7.95, 5.75, "64 patches, each flattened to 4·4·3 = 48 numbers", ha="center",
            fontsize=9.5)
    # 3. linear projection
    arrow(ax, 7.95, 4.1, 7.95, 3.45)
    box(ax, 5.0, 2.55, 5.9, 0.85, "Linear 48 → 192 (shared by all patches)\n"
        "= Conv2d(3, 192, kernel 4, stride 4)", fc=C_KERNEL, fontsize=9, alpha=0.55)
    arrow(ax, 7.95, 2.5, 7.95, 1.9)
    # 4. tokens: CLS + 64 tokens, + positional embedding
    tx = 5.0
    token_bar(ax, tx, 0.0, 0.32, 1.7, C_VIT, "CLS", fontsize=8)
    for k in range(10):
        token_bar(ax, tx + 0.5 + k * 0.42, 0.0, 0.32, 1.7, C_INPUT)
    ax.text(tx + 0.5 + 10 * 0.42 + 0.15, 0.85, "…", fontsize=14, va="center")
    ax.text(tx + 2.6, -0.12, "64 patch tokens, 192 dims each", ha="center", va="top", fontsize=8)
    ax.text(10.55, 0.85, "+", fontsize=18, va="center", ha="center")
    for k in range(5):
        token_bar(ax, 10.9 + k * 0.25, 0.0, 0.18, 1.7, C_YELLOW, alpha=0.9)
    ax.text(11.45, -0.12, "positional\nembedding e₀…e₆₄", ha="center", va="top", fontsize=8)
    ax.text(12.85, 1.15, "=", fontsize=14, va="center", ha="center")
    ax.text(12.85, 0.5, "65 × 192", fontsize=9.5, va="center", ha="center")
    arrow(ax, 13.55, 0.85, 14.15, 0.85)
    # 5. encoder
    box(ax, 14.2, -0.35, 4.0, 4.6, "", fc="white", ec="black")
    ax.text(16.2, 3.75, "4 Transformer blocks", ha="center", fontsize=10, fontweight="bold")
    for k, (name, col) in enumerate([("LN → MSA (3 heads × 64)", C_SKY),
                                     ("LN → MLP 192→384→192", C_KERNEL)]):
        box(ax, 14.45, 0.4 + k * 1.5, 3.5, 0.9, name, fc=col, fontsize=8.5, alpha=0.55)
        ax.text(16.2, 1.45 + k * 1.5, "+ residual", ha="center", fontsize=7.5, color="#444444")
    ax.text(16.2, -0.65, "65 × 192 in, 65 × 192 out", ha="center", va="top", fontsize=8.5)
    # 6. head
    arrow(ax, 18.3, 3.2, 18.9, 4.6)
    token_bar(ax, 18.95, 4.4, 0.32, 1.7, C_VIT)
    ax.text(19.11, 6.25, "CLS\noutput", ha="center", fontsize=8.5)
    arrow(ax, 19.35, 5.25, 19.8, 5.25)
    box(ax, 19.85, 4.85, 1.9, 0.8, "LN → Linear\n192 → 10", fc=C_OUTPUT, fontsize=8.5, alpha=0.5)
    arrow(ax, 20.8, 4.8, 20.8, 4.2)
    # Real output of the trained SmallViT (checkpoints/vit_p4.pt) for this image.
    import torch
    from ie582_tutorial import load_model
    imgs, _ = cifar_examples(IMG_INDEX + 1)
    vit = load_model("vit_p4").cpu().eval()
    with torch.no_grad():
        probs = vit(imgs[IMG_INDEX][None]).softmax(-1)[0].numpy()
    for k, pv in enumerate(probs):
        ax.add_patch(Rectangle((19.85 + k * 0.19, 2.6), 0.15, 1.5 * pv,
                               facecolor=C_HIGHLIGHT if k == label else "gray", zorder=2))
    ax.text(20.8, 2.45, f"10 class probabilities of the\ntrained model "
            f"(P(horse) = {probs[label]:.2f})", ha="center", va="top", fontsize=8.5)
    ax.text(11.5, 8.15, "SmallViT (p = 4): 1,212,490 parameters", ha="center", fontsize=13,
            fontweight="bold")
    save(fig, "03_vit_pipeline")


# --------------------------------------------------------------------------------------
# 3.1 GIF: patches leave the image and line up as a sequence
# --------------------------------------------------------------------------------------
def gif_patchify():
    img, _ = the_image()
    p, g = 4, 8
    pts = patches_of(img, p)
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    ax.set_xlim(-0.5, 17.0)
    ax.set_ylim(-0.6, 13.4)
    ax.set_aspect("equal")
    ax.axis("off")
    size = 0.92
    start = [(4.3 + c * 1.0, 12.0 - r * 1.0) for r, c, _ in pts]            # image layout
    end = [((k % 16) * 1.05, 3.6 - (k // 16) * 1.25) for k in range(64)]   # 4 rows of 16 = sequence
    ims = [ax.imshow(ptc, extent=(0, size, 0, size), interpolation="nearest") for _, _, ptc in pts]
    nums = [ax.text(0, 0, "", fontsize=6, ha="center", va="top") for _ in pts]
    title = ax.text(8.2, 13.2, "", ha="center", fontsize=11)
    frames = 40

    def update(f):
        t = np.clip((f - 8) / 20, 0, 1)            # pause, move, pause
        t = t * t * (3 - 2 * t)
        for k, (im, tx) in enumerate(zip(ims, nums)):
            x = (1 - t) * start[k][0] + t * end[k][0]
            y = (1 - t) * start[k][1] + t * end[k][1]
            im.set_extent((x, x + size, y, y + size))
            tx.set_position((x + size / 2, y - 0.02))
            tx.set_text(str(k + 1) if t > 0.95 else "")
        title.set_text("an image (8×8 grid of 4×4 patches)" if t < 0.05 else
                       "… becomes a sequence of 64 tokens (row-major order; read left to right, row by row)" if t > 0.95 else
                       "patchify")
        return ims

    anim = animation.FuncAnimation(fig, update, frames=frames)
    save_gif(anim, "03_patchify", fps=8)


# --------------------------------------------------------------------------------------
# 3.2 Patch embedding = flatten + linear = strided convolution
# --------------------------------------------------------------------------------------
def fig_patch_embed_conv():
    img, _ = the_image()
    fig, ax = blank_axes(figsize=(13.5, 5.0), xlim=(-0.3, 20.5), ylim=(-1.6, 6.2))
    # left: flatten + linear
    ax.text(4.6, 5.9, "View 1: flatten each patch, multiply by E", ha="center", fontsize=11.5,
            fontweight="bold")
    show_img(ax, img, 0, 1.0, 3.6, grid=8, color="white", lw=0.6)
    ax.add_patch(Rectangle((0.45 * 3, 1.0 + 3.6 - 3 * 0.45), 0.45, 0.45, facecolor="none",
                           edgecolor=C_HIGHLIGHT, lw=2.5, zorder=4))
    ax.text(1.8, 0.75, "patch (row 2, col 3)", ha="center", va="top", fontsize=9,
            color=C_HIGHLIGHT)
    arrow(ax, 3.75, 3.0, 4.4, 3.0)
    for k in range(12):
        ax.add_patch(Rectangle((4.5, 4.6 - k * 0.27), 0.3, 0.27,
                               facecolor=plt.cm.Blues(0.2 + 0.06 * k), edgecolor="black", lw=0.4))
    ax.text(4.65, 1.25, "x: 48", ha="center", va="top", fontsize=9)
    ax.text(5.3, 3.0, "×", fontsize=16, va="center")
    ax.add_patch(Rectangle((5.75, 1.6), 1.6, 3.2, facecolor=C_KERNEL, alpha=0.5, edgecolor="black"))
    ax.text(6.55, 3.2, "E\n192 × 48", ha="center", va="center", fontsize=10)
    ax.text(7.65, 3.0, "=", fontsize=16, va="center")
    for k in range(12):
        ax.add_patch(Rectangle((8.1, 4.6 - k * 0.27), 0.3, 0.27,
                               facecolor=plt.cm.Greens(0.2 + 0.06 * k), edgecolor="black", lw=0.4))
    ax.text(8.25, 1.25, "token: 192", ha="center", va="top", fontsize=9)
    ax.text(4.6, -0.6, "the same E for all 64 patches", ha="center", fontsize=9.5)
    # right: convolution with stride = kernel
    x0 = 11.2
    ax.text(x0 + 4.4, 5.9, "View 2: Conv2d(3, 192, kernel 4, stride 4)", ha="center",
            fontsize=11.5, fontweight="bold")
    show_img(ax, img, x0, 1.0, 3.6, grid=8, color="white", lw=0.6)
    for k, (r, c) in enumerate([(0, 0), (0, 1), (0, 2), (1, 0)]):
        ax.add_patch(Rectangle((x0 + c * 0.45, 1.0 + 3.6 - (r + 1) * 0.45), 0.45, 0.45,
                               facecolor=C_KERNEL, alpha=0.55 - 0.1 * k, edgecolor=C_KERNEL, lw=2,
                               zorder=4))
    arrow(ax, x0 + 0.25, 4.75, x0 + 1.3, 4.75, color=C_KERNEL)
    ax.text(x0 + 1.4, 4.75, "stride 4: windows tile the image,\nno overlap, no gap",
            va="center", fontsize=9)
    arrow(ax, x0 + 3.75, 3.0, x0 + 4.5, 3.0)
    # output grid 8x8x192 drawn as a slab
    for d in range(4):
        ax.add_patch(Rectangle((x0 + 4.7 + d * 0.15, 1.3 + d * 0.15), 2.6, 2.6,
                               facecolor=plt.cm.Greens(0.25 + 0.1 * d), edgecolor="black", lw=0.6))
    ax.text(x0 + 6.25, 0.95, "8 × 8 × 192", ha="center", va="top", fontsize=9.5)
    arrow(ax, x0 + 7.65, 2.75, x0 + 8.3, 2.75)
    ax.text(x0 + 8.4, 2.75, "flatten\n64 × 192", va="center", fontsize=9.5)
    ax.text(x0 + 4.4, -0.6, "kernel K: 192 × 3 × 4 × 4 = the same 9,216 weights as E (+192 biases)",
            ha="center", fontsize=9.5)
    ax.text(10.1, -1.35, "E[o, :] = vec(K[o, :, :, :])  →  identical tokens "
            "(requires: no padding, 32 divisible by 4, matching flattening order)",
            ha="center", fontsize=10, color=C_HIGHLIGHT)
    save(fig, "03_patch_embed_conv")


# --------------------------------------------------------------------------------------
# 3.3 Class token and positional embedding
# --------------------------------------------------------------------------------------
def fig_cls_pos():
    fig, ax = blank_axes(figsize=(14, 5.0), xlim=(-0.5, 21.5), ylim=(-1.4, 6.3))
    names = ["cls"] + [str(k) for k in range(1, 6)] + ["…"] + ["64"]
    x = 0.5
    xs = []
    for n in names:
        if n == "…":
            ax.text(x + 0.3, 3.9, "…", fontsize=14, ha="center", va="center")
            ax.text(x + 0.3, 1.5, "…", fontsize=14, ha="center", va="center")
            x += 0.8
            continue
        xs.append(x)
        is_cls = n == "cls"
        token_bar(ax, x, 3.2, 0.55, 1.4, C_VIT if is_cls else C_INPUT)
        ax.text(x + 0.27, 4.8, "z$_{cls}$" if is_cls else f"Ex$_{{{n}}}$", ha="center",
                fontsize=9.5)
        ax.text(x + 0.27, 2.75, "+", ha="center", va="center", fontsize=13)
        token_bar(ax, x, 0.8, 0.55, 1.4, C_YELLOW, alpha=0.9)
        ax.text(x + 0.27, 0.55, f"e$_{{{0 if is_cls else n}}}$", ha="center", va="top",
                fontsize=9.5)
        x += 1.0
    ax.text(-0.3, 3.9, "tokens", ha="right", va="center", fontsize=10)
    ax.text(-0.3, 1.5, "positions", ha="right", va="center", fontsize=10)
    ax.text(4.0, 6.0, "Input to the first block: Z⁽⁰⁾ = [z$_{cls}$; Ex$_1$; …; Ex$_{64}$] + "
            "[e$_0$; e$_1$; …; e$_{64}$]", ha="center", fontsize=11)
    ax.text(4.0, -0.6, "z$_{cls}$ and e$_0$…e$_{64}$ are learned parameters\n"
            "(192 + 65·192 = 12,672 numbers)", ha="center", va="top", fontsize=9.5)
    # right: index -> 2-D location
    gx, gy, cell = 11.3, 0.4, 0.62
    for r in range(8):
        for c in range(8):
            k = r * 8 + c + 1
            hl = k in (1, 2, 9)
            ax.add_patch(Rectangle((gx + c * cell, gy + (7 - r) * cell), cell, cell,
                                   facecolor=C_HIGHLIGHT if hl else "white", alpha=0.6 if hl else 1,
                                   edgecolor="gray", lw=0.6))
            ax.text(gx + (c + 0.5) * cell, gy + (7.5 - r) * cell, str(k), ha="center",
                    va="center", fontsize=7.5)
    ax.text(gx + 4 * cell, 5.6, "where token n came from", ha="center", fontsize=11,
            fontweight="bold")
    ax.text(gx + 8 * cell + 2.4, 3.0, "e$_n$ is indexed by n only.\nThe model is never told\n"
            "that patch 9 sits below\npatch 1 and next to 10:\nthe 2-D layout must be\n"
            "learned from data.", ha="center", va="center", fontsize=9.5)
    save(fig, "03_cls_pos_embedding")


# --------------------------------------------------------------------------------------
# 3.5 Parameter breakdown
# --------------------------------------------------------------------------------------
def fig_param_breakdown():
    from ie582_tutorial import build_model, count_params
    groups = ["patch_embed", "pos_embed", "cls_token", "blocks", "norm", "head"]
    colors = {"patch_embed": C_KERNEL, "pos_embed": C_YELLOW, "cls_token": C_VIT,
              "blocks": C_SKY, "norm": C_LIGHT, "head": C_OUTPUT}
    configs = [("p = 2", dict(patch_size=2)), ("p = 4", dict(patch_size=4)),
               ("p = 8", dict(patch_size=8)), ("p = 4, no pos. emb.", dict(patch_size=4, use_pos_embed=False))]
    rows = []
    for name, kw in configs:
        m = build_model("vit", **kw)
        d = {g: 0 for g in groups}
        for n, prm in m.named_parameters():
            d[n.split(".")[0]] += prm.numel()
        rows.append((name, d, count_params(m)))
    cnn_total = count_params(build_model("cnn"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.8), width_ratios=[1.25, 1])
    for i, (name, d, tot) in enumerate(rows):
        left = 0
        for g in groups:
            a.barh(i, d[g], left=left, color=colors[g], edgecolor="black", lw=0.4,
                   label=g if i == 0 else None)
            left += d[g]
        a.text(left + 15_000, i, f"{tot:,}", va="center", fontsize=9)
    a.barh(len(rows), cnn_total, color=C_CNN, alpha=0.6, label="SmallCNN (all)")
    a.text(cnn_total + 15_000, len(rows), f"{cnn_total:,}", va="center", fontsize=9)
    a.set_yticks(range(len(rows) + 1), [r[0] for r in rows] + ["SmallCNN"])
    a.invert_yaxis()
    a.set_xlim(0, 1.45e6)
    a.set_xlabel("parameters")
    a.set_title("Total: the 4 blocks (1,188,096) dominate every ViT", fontsize=11)
    a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
    # zoom on what changes
    small = ["patch_embed", "pos_embed", "cls_token"]
    w = 0.25
    for j, g in enumerate(small):
        vals = [d[g] for _, d, _ in rows]
        bars = b.bar(np.arange(len(rows)) + (j - 1) * w, vals, w, color=colors[g], edgecolor="black",
                     lw=0.4, label=g)
        for bar, v in zip(bars, vals):
            if v:
                b.text(bar.get_x() + w / 2, v + 600, f"{v:,}", ha="center", fontsize=7, rotation=90)
    b.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    b.set_ylim(0, 62_000)
    b.set_title("Zoom: only the embeddings depend on p", fontsize=11)
    b.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "03_param_breakdown")


# --------------------------------------------------------------------------------------
# 3.6 Tokens and attention-matrix size versus patch size
# --------------------------------------------------------------------------------------
def fig_tokens_vs_patch():
    from ie582_tutorial import build_model, vit_macs
    img, _ = the_image()
    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], width_ratios=[1, 1, 1, 1.25], hspace=0.45)
    sizes = [8, 4, 2]
    macs = {}
    for j, p in enumerate(sizes):
        g = 32 // p
        n = g * g + 1
        macs[p] = vit_macs(build_model("vit", patch_size=p))["total"] / 1e6
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(img, interpolation="nearest")
        for k in range(g + 1):
            ax.axhline(k * p - 0.5, color="white", lw=0.8)
            ax.axvline(k * p - 0.5, color="white", lw=0.8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"p = {p}: {g}×{g} = {g * g} patches\n{n} tokens with CLS", fontsize=10.5)
        ax2 = fig.add_subplot(gs[1, j])
        ax2.set_xlim(0, 260)
        ax2.set_ylim(0, 260)
        ax2.set_aspect("equal")
        ax2.add_patch(Rectangle((0, 260 - n), n, n, facecolor=C_HIGHLIGHT, alpha=0.6,
                                edgecolor="black"))
        ax2.add_patch(Rectangle((0, 0), 257, 257, facecolor="none", edgecolor="gray", ls=":"))
        ax2.set_xticks([])
        ax2.set_yticks([])
        for s_ in ax2.spines.values():
            s_.set_visible(False)
        ax2.set_title(f"attention matrix {n}×{n}\n= {n * n:,} entries per head", fontsize=10)
        ax2.text(130, -12, f"≈ {macs[p]:.0f} M MACs per image", ha="center", va="top", fontsize=10)
    ax3 = fig.add_subplot(gs[:, 3])
    ps = np.array(sizes)
    ns = (32 // ps) ** 2 + 1
    ax3.plot(ps, ns, "o-", color=C_INPUT, label="tokens N+1")
    ax3.plot(ps, ns ** 2 / 100, "s-", color=C_HIGHLIGHT, label="attention entries / 100")
    ax3.plot(ps, [macs[p] for p in ps], "^-", color=C_KERNEL, label="M MACs per image")
    ax3.set_xscale("log", base=2)
    ax3.set_yscale("log")
    ax3.set_xticks(ps, [str(p) for p in ps])
    ax3.set_xlabel("patch size p")
    ax3.set_title("halving p: 4× tokens, ~16× attention", fontsize=10.5)
    ax3.legend(fontsize=8.5)
    fig.suptitle("Patch size sets the sequence length (squares drawn to scale)", fontsize=12,
                 fontweight="bold")
    save(fig, "03_tokens_vs_patch_size")


# --------------------------------------------------------------------------------------
# 3.7 Without positional embeddings: a bag of patches
# --------------------------------------------------------------------------------------
def fig_set_of_patches():
    img, label = the_image()
    rng = np.random.default_rng(3)
    perm = rng.permutation(64)
    pts = patches_of(img, 4)
    shuffled = np.zeros_like(img)
    for dst, src in enumerate(perm):
        r, c = divmod(dst, 8)
        shuffled[r * 4:(r + 1) * 4, c * 4:(c + 1) * 4] = pts[src][2]
    fig, ax = blank_axes(figsize=(13, 5.2), xlim=(-0.3, 20), ylim=(-1.4, 7.0))
    show_img(ax, img, 0, 3.6, 2.8)
    ax.text(1.4, 6.65, "original", ha="center", fontsize=10.5, fontweight="bold")
    show_img(ax, shuffled, 0, 0.0, 2.8)
    ax.text(1.4, -0.15, "patches shuffled\n(aligned to the 4-px grid)", ha="center", va="top",
            fontsize=9.5)
    for y in (5.0, 1.4):
        arrow(ax, 3.0, y, 5.3, 3.3)
    # the bag
    ax.add_patch(Ellipse((8.4, 3.3), 5.6, 5.4, facecolor="#F6F1FA", edgecolor=C_VIT, lw=2))
    pos = rng.uniform(-1, 1, (64, 2))
    pos = pos / np.maximum(1, np.linalg.norm(pos, axis=1, keepdims=True))
    for k in range(64):
        x = 8.4 + pos[k, 0] * 2.25 - 0.17
        y = 3.3 + pos[k, 1] * 2.15 - 0.17
        show_img(ax, pts[k][2], x, y, 0.34)
    ax.text(8.4, -0.35, "the same set of 64 patch embeddings\n(no positional embedding: order is lost)",
            ha="center", va="top", fontsize=9.5)
    arrow(ax, 11.3, 3.3, 12.6, 3.3)
    box(ax, 12.7, 2.4, 3.2, 1.8, "4 blocks\n(permutation-\nequivariant)\n+ CLS readout",
        fc=C_LIGHT, fontsize=9.5)
    arrow(ax, 16.0, 3.3, 16.8, 3.3)
    ax.text(18.3, 3.3, "identical\nlogits\nfor both\nimages", ha="center", va="center",
            fontsize=11, color=C_HIGHLIGHT, fontweight="bold")
    ax.text(10.0, 6.75, "SmallViT without positional embedding: a function of the set of patches",
            ha="center", fontsize=12, fontweight="bold")
    save(fig, "03_set_of_patches")


# --------------------------------------------------------------------------------------
# 3.8 CNN vs ViT schematic
# --------------------------------------------------------------------------------------
def fig_cnn_vs_vit():
    img, _ = the_image()
    fig, ax = blank_axes(figsize=(14, 6.4), xlim=(-0.3, 22), ylim=(-0.8, 10.2))
    # CNN row
    ax.text(0, 9.7, "SmallCNN: local 3×3 operations, a spatial hierarchy", fontsize=12,
            fontweight="bold")
    show_img(ax, img, 0, 6.0, 2.4)
    ax.text(1.2, 5.75, "3 × 32 × 32", ha="center", va="top", fontsize=8.5)
    x = 3.0
    for (c, hw, name) in [(64, 32, "block 1"), (128, 16, "block 2"), (256, 8, "block 3")]:
        h = 2.6 * hw / 32 + 0.4
        w = 0.35 * np.log2(c / 16)
        arrow(ax, x - 0.5, 7.2, x - 0.05, 7.2)
        for d in range(3):
            ax.add_patch(Rectangle((x + d * 0.12, 7.2 - h / 2 + d * 0.12), w, h,
                                   facecolor=C_CNN, alpha=0.25 + 0.15 * d, edgecolor="black", lw=0.6))
        ax.text(x + w / 2 + 0.12, 7.2 - h / 2 - 0.15, f"{name}\n{c} × {hw} × {hw}", ha="center",
                va="top", fontsize=8.5)
        x += w + 0.9
        if hw > 8:
            ax.text(x - 0.35, 7.95, "max\npool", ha="center", fontsize=8, color="#444444")
            x += 0.4
    arrow(ax, x - 0.4, 7.2, x + 0.1, 7.2)
    box(ax, x + 0.15, 6.8, 1.4, 0.8, "GAP", fc=C_LIGHT, fontsize=9)
    arrow(ax, x + 1.6, 7.2, x + 2.1, 7.2)
    box(ax, x + 2.15, 6.8, 1.8, 0.8, "Linear\n256 → 10", fc=C_OUTPUT, alpha=0.5, fontsize=8.5)
    ax.text(x + 5.7, 7.2, "receptive field grows\n5 → 14 → 32 px;\nresolution 32 → 16 → 8",
            va="center", fontsize=9)
    # ViT row
    ax.text(0, 4.2, "SmallViT: global attention from the first layer, a flat 8×8 token grid",
            fontsize=12, fontweight="bold")
    show_img(ax, img, 0, 0.8, 2.4, grid=8, color="white", lw=0.5)
    ax.text(1.2, 0.55, "64 patches + CLS", ha="center", va="top", fontsize=8.5)
    x = 3.0
    for k in range(4):
        arrow(ax, x - 0.5, 2.0, x - 0.05, 2.0)
        for d in range(3):
            ax.add_patch(Rectangle((x + d * 0.12, 0.9 + d * 0.12), 1.0, 2.0,
                                   facecolor=C_VIT, alpha=0.25 + 0.15 * d, edgecolor="black", lw=0.6))
        ax.text(x + 0.62, 0.75, f"block {k + 1}\n65 × 192", ha="center", va="top", fontsize=8.5)
        x += 1.9
    arrow(ax, x - 0.5, 2.0, x - 0.05, 2.0)
    box(ax, x, 1.6, 1.4, 0.8, "CLS", fc=C_VIT, alpha=0.5, fontsize=9)
    arrow(ax, x + 1.45, 2.0, x + 1.95, 2.0)
    box(ax, x + 2.0, 1.6, 1.8, 0.8, "LN, Linear\n192 → 10", fc=C_OUTPUT, alpha=0.5, fontsize=8.5)
    ax.text(x + 4.2, 2.0, "every token sees all 65 tokens\nin every block; same size\n"
            "(65 × 192) in every block", va="center", fontsize=9)
    save(fig, "03_cnn_vs_vit")


if __name__ == "__main__":
    fig_vit_pipeline()
    gif_patchify()
    fig_patch_embed_conv()
    fig_cls_pos()
    fig_param_breakdown()
    fig_tokens_vs_patch()
    fig_set_of_patches()
    fig_cnn_vs_vit()
