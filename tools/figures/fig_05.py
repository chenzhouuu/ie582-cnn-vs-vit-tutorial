"""Illustrations for Notebook 05 (inductive bias). Writes figures/05_*.png and figures/05_*.gif."""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import Circle, Rectangle

from style import (C_CNN, C_HIGHLIGHT, C_INPUT, C_KERNEL, C_LIGHT, C_OUTPUT, C_SKY, C_VIT,
                   ROOT, animation, arrow, box, plt, save, save_gif, to_hwc)

os.chdir(ROOT)
import ie582_tutorial as T  # noqa: E402

CLASSES = T.CIFAR10_CLASSES
DEV = torch.device("cpu")


def load(name: str):
    return T.load_model(name).to(DEV).eval()


def val_batch(n: int = 200):
    x, y = next(iter(T.make_eval_loader("val", batch_size=n, max_samples=n, workers=0)))
    return x, y


def translate(x: torch.Tensor, s: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    out[..., s:] = x[..., :x.shape[-1] - s]
    return out


def shuffle(x: torch.Tensor, swaps: int, grid: int, seed: int = 123, index: int = 0):
    n = grid * grid
    gen = torch.Generator().manual_seed(seed * 1_000_003 + index)
    order = torch.randperm(n, generator=gen)
    perm = torch.arange(n)
    for j in range(swaps):
        a, b = order[2 * j].item(), order[2 * j + 1].item()
        perm[a], perm[b] = b, a
    c, h, w = x.shape
    rh = h // grid
    reg = x.reshape(c, grid, rh, grid, rh).permute(1, 3, 0, 2, 4).reshape(n, c, rh, rh)
    out = reg[perm].reshape(grid, grid, c, rh, rh).permute(2, 0, 3, 1, 4).reshape(c, h, w)
    return out, perm


def draw_grid(ax, n: int, size: int = 32, color: str = "white", lw: float = 1.0) -> None:
    step = size / n
    for k in range(1, n):
        ax.axhline(k * step - 0.5, color=color, lw=lw)
        ax.axvline(k * step - 0.5, color=color, lw=lw)


# --------------------------------------------------------------------------- 5.0 spectrum
def fig_bias_spectrum() -> None:
    n = 16
    rng = np.random.default_rng(0)
    dense = rng.normal(size=(n, n))
    conv = np.full((n, n), np.nan)
    kernel = [-1.0, 0.2, 1.0]
    for i in range(n):
        for k, off in enumerate((-1, 0, 1)):
            if 0 <= i + off < n:
                conv[i, i + off] = kernel[k]
    vit, x = load("vit_p4"), val_batch(4)[0]
    with torch.no_grad():
        vit(x[[0, 3]], save_attention=True)
    att = vit.blocks[0].attn.last_attn.mean(1)[:, 1:, 1:]          # [2, 64, 64] patches only
    fig = plt.figure(figsize=(16.5, 4.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[3.3, 1.2], width_ratios=[1, 1, 1, 1, 1.75],
                          hspace=0.25, wspace=0.25)
    panels = [(dense, "MLP: every weight free\n(256 parameters)", "coolwarm"),
              (conv, "1-D convolution, k = 3:\nlocal + shared (3 parameters)", "coolwarm")]
    for k, (m, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        mm = np.ma.masked_invalid(m)
        ax.imshow(mm, cmap=cmap, vmin=-2, vmax=2)
        ax.set_facecolor("white")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("input position")
        ax.set_ylabel("output position")
        ax.set_xticks([])
        ax.set_yticks([])
    for k in range(2):
        ax = fig.add_subplot(gs[0, 2 + k])
        ax.imshow(att[k], cmap="magma", vmax=float(att[k].quantile(0.99)))
        ax.set_title(f"ViT, block 1, image {k + 1}:\nweights computed from content", fontsize=10)
        ax.set_xlabel("key patch (64)")
        ax.set_ylabel("query patch (64)")
        ax.set_xticks([])
        ax.set_yticks([])
        axi = fig.add_subplot(gs[1, 2 + k])
        axi.imshow(to_hwc(x[[0, 3][k]]))
        axi.axis("off")
    ax = fig.add_subplot(gs[:, 4])
    ax.axis("off")
    rows = [("", "SmallCNN", "SmallViT"),
            ("locality", "every layer", "inside a patch only"),
            ("weight sharing", "yes", "yes (tokens)"),
            ("hierarchy", "32→16→8", "8×8 throughout"),
            ("mixing weights", "fixed", "per image"),
            ("position", "implicit", "learned")]
    for r, row in enumerate(rows):
        for c, t in enumerate(row):
            ax.text([0.0, 0.40, 0.70][c], 0.92 - r * 0.15, t, fontsize=9,
                    weight="bold" if r == 0 or c == 0 else "normal",
                    color=[C_CNN, C_CNN, C_VIT][c] if r == 0 else "black", transform=ax.transAxes)
    ax.annotate("", (0.98, 0.0), (0.0, 0.0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="<->", color="gray"))
    ax.text(0.0, -0.08, "strong prior", transform=ax.transAxes, fontsize=9, color="gray")
    ax.text(0.98, -0.08, "weak prior", ha="right", transform=ax.transAxes, fontsize=9, color="gray")
    fig.suptitle("Who may influence whom: the inductive bias written as a weight matrix", y=1.0)
    save(fig, "05_inductive_bias_spectrum")


# --------------------------------------------------------------------------- 5.2
def fig_equivariance_square() -> None:
    cnn = load("cnn")
    x, y = val_batch(16)
    img = x[5:6]
    xs = torch.roll(img, 4, dims=-1)                      # circular: no border effect
    feats = {}
    h = cnn.features.block1.register_forward_hook(lambda m, i, o: feats.__setitem__("f", o))
    with torch.no_grad():
        lo = cnn(img).softmax(-1)[0]
        f0 = feats["f"][0]
        ls = cnn(xs).softmax(-1)[0]
        f1 = feats["f"][0]
    h.remove()
    ch = int(f0.flatten(1).std(1).argmax())
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.3), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    axes[0, 0].imshow(to_hwc(img[0]))
    axes[0, 0].set_title(r"image $\mathbf{x}$")
    axes[1, 0].imshow(to_hwc(xs[0]))
    axes[1, 0].set_title(r"shifted $T_4\mathbf{x}$ (4 px, circular)")
    vmax = float(max(f0[ch].max(), f1[ch].max()))
    axes[0, 1].imshow(f0[ch], cmap="viridis", vmax=vmax)
    axes[0, 1].set_title(r"feature map $f(\mathbf{x})$" + f"\n(block 1, channel {ch})", fontsize=10)
    axes[1, 1].imshow(f1[ch], cmap="viridis", vmax=vmax)
    err = ((f1[ch] - torch.roll(f0[ch], 4, dims=-1)).norm() / f0[ch].norm()).item()
    axes[1, 1].set_title(r"$f(T_4\mathbf{x}) \approx T_4 f(\mathbf{x})$" + f"\n(rel. error {err:.3f})",
                         fontsize=10)
    for a in axes[:, :2].flat:
        a.set_xticks([])
        a.set_yticks([])
    for r, p in enumerate([lo, ls]):
        a = axes[r, 2]
        a.bar(range(10), p, color=[C_HIGHLIGHT if k == int(y[5]) else C_CNN for k in range(10)])
        a.set_ylim(0, 1.05)
        a.set_xticks(range(10))
        a.set_xticklabels([c[:4] for c in CLASSES], rotation=60, fontsize=8)
        a.set_title("class probabilities " + (r"$h(\mathbf{x})$" if r == 0 else
                                               r"$h(T_4\mathbf{x}) \approx h(\mathbf{x})$"),
                    fontsize=10)
    fig.suptitle("Equivariance of features vs invariance of the classifier (trained SmallCNN)",
                 y=1.06)
    fig.tight_layout(h_pad=3.0)
    fig.text(0.42, 1.0, "equivariant: the map moves with the image", ha="center",
             fontsize=10, color=C_OUTPUT, weight="bold")
    fig.text(0.78, 1.0, "invariant: the prediction stays (almost)", ha="center",
             fontsize=10, color=C_INPUT, weight="bold")
    save(fig, "05_equivariance_invariance")


def fig_pool_aliasing() -> None:
    sig = np.array([0, 0, 1, 3, 1, 0, 0, 2, 4, 2, 0, 0], dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    for r, s in enumerate([0, 1]):
        z = np.roll(sig, s)
        pooled = z.reshape(-1, 2).max(1)
        ax = axes[r, 0]
        ax.bar(range(12), z, color=C_INPUT, width=0.8)
        for k in range(0, 12, 2):
            ax.add_patch(Rectangle((k - 0.45, -0.25), 1.9, 4.6, fill=False, ec="gray", ls=":"))
        ax.set_ylim(-0.3, 4.6)
        ax.set_xticks(range(12))
        ax.set_title(f"input shifted by {s} px (dotted: max-pool windows of size 2, stride 2)",
                     fontsize=10)
        ax2 = axes[r, 1]
        ax2.bar(range(6), pooled, color=C_OUTPUT, width=0.7)
        ax2.set_ylim(0, 4.6)
        ax2.set_xticks(range(6))
        ax2.set_title("max-pool output: " + " ".join(f"{int(v)}" for v in pooled), fontsize=10)
    fig.suptitle("Aliasing: a 1-px shift of the input is not a shift of the pooled output "
                 "(after Zhang, 2019, Fig. 4)", y=1.02)
    fig.tight_layout()
    save(fig, "05_pooling_aliasing")


# --------------------------------------------------------------------------- 5.3
def fig_translation_sweep() -> None:
    cnn, vit = load("cnn"), load("vit_p4")
    x, y = val_batch(64)
    shifts = list(range(0, 9))
    with torch.no_grad():
        pc = torch.stack([cnn(translate(x, s)).softmax(-1)[torch.arange(64), y] for s in shifts])
        pv = torch.stack([vit(translate(x, s)).softmax(-1)[torch.arange(64), y] for s in shifts])
    ok = (pc[0] > 0.6) & (pv[0] > 0.6)
    drop = torch.where(ok, pv[0] - pv.min(0).values, torch.tensor(-1.0))
    i = int(drop.argmax())
    curves = {"CNN": pc[:, i].numpy(), "ViT p=4": pv[:, i].numpy()}
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1, 1.6]})
    im = ax0.imshow(to_hwc(x[i]))
    ax0.set_xticks([])
    ax0.set_yticks([])
    for name, c in curves.items():
        col = C_CNN if name == "CNN" else C_VIT
        ax1.plot(shifts, c, "-", color=col, alpha=0.35, lw=1.5)
    dots = {n: ax1.plot([], [], "o-", color=C_CNN if n == "CNN" else C_VIT, ms=8, lw=2, label=n)[0]
            for n in curves}
    for s in (4, 8):
        ax1.axvline(s, color="gray", ls=":", lw=0.8)
    ax1.set(xlim=(-0.3, 8.3), ylim=(0, 1.02), xlabel="right shift (px, zero fill)",
            ylabel=f"P(true class = {CLASSES[int(y[i])]})")
    ax1.legend(loc="lower left", fontsize=9)
    ax0.set_title("shift 0 px")
    fig.tight_layout()

    def update(t):
        im.set_data(to_hwc(translate(x[i], shifts[t])))
        ax0.set_title(f"shift {shifts[t]} px")
        for n, c in curves.items():
            dots[n].set_data(shifts[:t + 1], c[:t + 1])
        return [im] + list(dots.values())

    frames = list(range(9)) + [8] * 4
    save_gif(animation.FuncAnimation(fig, update, frames=frames), "05_translation_sweep", fps=2)


# --------------------------------------------------------------------------- 5.4 / 5.6
def fig_region_vs_token() -> None:
    x, _ = val_batch(8)
    img = x[2]
    reg, _ = shuffle(img, 4, grid=4)
    tok, _ = shuffle(img, 16, grid=8)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    for ax, im, title in [(axes[0], img, "original: 8×8 ViT tokens (thin)\nand 4×4 regions (thick)"),
                          (axes[1], reg, "region shuffle (4 swaps):\nwhole 2×2 token blocks move"),
                          (axes[2], tok, "token-aligned shuffle (16 swaps):\nsingle 4×4 patches move")]:
        ax.imshow(to_hwc(im), interpolation="nearest")
        draw_grid(ax, 8, color="white", lw=0.6)
        draw_grid(ax, 4, color=C_KERNEL, lw=2.2)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = axes[3]
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0.3, 1.0), 2, 2, fc=C_LIGHT, ec=C_KERNEL, lw=2.5))
    for k in (1, 2):
        pass
    ax.plot([1.3, 1.3], [1.0, 3.0], color="black", lw=0.8)
    ax.plot([0.3, 2.3], [2.0, 2.0], color="black", lw=0.8)
    for (cx, cy), t in zip([(0.8, 2.5), (1.8, 2.5), (0.8, 1.5), (1.8, 1.5)], "abcd"):
        ax.text(cx, cy, t, ha="center", va="center", fontsize=13)
    ax.text(1.3, 3.25, "one 8×8 region", ha="center", fontsize=10, color=C_KERNEL)
    ax.text(1.3, 0.65, "= 4 tokens a b c d (p = 4),\nmoved together, order kept", ha="center",
            fontsize=9.5)
    ax.text(2.6, 2.0, "p = 8: 1 token\np = 2: 16 tokens", fontsize=9.5, va="center")
    fig.tight_layout()
    save(fig, "05_region_vs_token_shuffle")


def fig_shuffle_logits() -> None:
    names = {"CNN": "cnn", "ViT p=4": "vit_p4", "ViT p=4, no pos. emb.": "vit_p4_nopos"}
    mods = {k: load(v) for k, v in names.items()}
    x, y = val_batch(64)
    with torch.no_grad():
        ok = torch.stack([m(x).argmax(-1) == y for m in mods.values()]).all(0)
    colour = x.std(dim=1).mean(dim=(1, 2))                 # prefer colourful images
    i = int(torch.where(ok, colour, torch.tensor(-1.0)).argmax())
    imgs = [x[i]] + [shuffle(x[i], 32, grid=8, seed=s)[0] for s in range(1, 8)]
    with torch.no_grad():
        probs = {k: m(torch.stack(imgs)).softmax(-1).numpy() for k, m in mods.items()}
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6),
                             gridspec_kw={"width_ratios": [1, 1.3, 1.3, 1.3], "wspace": 0.35})
    im = axes[0].imshow(to_hwc(imgs[0]), interpolation="nearest")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    bars = {}
    for ax, (k, p) in zip(axes[1:], probs.items()):
        col = C_CNN if k == "CNN" else C_VIT
        bars[k] = ax.bar(range(10), p[0], color=[C_HIGHLIGHT if c == int(y[i]) else col
                                                  for c in range(10)])
        ax.set_ylim(0, 1.0)
        ax.set_xticks(range(10))
        ax.set_xticklabels([c[:4] for c in CLASSES], rotation=60, fontsize=8)
        ax.set_title(k, fontsize=10.5)
    axes[1].set_ylabel("class probability")

    def update(t):
        im.set_data(to_hwc(imgs[t]))
        axes[0].set_title("original" if t == 0 else f"random token permutation {t}", fontsize=10)
        for k in probs:
            for b, h in zip(bars[k], probs[k][t]):
                b.set_height(h)
        return [im]

    frames = [0, 0] + list(range(1, 8)) + [0, 0]
    save_gif(animation.FuncAnimation(fig, update, frames=frames), "05_shuffle_logits", fps=1)


def fig_pos_embed_diagram() -> None:
    x, _ = val_batch(8)
    patches = T.img_to_patches(x[2:3], 8)[0].reshape(16, 3, 8, 8)
    order = [0, 1, 2, 3]
    perm = [2, 0, 3, 1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    for ax, ordr, title in [(axes[0], order, "original order"),
                            (axes[1], perm, "patches shuffled, positions stay")]:
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 5)
        ax.axis("off")
        ax.set_title(title, fontsize=11)
        for k, src in enumerate(ordr):
            x0 = 1.9 + k * 2.5
            ax.imshow(to_hwc(patches[src]), extent=(x0, x0 + 1.6, 3.0, 4.6), interpolation="nearest")
            ax.text(x0 + 0.8, 4.75, f"patch {src}", ha="center", fontsize=9)
            ax.text(x0 + 0.8, 2.6, "+", ha="center", va="center", fontsize=16)
            box(ax, x0, 1.4, 1.6, 0.85, rf"$\mathbf{{e}}_{k}$", fc=C_SKY, fontsize=11)
            arrow(ax, x0 + 0.8, 1.35, x0 + 0.8, 0.75)
            box(ax, x0, 0.0, 1.6, 0.7, f"token {k}", fc=C_LIGHT, fontsize=9)
        ax.text(0.0, 1.82, "position\nembedding", fontsize=8.5, va="center")
        ax.text(0.0, 3.8, "patch", fontsize=8.5, va="center")
    fig.text(0.5, 0.06, "Without position embeddings the blue row is absent: the shuffled "
             "input is the same set of tokens, so the class token sees no difference.",
             ha="center", fontsize=10)
    save(fig, "05_position_embedding_diagram")


# --------------------------------------------------------------------------- 5.8
def fig_attention_distance() -> None:
    vit = load("vit_p4")
    x, _ = val_batch(32)
    d = T.mean_attention_distance(vit, x)                  # [4, 3]
    (lb, lh) = divmod(int(d.argmin()), d.shape[1])
    (gb, gh) = divmod(int(d.argmax()), d.shape[1])
    i, q = 0, 27                                           # query patch (row 3, col 3)
    with torch.no_grad():
        vit(x[i:i + 1], save_attention=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    rq, cq = divmod(q, 8)
    centre = (cq * 4 + 1.5, rq * 4 + 1.5)
    for ax, (b, h), lab in [(axes[0], (lb, lh), "most local head"),
                            (axes[1], (gb, gh), "most global head")]:
        a = vit.blocks[b].attn.last_attn[0, h, 1:, 1:][q]
        a = (a / a.sum()).reshape(8, 8)
        rc = torch.stack(torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij"), -1).float()
        dq = ((rc - torch.tensor([rq, cq]).float()).norm(dim=-1) * 4)
        dbar = float((a * dq).sum())
        ax.imshow(to_hwc(x[i]), alpha=0.55)
        ax.imshow(F.interpolate(a[None, None], size=32, mode="nearest")[0, 0], cmap="magma",
                  alpha=0.6)
        ax.add_patch(Rectangle((cq * 4 - 0.5, rq * 4 - 0.5), 4, 4, fill=False, ec=C_SKY, lw=2.5))
        ax.add_patch(Circle(centre, dbar, fill=False, ec="white", ls="--", lw=1.8))
        ax.set_title(f"{lab}: block {b + 1}, head {h}\nthis query: "
                     rf"$\bar d$ = {dbar:.1f} px (head average {float(d[b, h]):.1f})", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = axes[2]
    for h in range(d.shape[1]):
        ax.plot(np.arange(1, 5), d[:, h], "o", ms=8, label=f"head {h}")
    ax.axhline(T.uniform_attention_distance(vit), color="gray", ls="--", lw=1)
    ax.text(1, T.uniform_attention_distance(vit) + 0.3, "uniform attention", fontsize=9,
            color="gray")
    ax.axhline(4, color=C_SKY, ls=":", lw=1)
    ax.text(1, 4.3, "one patch (4 px)", fontsize=9, color=C_SKY)
    ax.set(xlabel="block", ylabel="mean attention distance (px)", xticks=range(1, 5), ylim=(0, 20),
           title="all 12 heads of the trained ViT p=4\n(32 validation images)")
    ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(r"Mean attention distance $\bar d = \sum_j A_{qj}\,\|c_q - c_j\|$: "
                 "blue square = query patch, dashed circle = its $\\bar d$", y=1.02)
    fig.tight_layout()
    save(fig, "05_attention_distance")


# --------------------------------------------------------------------------- 5.9
def fig_receptive_fields() -> None:
    x, _ = val_batch(8)
    img = x[4]
    stages = [("conv1", 3), ("conv2", 5), ("pool1", 6), ("block2", 14), ("pool2", 16),
              ("block3 conv1", 24), ("block3 conv2", 32)]
    cols = plt.cm.viridis(np.linspace(0.05, 0.95, len(stages)))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    ax = axes[0]
    ax.imshow(to_hwc(img), alpha=0.75)
    c = 15.5
    for (name, r), col in zip(stages, cols):
        half = r / 2
        ax.add_patch(Rectangle((c - half + 0.15 * (r == 32), c - half + 0.15 * (r == 32)), r - 0.3 * (r == 32), r - 0.3 * (r == 32), fill=False,
                               ec=col, lw=2.2, label=f"{name}: {r}×{r}"))
    ax.set_xlim(-0.5, 31.5)
    ax.set_ylim(31.5, -0.5)
    ax.set_title("SmallCNN: theoretical receptive field of\none centre unit grows layer by layer",
                 fontsize=10.5)
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_xticks([])
    ax.set_yticks([])
    ax = axes[1]
    ax.imshow(to_hwc(img), alpha=0.75)
    draw_grid(ax, 8, color="white", lw=0.6)
    q = (4 * 3 + 1.5, 4 * 4 + 1.5)
    for r in range(8):
        for cc in range(8):
            ax.plot([q[0], cc * 4 + 1.5], [q[1], r * 4 + 1.5], color=C_VIT, lw=0.6, alpha=0.7)
    ax.add_patch(Rectangle((4 * 3 - 0.5, 4 * 4 - 0.5), 4, 4, fill=False, ec=C_HIGHLIGHT, lw=2.5))
    ax.set_title("SmallViT: from block 1 on, every token\ncan attend to all 64 patches",
                 fontsize=10.5)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    save(fig, "05_receptive_field_growth")


# --------------------------------------------------------------------------- 5.10
def fig_spt_lsa() -> None:
    x, _ = val_batch(8)
    img = x[6]
    s = 2
    pad = F.pad(img, (s, s, s, s))
    shifts = [(0, 0), (-s, -s), (-s, s), (s, -s), (s, s)]
    copies = [img] + [pad[:, s + dy:s + dy + 32, s + dx:s + dx + 32] for _, (dy, dx) in
                      zip(range(4), shifts[1:])]
    fig = plt.figure(figsize=(15, 4.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[2.3, 1.15, 1, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Shifted Patch Tokenization (Lee et al., 2021), p = 4, shift = 2 px", fontsize=10.5)
    labels = ["original", "up-left", "up-right", "down-left", "down-right"]
    for k, (cp, lab) in enumerate(zip(copies, labels)):
        x0, y0 = 0.2 + k * 0.55, 1.8 - k * 0.32
        ax.imshow(to_hwc(cp), extent=(x0, x0 + 3.0, y0, y0 + 3.0), zorder=10 - k)
        ax.add_patch(Rectangle((x0 + 1.5, y0 + 1.5), 0.375, 0.375, fill=False, ec=C_HIGHLIGHT,
                               lw=1.5, zorder=20))
    ax.text(0.2, 5.25, "5 copies: original + 4 diagonal shifts (zero fill)", fontsize=9)
    arrow(ax, 6.0, 3.0, 6.8, 3.0)
    box(ax, 6.9, 2.35, 1.6, 1.3, "patch\n4×4×15\n= 240", fc=C_SKY, fontsize=9)
    arrow(ax, 8.55, 3.0, 9.0, 3.0)
    box(ax, 9.05, 2.5, 1.0, 1.0, "LN", fc=C_LIGHT, fontsize=10)
    arrow(ax, 10.1, 3.0, 10.5, 3.0)
    box(ax, 10.55, 2.35, 1.4, 1.3, "Linear\n→ 192", fc=C_KERNEL, fontsize=9)
    ax.text(6.9, 1.6, "each token now also sees the\npixels around its patch", fontsize=8.5,
            color=C_HIGHLIGHT)
    # LSA: real attention of trained models, block 4, head average
    base, lsa = load("vit_p4"), load("vit_p4_spt_lsa")
    xb = x[6:7]
    mats = []
    with torch.no_grad():
        for m in (base, lsa):
            m(xb, save_attention=True)
            mats.append(m.blocks[3].attn.last_attn[0].mean(0)[:17, :17])
    taus = [float(b.attn.temperature) for b in lsa.blocks]
    ax = fig.add_subplot(gs[1])
    ax.axis("off")
    ax.text(0, 0.75, "Locality Self-Attention", fontsize=10.5, weight="bold", transform=ax.transAxes)
    ax.text(0, 0.55, r"$\mathrm{softmax}\!\left(\frac{QK^\top}{\tau}\right)$, diagonal = $-\infty$",
            fontsize=11, transform=ax.transAxes)
    ax.text(0, 0.3, "learned temperature per block\n" + ", ".join(f"{t:.1f}" for t in taus)
            + f"\n(fixed ViT: √64 = 8.0)", fontsize=9, transform=ax.transAxes)
    for k, (m, t) in enumerate(zip(mats, ["SmallViT: softmax(QKᵀ/8)",
                                          "SPT+LSA: diagonal masked"])):
        a = fig.add_subplot(gs[2 + k])
        a.imshow(m, cmap="magma")
        a.set_title(t + "\n(block 4, first 17 tokens)", fontsize=9.5)
        a.set_xticks([])
        a.set_yticks([])
    save(fig, "05_spt_lsa")


def fig_patchify_vs_stem() -> None:
    x, _ = val_batch(8)
    img = x[4]
    fig = plt.figure(figsize=(14, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.45, 1], wspace=0.15)
    specs = [("patchify stem (SmallViT)", [("image 3×32×32", C_INPUT),
                                           ("Conv 4×4, stride 4\n3 → 192", C_KERNEL),
                                           ("tokens 192×8×8", C_OUTPUT)], "token sees 4×4 px,\nno overlap"),
             ("convolutional stem (Xiao et al., 2021)", [("image 3×32×32", C_INPUT),
                                                        ("Conv 3×3, s2, BN, ReLU\n3 → 48  (16×16)", C_KERNEL),
                                                        ("Conv 3×3, s2, BN, ReLU\n48 → 96  (8×8)", C_KERNEL),
                                                        ("Conv 1×1\n96 → 192", C_KERNEL),
                                                        ("tokens 192×8×8", C_OUTPUT)], "token sees 7×7 px,\nneighbours overlap")]
    for k, (title, steps, note) in enumerate(specs):
        ax = fig.add_subplot(gs[k])
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 6.3)
        ax.axis("off")
        ax.set_title(title, fontsize=11)
        n = len(steps)
        for j, (t, c) in enumerate(steps):
            y = 5.3 - j * (5.3 / max(n - 1, 1)) * (0.9 if n > 3 else 0.55)
            box(ax, 0.8, y - 0.35, 3.4, 0.8, t, fc=c, fontsize=9, alpha=0.85)
            if j:
                arrow(ax, 2.5, yprev - 0.38, 2.5, y + 0.48)
            yprev = y
        ax.text(4.4, 2.5, note, fontsize=9.5, color=C_HIGHLIGHT)
    ax = fig.add_subplot(gs[2])
    ax.imshow(to_hwc(img))
    ax.add_patch(Rectangle((16 - 0.5, 16 - 0.5), 4, 4, fill=False, ec=C_KERNEL, lw=2.5,
                           label="patchify token (4,4): 4×4"))
    ax.add_patch(Rectangle((13 - 0.5, 13 - 0.5), 7, 7, fill=False, ec=C_HIGHLIGHT, lw=2.5, ls="--",
                           label="conv-stem token (4,4): 7×7"))
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    ax.set_title("pixels that reach one token", fontsize=10.5)
    ax.set_xticks([])
    ax.set_yticks([])
    save(fig, "05_patchify_vs_conv_stem")


if __name__ == "__main__":
    fig_bias_spectrum()
    fig_equivariance_square()
    fig_pool_aliasing()
    fig_translation_sweep()
    fig_region_vs_token()
    fig_shuffle_logits()
    fig_pos_embed_diagram()
    fig_attention_distance()
    fig_receptive_fields()
    fig_spt_lsa()
    fig_patchify_vs_stem()
