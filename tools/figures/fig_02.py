"""Illustrations for Notebook 02 (attention and the Transformer block).

Writes figures/02_*.png and figures/02_*.gif. Run from the repository root:
    python tools/figures/make_all.py 02
"""
from __future__ import annotations

import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle, Circle

from style import (C_CNN, C_HIGHLIGHT, C_INPUT, C_KERNEL, C_LIGHT, C_OUTPUT, C_SKY, C_VIT,
                   arrow, blank_axes, box, save, save_gif)

HEAD_COLORS = [C_SKY, C_KERNEL, C_VIT]


def mat(ax, x, y, w, h, fc, label="", sub="", hl_row=None, hl_col=None, hl_color=C_HIGHLIGHT,
        fontsize=10, alpha=0.35):
    """A matrix drawn as a rectangle with lower-left (x, y); optional highlighted row/column."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor="black", lw=1.1, alpha=alpha))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor="black", lw=1.1))
    if hl_row is not None:   # thin band at the top = row 0 (CLS)
        ax.add_patch(Rectangle((x, y + h - hl_row), w, hl_row, facecolor=hl_color,
                               edgecolor="none", alpha=0.9))
    if hl_col is not None:
        ax.add_patch(Rectangle((x, y), hl_col, h, facecolor=hl_color, edgecolor="none", alpha=0.9))
    if label:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fontsize,
                fontweight="bold")
    if sub:
        ax.text(x + w / 2, y - 0.18, sub, ha="center", va="top", fontsize=fontsize - 1)


# --------------------------------------------------------------------------------------
# 2.1 Hard vs soft dictionary lookup
# --------------------------------------------------------------------------------------
def fig_dict_lookup():
    fig, ax = blank_axes(figsize=(12, 4.6), xlim=(0, 16.5), ylim=(-0.6, 5.6))
    # Hard lookup ------------------------------------------------------------------
    ax.text(3.6, 5.3, "Hard lookup (Python dict)", ha="center", fontsize=13, fontweight="bold")
    keys = ["dog", "cat", "ship", "frog"]
    vals = [[0.9, 0.2, 0.1], [0.3, 0.8, 0.4], [0.1, 0.3, 0.9], [0.5, 0.9, 0.1]]
    box(ax, 0.1, 2.3, 1.4, 0.7, "query\n'cat'", fc="#FCE3D2", fontsize=10)
    for i, (k, v) in enumerate(zip(keys, vals)):
        y = 4.2 - i * 1.0
        hit = k == "cat"
        box(ax, 2.2, y, 1.3, 0.7, f"key '{k}'", fc=C_HIGHLIGHT if hit else C_LIGHT,
            fontsize=9, alpha=0.8 if hit else 1)
        ax.text(3.95, y + 0.35, "1" if hit else "0", ha="center", va="center", fontsize=11,
                color=C_HIGHLIGHT if hit else "gray", fontweight="bold")
        for j, c in enumerate(v):
            ax.add_patch(Rectangle((4.4 + j * 0.35, y + 0.05), 0.35, 0.6,
                                   facecolor=plt.cm.Greens(c), edgecolor="black", lw=0.6))
    ax.text(3.95, 4.95, "weight", ha="center", fontsize=9)
    ax.text(4.92, 4.95, "value", ha="center", fontsize=9)
    arrow(ax, 1.5, 2.65, 2.15, 3.55, color=C_HIGHLIGHT)
    ax.text(3.6, -0.35, "exactly one key matches: weights are one-hot,\noutput = that key's value",
            ha="center", fontsize=9.5)
    # Soft lookup ------------------------------------------------------------------
    x0 = 8.2
    ax.text(x0 + 4.0, 5.3, "Soft lookup (attention)", ha="center", fontsize=13, fontweight="bold")
    q = np.array([0.6, 0.4])
    kv = np.array([[0.9, 0.1], [0.5, 0.5], [0.1, 0.9], [0.7, 0.3]])
    scores = kv @ q * 6
    w = np.exp(scores - scores.max())
    w /= w.sum()
    box(ax, x0 - 0.1, 2.3, 1.3, 0.7, "query q", fc="#FCE3D2", fontsize=10)
    out = np.zeros(3)
    for i, (wi, v) in enumerate(zip(w, vals)):
        y = 4.2 - i * 1.0
        box(ax, x0 + 1.9, y, 1.1, 0.7, f"key k$_{i + 1}$", fc=C_LIGHT, fontsize=9)
        arrow(ax, x0 + 1.2, 2.65, x0 + 1.85, y + 0.35, color=C_HIGHLIGHT, lw=0.5 + 3 * wi)
        ax.add_patch(Rectangle((x0 + 3.3, y + 0.05), 1.3 * wi / w.max(), 0.6,
                               facecolor=C_HIGHLIGHT, alpha=0.75))
        ax.text(x0 + 3.3 + 1.3 * wi / w.max() + 0.08, y + 0.35, f"{wi:.2f}", va="center",
                fontsize=9)
        for j, c in enumerate(v):
            ax.add_patch(Rectangle((x0 + 5.25 + j * 0.35, y + 0.05), 0.35, 0.6,
                                   facecolor=plt.cm.Greens(c), edgecolor="black", lw=0.6))
        out += wi * np.array(v)
    ax.text(x0 + 3.75, 4.95, "weight α = softmax(q·k)", ha="center", fontsize=9)
    ax.text(x0 + 5.95, 4.95, "value", ha="center", fontsize=9)
    # output
    for j, c in enumerate(out):
        ax.add_patch(Rectangle((x0 + 7.0 + j * 0.35, 1.25), 0.35, 0.6,
                               facecolor=plt.cm.Greens(c), edgecolor="black", lw=0.9))
    ax.text(x0 + 7.52, 2.05, "output", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(x0 + 7.52, 0.95, "Σ α$_i$ v$_i$", ha="center", va="top", fontsize=10)
    arrow(ax, x0 + 6.4, 2.6, x0 + 6.95, 1.95)
    ax.text(x0 + 4.0, -0.35, "every key matches a little: weights are positive and sum to 1,\n"
            "output = weighted average of all values", ha="center", fontsize=9.5)
    save(fig, "02_dict_lookup")


# --------------------------------------------------------------------------------------
# 2.1 GIF: Nadaraya-Watson query sweeping across the input
# --------------------------------------------------------------------------------------
def gif_nadaraya_watson():
    rng = np.random.default_rng(0)
    x_tr = np.sort(rng.uniform(0, 5, 40))
    f = lambda x: 2 * np.sin(x) + x ** 0.8
    y_tr = f(x_tr) + rng.normal(0, 0.5, 40)
    h = 0.3
    queries = np.linspace(0.05, 4.95, 30)
    est = []
    for qx in queries:
        w = np.exp(-0.5 * ((qx - x_tr) / h) ** 2)
        est.append((w / w.sum()) @ y_tr)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 4.6), height_ratios=[2, 1], sharex=True)
    xs = np.linspace(0, 5, 200)
    a1.plot(xs, f(xs), "k--", lw=1, label="true f")
    pts = a1.scatter(x_tr, y_tr, s=12, color=C_KERNEL, label="keys / values (data)")
    line, = a1.plot([], [], color=C_INPUT, lw=2, label="attention estimate")
    qline = a1.axvline(0, color=C_HIGHLIGHT, lw=1.5)
    qdot, = a1.plot([], [], "o", color=C_HIGHLIGHT, ms=8)
    a1.legend(fontsize=7.5, loc="lower left")
    a1.set_ylabel("y")
    a1.set_title("Nadaraya–Watson = attention with a fixed Gaussian score (h = 0.3)", fontsize=10)
    bars = a2.bar(x_tr, np.zeros_like(x_tr), width=0.08, color=C_HIGHLIGHT)
    a2.set_ylim(0, 0.45)
    a2.set_ylabel("weight α")
    a2.set_xlabel("x (query position in red)")
    fig.tight_layout()

    def update(k):
        qx = queries[k]
        w = np.exp(-0.5 * ((qx - x_tr) / h) ** 2)
        w /= w.sum()
        for b, wi in zip(bars, w):
            b.set_height(wi)
        pts.set_sizes(10 + 400 * w)
        qline.set_xdata([qx, qx])
        line.set_data(queries[:k + 1], est[:k + 1])
        qdot.set_data([qx], [est[k]])
        return bars

    anim = animation.FuncAnimation(fig, update, frames=len(queries))
    save_gif(anim, "02_nadaraya_watson", fps=5)


# --------------------------------------------------------------------------------------
# 2.2 Scaled dot-product attention with our shapes
# --------------------------------------------------------------------------------------
def fig_sdpa_shapes():
    s = 1.0 / 64          # 1 unit per 64 rows/columns, so shapes are to scale
    T, D, Dh = 65, 192, 64
    fig, ax = blank_axes(figsize=(13, 5.6), xlim=(-0.3, 16.6), ylim=(-1.4, 5.7))
    # X
    mat(ax, 0, 1.6, D * s, T * s, C_INPUT, "X", "tokens × width\n65 × 192", hl_row=1 * s * 6)
    # three projections
    ys = {"Q": 3.6, "K": 1.6, "V": -0.4}
    for name, y in ys.items():
        arrow(ax, D * s + 0.1, 1.6 + T * s / 2, 4.0, y + T * s / 2)
        ax.text(4.12, y + T * s + 0.08, f"X·W$_{name}$  (W: 192×64)", fontsize=8.5,
                ha="left", va="bottom", color="#9a6a00")
        mat(ax, 4.1, y, Dh * s, T * s, C_INPUT if name != "V" else C_OUTPUT, name,
            f"65 × 64", hl_row=6 * s if name == "Q" else None)
    # Q K^T
    mat(ax, 6.6, 2.55, T * s, T * s, C_KERNEL, "QKᵀ", "scores 65 × 65", hl_row=6 * s)
    arrow(ax, 5.15, 4.1, 6.55, 3.3)
    arrow(ax, 5.15, 2.1, 6.55, 2.9)
    box(ax, 8.15, 2.75, 1.25, 0.65, "÷ √64", fc="white", fontsize=10)
    arrow(ax, 7.7, 3.07, 8.12, 3.07)
    box(ax, 9.75, 2.75, 1.5, 0.65, "softmax\nper row", fc="white", fontsize=9.5)
    arrow(ax, 9.42, 3.07, 9.72, 3.07)
    mat(ax, 11.6, 2.55, T * s, T * s, C_HIGHLIGHT, "A", "attention 65 × 65\n(rows sum to 1)",
        hl_row=6 * s, alpha=0.2)
    arrow(ax, 11.27, 3.07, 11.57, 3.07)
    # A V
    mat(ax, 14.2, 1.15, Dh * s, T * s, C_OUTPUT, "AV", "output 65 × 64", hl_row=6 * s)
    arrow(ax, 12.7, 2.9, 14.15, 1.95)
    arrow(ax, 5.15, 0.1, 14.15, 1.4)
    ax.text(9.6, 0.3, "V (values)", fontsize=9, color=C_OUTPUT, ha="center")
    # legend for the CLS row
    ax.add_patch(Rectangle((0, -1.25), 0.35, 0.2, facecolor=C_HIGHLIGHT))
    ax.text(0.45, -1.15, "row of the class token (CLS): its query, its 65 scores, its weights, "
            "its output", va="center", fontsize=9.5)
    ax.text(8.3, 5.45, "One attention head of the SmallViT (p = 4), drawn to scale",
            ha="center", fontsize=12, fontweight="bold")
    save(fig, "02_sdpa_shapes")


# --------------------------------------------------------------------------------------
# 2.3 Permutation equivariance
# --------------------------------------------------------------------------------------
def fig_permutation():
    cols = [C_INPUT, C_KERNEL, C_OUTPUT, C_VIT, C_SKY]
    fig, ax = blank_axes(figsize=(11, 4.2), xlim=(0, 15), ylim=(-0.5, 5.6))

    def column(x, order, prefix, y_top=4.6):
        for r, i in enumerate(order):
            y = y_top - r * 0.9
            ax.add_patch(Rectangle((x, y), 0.9, 0.7, facecolor=cols[i], alpha=0.75,
                                   edgecolor="black"))
            ax.text(x + 0.45, y + 0.35, f"{prefix}$_{i + 1}$", ha="center", va="center",
                    fontsize=11, color="white", fontweight="bold")

    for x0, order, title in [(0.3, [0, 1, 2, 3, 4], "original order"),
                             (8.0, [2, 0, 4, 1, 3], "tokens permuted (P)")]:
        ax.text(x0 + 3.0, 5.45, title, ha="center", fontsize=12, fontweight="bold")
        column(x0, order, "x")
        box(ax, x0 + 2.1, 1.7, 1.9, 1.6, "self-\nattention\n(+ MLP, LN)", fc=C_LIGHT, fontsize=10)
        arrow(ax, x0 + 1.0, 2.5, x0 + 2.05, 2.5)
        arrow(ax, x0 + 4.05, 2.5, x0 + 5.05, 2.5)
        column(x0 + 5.1, order, "y")
    ax.text(7.5, -0.3, "SA(P X) = P SA(X): reorder the inputs and the outputs are reordered the "
            "same way.\nEach output y$_i$ depends on its own token and on the set of all "
            "tokens, not on their order.", ha="center", fontsize=10)
    save(fig, "02_permutation")


# --------------------------------------------------------------------------------------
# 2.4 Multi-head attention as slices of one projection
# --------------------------------------------------------------------------------------
def fig_multihead():
    s = 1.0 / 64
    T = 65
    fig, ax = blank_axes(figsize=(13, 4.2), xlim=(-0.3, 16.3), ylim=(-0.5, 4.6))
    # fused Q (65 x 192) sliced in three
    for h in range(3):
        mat(ax, h * 1.0, 1.4, 1.0, T * s, HEAD_COLORS[h], f"Q$_{h + 1}$", alpha=0.55)
    ax.text(1.5, 1.05, "Q = X W$_Q$: 65 × 192\n= 3 slices of 64", ha="center", va="top",
            fontsize=9)
    ax.text(1.5, 2.75, "(same for K and V)", ha="center", fontsize=8.5, style="italic")
    # three heads
    for h in range(3):
        y = 3.2 - h * 1.4
        arrow(ax, 3.1, 1.9, 4.3, y + 0.5, color=HEAD_COLORS[h])
        mat(ax, 4.4, y, T * s, T * s, HEAD_COLORS[h], f"A$_{h + 1}$", alpha=0.55)
        ax.text(5.55, y + 0.5, f"head {h + 1}: softmax(Q$_{h + 1}$K$_{h + 1}$ᵀ/√64)",
                va="center", fontsize=9)
        mat(ax, 9.6, y, 1.0, T * s, HEAD_COLORS[h], f"A$_{h + 1}$V$_{h + 1}$", alpha=0.55,
            fontsize=8.5)
        arrow(ax, 9.0, y + 0.5, 9.55, y + 0.5, color=HEAD_COLORS[h])
        arrow(ax, 10.65, y + 0.5, 11.55, 1.9, color=HEAD_COLORS[h])
    ax.text(10.1, 0.12, "65 × 64 each", ha="center", fontsize=9)
    # concat
    for h in range(3):
        mat(ax, 11.6 + h * 1.0, 1.4, 1.0, T * s, HEAD_COLORS[h], alpha=0.55)
    ax.text(13.1, 1.05, "concatenate: 65 × 192", ha="center", va="top", fontsize=9)
    arrow(ax, 14.65, 1.9, 15.1, 1.9)
    box(ax, 15.15, 1.55, 0.95, 0.7, "W$_O$\n192²", fc=C_KERNEL, fontsize=9, alpha=0.6)
    ax.text(8.0, 4.4, "Multi-head attention in the SmallViT: 3 heads × 64 dimensions = 192",
            ha="center", fontsize=12, fontweight="bold")
    save(fig, "02_multihead")


# --------------------------------------------------------------------------------------
# 2.5 Connectivity: convolution vs RNN vs self-attention over the 8x8 patch grid
# --------------------------------------------------------------------------------------
def fig_connectivity():
    g = 8
    n = g * g
    idx = np.arange(n)
    r, c = idx // g, idx % g
    conv = (np.abs(r[:, None] - r[None]) <= 1) & (np.abs(c[:, None] - c[None]) <= 1)
    rnn = (idx[:, None] == idx[None]) | (idx[:, None] - 1 == idx[None])
    sa = np.ones((n, n), bool)
    q = 3 * g + 4          # query patch (row 3, col 4)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4), height_ratios=[1, 1])
    specs = [("3×3 convolution", conv, "local: 9 neighbours\npatches 7 apart need 7 layers"),
             ("RNN (raster order)", rnn, "chain: previous token only\npath length up to 63 steps"),
             ("self-attention", sa, "all-to-all: 64 tokens\nany two tokens: 1 layer")]
    for j, (title, m, note) in enumerate(specs):
        ax = axes[0, j]
        ax.imshow(m, cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest")
        ax.axhline(q, color=C_HIGHLIGHT, lw=1)
        ax.set_title(f"{title}\nwho talks to whom (64 × 64)", fontsize=11)
        ax.set_xlabel("input token", fontsize=9)
        ax.set_ylabel("output token", fontsize=9)
        ax.set_xticks([0, 63])
        ax.set_yticks([0, 63])
        ax2 = axes[1, j]
        grid = m[q].reshape(g, g).astype(float)
        grid[q // g, q % g] = 2
        ax2.imshow(grid, cmap=plt.matplotlib.colors.ListedColormap(["white", "#9ecae1", C_HIGHLIGHT]),
                   vmin=0, vmax=2)
        for k in range(g + 1):
            ax2.axhline(k - 0.5, color="gray", lw=0.6)
            ax2.axvline(k - 0.5, color="gray", lw=0.6)
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_title("one layer, on the 8×8 patch grid", fontsize=10)
        ax2.set_xlabel(note, fontsize=10)
    fig.suptitle("Which tokens can exchange information in one layer? (red: the query patch; "
                 "red line above: its row)", fontsize=11)
    fig.tight_layout()
    save(fig, "02_connectivity")


# --------------------------------------------------------------------------------------
# 2.6 Sinusoidal encoding, read off at two positions (Bishop-style)
# --------------------------------------------------------------------------------------
def fig_sinusoid_lines():
    d = 128
    pos = np.arange(64)
    dims = [0, 1, 20, 21, 60, 61]
    freq = lambda j: 10000 ** (-(j - j % 2) / d)
    enc = lambda p, j: np.sin(p * freq(j)) if j % 2 == 0 else np.cos(p * freq(j))
    p1, p2 = 10, 40
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=[2.4, 1])
    for k, j in enumerate(dims):
        off = -k * 2.4
        dense = np.linspace(0, 63, 1200)
        a.plot(dense, enc(dense, j) + off, color=C_INPUT, lw=1.4)
        a.text(-1.5, enc(0, j) + off, f"dim {j}", ha="right", va="center", fontsize=9.5)
        for p, col in [(p1, C_HIGHLIGHT), (p2, C_OUTPUT)]:
            a.plot([p], [enc(p, j) + off], "o", color=col, ms=7)
    for p, col in [(p1, C_HIGHLIGHT), (p2, C_OUTPUT)]:
        a.axvline(p, color=col, lw=1.2, ls="--")
        a.text(p, 1.7, f"position {p}", color=col, ha="center", fontsize=10)
    a.set_xlim(-12, 64)
    a.set_ylim(-(len(dims) - 1) * 2.4 - 1.4, 2.3)
    a.set_yticks([])
    a.set_xlabel("position i")
    a.spines["left"].set_visible(False)
    a.set_title("each dimension is a sinusoid; low dimensions oscillate fast, high ones slowly",
                fontsize=10.5)
    # the full vectors
    full = np.stack([[enc(p, j) for j in range(d)] for p in (p1, p2)])
    b.imshow(full.T, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
    b.set_xticks([0, 1], [f"p$_{{{p1}}}$", f"p$_{{{p2}}}$"])
    for t, col in zip(b.get_xticklabels(), [C_HIGHLIGHT, C_OUTPUT]):
        t.set_color(col)
    b.set_ylabel("dimension (0 … 127)")
    b.set_title("the two encoding vectors\n(read off the dots, all 128 dims)", fontsize=10.5)
    fig.tight_layout()
    save(fig, "02_sinusoid_readout")


# --------------------------------------------------------------------------------------
# 2.7 LayerNorm vs BatchNorm: which numbers share statistics
# --------------------------------------------------------------------------------------
def fig_layernorm():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    rows, cols, batch = 7, 12, 3
    for ax, kind in zip(axes, ["LayerNorm (Transformer)", "BatchNorm (CNN, per channel)"]):
        ax.set_xlim(-0.5, cols + 2.6)
        ax.set_ylim(-1.6, rows + 2.4)
        ax.set_aspect("equal")
        ax.axis("off")
        for bi in reversed(range(batch)):
            dx, dy = bi * 0.9, bi * 0.9
            for r in range(rows):
                for c in range(cols):
                    sel = (kind.startswith("Layer") and bi == 0 and r == 2) or \
                          (kind.startswith("Batch") and c == 4)
                    ax.add_patch(Rectangle((c + dx, rows - 1 - r + dy), 1, 1,
                                           facecolor=C_HIGHLIGHT if sel else
                                           ("white" if bi == 0 else C_LIGHT),
                                           edgecolor="gray", lw=0.5, alpha=0.85 if sel else 1))
        ax.text(cols / 2, -0.55, "features / channels  →", ha="center", fontsize=9.5)
        ax.text(-0.35, rows / 2, "tokens / positions  →", rotation=90, ha="right", va="center",
                fontsize=9.5)
        ax.text(cols + 1.9, rows + 1.9, "batch", fontsize=9.5, rotation=45)
        ax.set_title(kind, fontsize=12, fontweight="bold")
    axes[0].text(cols / 2, -1.4, "one μ, σ per token, over its 192 features\nsame in train "
                 "and eval mode, no batch dependence", ha="center", va="center", fontsize=9.5)
    axes[1].text(cols / 2, -1.4, "one μ, σ per channel, over batch × positions\nbatch "
                 "statistics in train mode, running averages in eval", ha="center", va="center",
                 fontsize=9.5)
    fig.tight_layout()
    save(fig, "02_layernorm_vs_batchnorm")


# --------------------------------------------------------------------------------------
# 2.8 Pre-LN vs Post-LN with the residual stream
# --------------------------------------------------------------------------------------
def fig_pre_post_ln():
    fig, ax = blank_axes(figsize=(11, 7.2), xlim=(0, 14), ylim=(-0.9, 9.2))

    def stream(x):
        ax.plot([x, x], [0.2, 8.6], color="#999999", lw=8, solid_capstyle="butt", zorder=0)
        ax.text(x, 0.0, "x (input tokens)", ha="center", va="top", fontsize=10)
        arrow(ax, x, 8.4, x, 8.9, lw=2.5, color="#777777")

    def plus(x, y):
        ax.add_patch(Circle((x, y), 0.22, facecolor="white", edgecolor="black", zorder=3))
        ax.text(x, y, "+", ha="center", va="center", fontsize=13, zorder=4)

    # Pre-LN ----------------------------------------------------------------------
    xs = 3.0
    stream(xs)
    ax.text(xs + 0.4, 9.1, "Pre-LN (ViT, our SmallViT)", ha="center", fontsize=13,
            fontweight="bold")
    for y0, name, det, col in [(1.0, "MSA", "3 heads × 64", C_SKY),
                               (4.6, "MLP", "192 → 384 → 192, GELU", C_KERNEL)]:
        ax.plot([xs, xs + 1.6, xs + 1.6], [y0, y0, y0 + 0.4], color="black", lw=1.1)
        box(ax, xs + 1.0, y0 + 0.45, 1.2, 0.55, "LN", fc="white", fontsize=10)
        box(ax, xs + 0.8, y0 + 1.25, 1.6, 0.8, f"{name}", fc=col, fontsize=11, alpha=0.6)
        ax.text(xs + 2.55, y0 + 1.65, det, va="center", fontsize=9)
        ax.plot([xs + 1.6, xs + 1.6, xs + 0.22], [y0 + 2.05, y0 + 2.6, y0 + 2.6], color="black",
                lw=1.1)
        plus(xs, y0 + 2.6)
    ax.text(xs, -0.75, "the stream is never normalized:\nan identity path from input to output",
            ha="center", fontsize=9.5, color="#333333")
    # Post-LN ---------------------------------------------------------------------
    xp = 10.0
    stream(xp)
    ax.text(xp + 0.4, 9.1, "Post-LN (original Transformer)", ha="center", fontsize=13,
            fontweight="bold")
    for y0, name, col in [(1.0, "MSA", C_SKY), (4.6, "MLP", C_KERNEL)]:
        ax.plot([xp, xp + 1.6, xp + 1.6], [y0, y0, y0 + 0.4], color="black", lw=1.1)
        box(ax, xp + 0.8, y0 + 0.45, 1.6, 0.8, name, fc=col, fontsize=11, alpha=0.6)
        ax.plot([xp + 1.6, xp + 1.6, xp + 0.22], [y0 + 1.25, y0 + 1.8, y0 + 1.8], color="black",
                lw=1.1)
        plus(xp, y0 + 1.8)
        box(ax, xp - 0.6, y0 + 2.3, 1.2, 0.55, "", fc="white", zorder=5)
        ax.text(xp, y0 + 2.58, "LN", ha="center", va="center", fontsize=10, zorder=7)
        ax.add_patch(Circle((xp, y0 + 2.58), 0.75, facecolor="none", edgecolor=C_HIGHLIGHT,
                            lw=2, zorder=6))
    ax.text(xp, -0.75, "LN sits on the stream itself (red):\nevery block re-normalizes the "
            "residual path", ha="center", fontsize=9.5, color=C_HIGHLIGHT)
    ax.text(7.0, 4.6, "× 4 blocks\n297,024\nparameters\nper block", ha="center", va="center",
            fontsize=10, color="#333333")
    save(fig, "02_pre_vs_post_ln")


if __name__ == "__main__":
    fig_dict_lookup()
    gif_nadaraya_watson()
    fig_sdpa_shapes()
    fig_permutation()
    fig_multihead()
    fig_connectivity()
    fig_sinusoid_lines()
    fig_layernorm()
    fig_pre_post_ln()
