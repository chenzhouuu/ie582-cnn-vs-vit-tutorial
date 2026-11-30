"""Illustrations for Notebook 04 (training). Writes figures/04_*.png and figures/04_*.gif."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from style import (C_CNN, C_HIGHLIGHT, C_INPUT, C_KERNEL, C_LIGHT, C_OUTPUT, C_SKY, C_VIT,
                   ROOT, animation, arrow, blank_axes, box, plt, save, save_gif, to_hwc)

os.chdir(ROOT)
import ie582_tutorial as T  # noqa: E402

CLASSES = T.CIFAR10_CLASSES


def summary(name: str) -> dict:
    return json.loads((ROOT / "results" / name / "summary.json").read_text())


def history(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / name / "history.csv")


# --------------------------------------------------------------------------- 4.1
def fig_softmax_ce() -> None:
    """One validation image -> logits -> softmax -> -log p(true), for both trained models."""
    torch.manual_seed(0)
    x, y = next(iter(T.make_eval_loader("val", batch_size=64, max_samples=64, workers=0)))
    models = {"CNN": T.load_model("cnn").cpu(), "ViT": T.load_model("vit_p4").cpu()}
    with torch.no_grad():
        logits = {k: m(x) for k, m in models.items()}
    # an image both models get right, with the ViT noticeably less confident
    p_c, p_v = logits["CNN"].softmax(-1), logits["ViT"].softmax(-1)
    ok = (p_c.argmax(-1) == y) & (p_v.argmax(-1) == y)
    score = torch.where(ok, p_c[torch.arange(64), y] - p_v[torch.arange(64), y], torch.tensor(-9.0))
    i = int(score.argmax())
    yi = int(y[i])

    fig = plt.figure(figsize=(13.5, 5.2))
    gs = fig.add_gridspec(2, 4, width_ratios=[0.9, 1.6, 1.6, 1.25], wspace=0.35, hspace=0.55)
    ax_img = fig.add_subplot(gs[:, 0])
    ax_img.imshow(to_hwc(x[i]), interpolation="nearest")
    ax_img.set_title(f"input (true: {CLASSES[yi]})")
    ax_img.axis("off")
    ax_curve = fig.add_subplot(gs[:, 3])
    pp = np.linspace(0.01, 1, 200)
    ax_curve.plot(pp, -np.log(pp), color="black", lw=1.5)
    ax_curve.set(xlabel=r"$\hat y_{\mathrm{true}}$ (probability of the true class)",
                 ylabel=r"loss $=-\log \hat y_{\mathrm{true}}$", ylim=(0, 4.7),
                 title="cross-entropy")
    ax_curve.axhline(math.log(10), color="gray", ls=":", lw=1)
    ax_curve.text(0.55, math.log(10) + 0.12, "uniform guess: log 10", fontsize=9, color="gray")
    for r, (name, lg) in enumerate(logits.items()):
        color = C_CNN if name == "CNN" else C_VIT
        o = lg[i].numpy()
        p = np.exp(o - o.max())
        p /= p.sum()
        ax_l = fig.add_subplot(gs[r, 1])
        ax_l.bar(range(10), o, color=[C_HIGHLIGHT if k == yi else color for k in range(10)])
        ax_l.axhline(0, color="black", lw=0.6)
        ax_l.set_title(f"{name}: logits $o_k$", fontsize=11)
        ax_p = fig.add_subplot(gs[r, 2])
        ax_p.bar(range(10), p, color=[C_HIGHLIGHT if k == yi else color for k in range(10)])
        ax_p.set_ylim(0, 1.08)
        ax_p.set_title(r"softmax $\hat y_k = e^{o_k}/\sum_j e^{o_j}$", fontsize=11)
        ax_p.text(yi, p[yi] + 0.03, f"{p[yi]:.2f}", ha="center", fontsize=9, color=C_HIGHLIGHT)
        for ax in (ax_l, ax_p):
            ax.set_xticks(range(10))
            ax.set_xticklabels([c[:4] for c in CLASSES], rotation=60, fontsize=8)
        loss = -math.log(p[yi])
        ax_curve.plot(p[yi], loss, "o", ms=9, color=color)
        ax_curve.annotate(f"{name}: {loss:.2f}", (p[yi], loss), xytext=(8, 6 + 14 * r),
                          textcoords="offset points", color=color, fontsize=10)
    fig.suptitle("From logits to loss for one validation image (trained models of this notebook)",
                 y=1.02)
    save(fig, "04_softmax_cross_entropy")


# --------------------------------------------------------------------------- 4.2
def _quadratic():
    a, b = 1.0, 25.0                              # condition number 25
    f = lambda w: 0.5 * (a * w[0] ** 2 + b * w[1] ** 2)
    g = lambda w: np.array([a * w[0], b * w[1]])
    return f, g


def optimizer_paths(steps: int = 60):
    f, g = _quadratic()
    start = np.array([-4.5, 1.6])
    paths = {}
    # SGD
    w, P = start.copy(), [start.copy()]
    for _ in range(steps):
        w = w - 0.075 * g(w)
        P.append(w.copy())
    paths["SGD (lr 0.075)"] = np.array(P)
    # momentum
    w, v, P = start.copy(), np.zeros(2), [start.copy()]
    for _ in range(steps):
        v = 0.9 * v + g(w)
        w = w - 0.012 * v
        P.append(w.copy())
    paths["SGD + momentum 0.9 (lr 0.012)"] = np.array(P)
    # Adam
    w, m, s, P = start.copy(), np.zeros(2), np.zeros(2), [start.copy()]
    for t in range(1, steps + 1):
        gr = g(w)
        m = 0.9 * m + 0.1 * gr
        s = 0.999 * s + 0.001 * gr ** 2
        mh, sh = m / (1 - 0.9 ** t), s / (1 - 0.999 ** t)
        w = w - 0.25 * mh / (np.sqrt(sh) + 1e-8)
        P.append(w.copy())
    paths["Adam (lr 0.25)"] = np.array(P)
    return f, paths


def fig_optimizer_race() -> None:
    f, paths = optimizer_paths()
    xs, ys = np.meshgrid(np.linspace(-5, 5, 200), np.linspace(-2.2, 2.2, 120))
    zz = f(np.stack([xs, ys]))
    colors = ["#777777", C_KERNEL, C_VIT]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.contour(xs, ys, zz, levels=np.geomspace(0.05, 60, 14), colors="#BBBBBB", linewidths=0.8)
    ax.plot(0, 0, "*", ms=14, color=C_OUTPUT, zorder=5)
    ax.plot(*paths["SGD (lr 0.075)"][0], "ko", ms=6)
    lines, dots = [], []
    for (name, P), c in zip(paths.items(), colors):
        lines.append(ax.plot([], [], "-", color=c, lw=1.8, label=name)[0])
        dots.append(ax.plot([], [], "o", color=c, ms=7)[0])
    ax.set(xlim=(-5, 5), ylim=(-2.2, 2.2), xlabel="$w_1$ (flat direction)",
           ylabel="$w_2$ (steep direction)")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    title = ax.set_title("")

    def update(t):
        for (name, P), ln, dt in zip(paths.items(), lines, dots):
            ln.set_data(P[:t + 1, 0], P[:t + 1, 1])
            dt.set_data([P[t, 0]], [P[t, 1]])
        title.set_text(f"ill-conditioned quadratic, step {t}")
        return lines + dots

    frames = list(range(0, 61)) + [60] * 8
    anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    save_gif(anim, "04_optimizer_race", fps=6)


def fig_adamw() -> None:
    """Effective shrinkage per step for weights with small vs large gradients."""
    lam, lr = 0.05, 1e-3
    gscales = np.array([0.01, 0.1, 1.0])
    theta = 1.0
    # Adam + L2: the decay term lambda*theta is added to the gradient and then divided by sqrt(v);
    # with |g| >> lambda*theta, sqrt(v) ~ |g| and the shrinkage is ~ lr*lambda*theta/|g|.
    shrink_l2 = lr * lam * theta / np.sqrt(gscales ** 2 + (lam * theta) ** 2)
    shrink_w = np.full_like(gscales, lr * lam * theta)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.text(0.1, 4.25, r"Adam + $L_2$ in the loss", fontsize=12, weight="bold")
    box(ax, 0.1, 3.0, 2.6, 0.85, r"$g + \lambda\theta$", fc=C_LIGHT, fontsize=12)
    arrow(ax, 2.8, 3.42, 3.6, 3.42)
    box(ax, 3.7, 3.0, 3.1, 0.85, r"$\div\ (\sqrt{\hat v}+\epsilon)$", fc=C_KERNEL, fontsize=12)
    arrow(ax, 6.9, 3.42, 7.6, 3.42)
    box(ax, 7.7, 3.0, 2.2, 0.85, r"step", fc=C_LIGHT, fontsize=12)
    ax.text(3.7, 2.55, r"the decay is also divided by $\sqrt{\hat v}$: weights with large",
            fontsize=9.5, color=C_HIGHLIGHT)
    ax.text(3.7, 2.2, "gradients are barely regularized", fontsize=9.5, color=C_HIGHLIGHT)
    ax.text(0.1, 1.55, "AdamW (decoupled)", fontsize=12, weight="bold")
    box(ax, 0.1, 0.3, 2.6, 0.85, r"$g$", fc=C_LIGHT, fontsize=12)
    arrow(ax, 2.8, 0.72, 3.6, 0.72)
    box(ax, 3.7, 0.3, 3.1, 0.85, r"$\hat m\ \div\ (\sqrt{\hat v}+\epsilon)$", fc=C_KERNEL,
        fontsize=12)
    arrow(ax, 6.9, 0.72, 7.6, 0.72)
    box(ax, 7.7, 0.3, 2.2, 0.85, r"step $+\ \eta\lambda\theta$", fc=C_OUTPUT, fontsize=11)
    ax = axes[1]
    xpos = np.arange(3)
    ax.bar(xpos - 0.18, shrink_l2 / (lr * lam), 0.36, color=C_KERNEL, label=r"Adam + $L_2$")
    ax.bar(xpos + 0.18, shrink_w / (lr * lam), 0.36, color=C_OUTPUT, label="AdamW")
    ax.set_yscale("log")
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"|g| = {g:g}" for g in gscales])
    ax.set_ylabel(r"shrinkage per step / $(\eta\lambda\theta)$")
    ax.set_title(r"weight decay felt by a weight ($\lambda=0.05$, $\theta=1$)", fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    save(fig, "04_adamw_decoupled")


# --------------------------------------------------------------------------- 4.3
def fig_warmup_cosine() -> None:
    steps_per_epoch, epochs, warm = 352, 30, 2
    t = np.arange(epochs * steps_per_epoch)
    ws = warm * steps_per_epoch
    lr = np.where(t < ws, (t + 1) / ws,
                  0.5 * (1 + np.cos(np.pi * np.clip((t - ws) / (len(t) - ws), 0, 1)))) * 1e-3
    h = history("vit_p4")
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ep = t / steps_per_epoch
    ax.axvspan(0, warm, color=C_KERNEL, alpha=0.18)
    ax.plot(ep, lr * 1e3, color=C_INPUT, lw=2)
    ax.set(xlabel="epoch", ylabel=r"learning rate ($\times 10^{-3}$)", xlim=(0, 30), ylim=(0, 1.12))
    ax.annotate("linear warm-up\n(2 epochs = 704 steps)", (1, 0.5), xytext=(2.8, 0.25),
                arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax.annotate(r"peak $\eta_{\max}=10^{-3}$", (2, 1.0), xytext=(4.5, 1.04),
                arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax.annotate(r"cosine decay to 0: $\eta_t=\frac{\eta_{\max}}{2}(1+\cos\pi\,\frac{t-t_w}{T-t_w})$",
                (16, 0.55), xytext=(13.5, 0.82), fontsize=9, arrowprops=dict(arrowstyle="->"))
    ax2 = ax.twinx()
    ax2.plot(h.epoch - 0.5, h.train_loss, "o-", ms=3, color=C_VIT, lw=1.2,
             label="ViT training loss (this notebook)")
    ax2.set_ylabel("training loss", color=C_VIT)
    ax2.spines["right"].set_visible(True)
    ax2.tick_params(axis="y", colors=C_VIT)
    ax2.legend(loc="upper right", fontsize=8, bbox_to_anchor=(1.0, 0.72))
    ax.set_title("The schedule used for every run, updated after each mini-batch")
    fig.tight_layout()
    save(fig, "04_warmup_cosine")


# --------------------------------------------------------------------------- 4.6
DIAG = {  # from the executed table in Notebook 04, section 4.6 (final models)
    "cnn": [0.9811, 0.9836, 0.9843, 0.9867, 0.9008],
    "vit_p4": [0.8020, 0.7980, 0.8208, 0.8352, 0.7972],
}
STEPS = ["A", "B", "C", "D", "E"]
STEP_KEY = ["A  online log (augmented, train mode, moving weights)",
            "B  final weights (augmented, train mode)",
            "C  eval mode (augmented)",
            "D  clean training images (eval mode)",
            "E  validation images (clean, eval mode)"]


def fig_measurement_conditions() -> None:
    fig = plt.figure(figsize=(14, 5.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1], height_ratios=[4, 1.1], wspace=0.3,
                          hspace=0.35)
    ax = fig.add_subplot(gs[:, 0])
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 7)
    ax.axis("off")
    rows = [("online training accuracy (logged)", ["augmented\nimage", "train mode\n(dropout on,\nbatch-stat BN)",
                                                 r"weights $\theta_t$" + "\nchange during\nthe epoch"], "#FBE7C6", C_KERNEL),
            ("validation accuracy", ["clean\nimage", "eval mode\n(no dropout,\nrunning BN)",
                                     "final weights\nof the epoch"], C_LIGHT, C_OUTPUT)]
    for r, (title, steps, fc, col) in enumerate(rows):
        y = 4.9 - r * 4.0
        ax.text(0.05, y + 1.5, title, fontsize=11.5, weight="bold", color=col)
        for k, st in enumerate(steps):
            box(ax, 0.05 + k * 3.6, y, 2.9, 1.25, st, fc=fc, fontsize=9)
            if k < 2:
                arrow(ax, 2.98 + k * 3.6, y + 0.62, 3.62 + k * 3.6, y + 0.62)
    for k in range(3):
        ax.annotate("", (1.5 + k * 3.6, 2.85), (1.5 + k * 3.6, 4.85),
                    arrowprops=dict(arrowstyle="<->", color=C_HIGHLIGHT, lw=1.3))
        ax.text(1.65 + k * 3.6, 3.3, f"({k + 1})", fontsize=11, color=C_HIGHLIGHT, weight="bold")
    ax.text(5.3, 3.95, "three differences, each moves the number", ha="center", fontsize=9,
            color=C_HIGHLIGHT, bbox=dict(fc="white", ec="none"))
    for j, (name, vals) in enumerate(DIAG.items()):
        a = fig.add_subplot(gs[0, j + 1])
        col = C_CNN if name == "cnn" else C_VIT
        cols = [C_KERNEL, C_KERNEL, C_SKY, C_SKY, C_OUTPUT]
        a.bar(range(5), np.array(vals) * 100, color=cols, edgecolor=col, width=0.7)
        for k, v in enumerate(vals):
            a.text(k, v * 100 + 0.3, f"{100 * v:.1f}", ha="center", fontsize=9)
        top = max(vals) * 100
        a.set_ylim(min(vals) * 100 - 4, top + 4)
        a.set_xticks(range(5))
        a.set_xticklabels(STEPS)
        a.set_ylabel("accuracy (%)")
        a.set_title(f"{'CNN' if name == 'cnn' else 'ViT p=4'}: one change at a time", fontsize=11)
        gap = (vals[3] - vals[4]) * 100
        yb = top + 2.0
        a.plot([3, 3, 4, 4], [vals[3] * 100 + 1.1, yb, yb, vals[4] * 100 + 1.1], color=C_HIGHLIGHT, lw=1.2)
        a.text(3.5, yb + 0.3, f"generalization gap {gap:.1f}", ha="center", fontsize=8.5,
               color=C_HIGHLIGHT)
    key = fig.add_subplot(gs[1, 1:])
    key.axis("off")
    for k, t in enumerate(STEP_KEY):
        key.text(0.0 if k < 3 else 0.64, 0.85 - 0.33 * (k % 3), t, fontsize=9, transform=key.transAxes)
    save(fig, "04_measurement_conditions")


# --------------------------------------------------------------------------- 4.7
def fig_fitting_regimes() -> None:
    runs = [("cnn", "CNN, augmented:\nfits well, val. loss flat at the end"),
            ("vit_p4", "ViT, augmented:\nunderfits (train loss stays high)"),
            ("cnn_noaug", "CNN, no augmentation:\noverfits (val. loss turns up)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
    for ax, (name, title) in zip(axes, runs):
        h = history(name)
        ax.plot(h.epoch, h.train_loss, color=C_KERNEL, lw=2, label="training loss (online)")
        ax.plot(h.epoch, h.val_loss, color=C_OUTPUT, lw=2, label="validation loss")
        best = int(h.val_loss.idxmin())
        ax.axvline(h.epoch[best], color="gray", ls=":", lw=1)
        ax.plot(h.epoch[best], h.val_loss[best], "o", color=C_HIGHLIGHT)
        ax.fill_between(h.epoch, h.train_loss, h.val_loss, where=h.val_loss > h.train_loss,
                        color=C_HIGHLIGHT, alpha=0.08)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("epoch")
        ax.set_ylim(0, 2.0)
    axes[0].set_ylabel("cross-entropy")
    axes[0].legend(fontsize=8)
    fig.suptitle("Three regimes in real runs of this notebook (dot: lowest validation loss)",
                 y=1.03)
    fig.tight_layout()
    save(fig, "04_fitting_regimes")


# --------------------------------------------------------------------------- 4.8
def _two_images():
    ds = T.load_cifar10(True)
    want = {"dog": None, "airplane": None}
    for i in range(200):
        img, lab = ds[i]
        nm = CLASSES[lab]
        if nm in want and want[nm] is None:
            want[nm] = img
    return want["dog"], want["airplane"]


def _label_bar(ax, weights: dict) -> None:
    left = 0.0
    cols = {"dog": C_KERNEL, "airplane": C_INPUT}
    for nm, w in weights.items():
        if w <= 0:
            continue
        ax.barh(0, w, left=left, color=cols[nm], edgecolor="white")
        ax.text(left + w / 2, 0, f"{nm}\n{w:.2f}" if w > 0.18 else f"{w:.2f}", ha="center",
                va="center", fontsize=8, color="white", weight="bold")
        left += w
    ax.set_xlim(0, 1)
    ax.axis("off")


def fig_mixup_cutmix() -> None:
    a, b = _two_images()
    lam = 0.7
    mix = lam * a + (1 - lam) * b
    cut = a.clone()
    side = int(round(32 * math.sqrt(0.3)))               # box with 30% of the area
    y0, x0 = 4, 14
    cut[:, y0:y0 + side, x0:x0 + side] = b[:, y0:y0 + side, x0:x0 + side]
    lam_c = 1 - side * side / 1024
    cols = [(a, "image A (dog)", {"dog": 1.0}), (b, "image B (airplane)", {"airplane": 1.0}),
            (mix, rf"Mixup, $\lambda={lam}$", {"dog": lam, "airplane": 1 - lam}),
            (cut, f"CutMix, box = {1 - lam_c:.0%} of area", {"dog": lam_c, "airplane": 1 - lam_c})]
    fig = plt.figure(figsize=(11.5, 3.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[4, 0.7], hspace=0.08, wspace=0.15)
    for k, (img, title, w) in enumerate(cols):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(to_hwc(img), interpolation="nearest")
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")
        if k == 3:
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), side, side, fill=False,
                                   edgecolor=C_HIGHLIGHT, lw=2))
        _label_bar(fig.add_subplot(gs[1, k]), w)
    fig.text(0.5, 0.02, "training target (soft label) under each image", ha="center", fontsize=9.5)
    save(fig, "04_mixup_cutmix")


if __name__ == "__main__":
    fig_softmax_ce()
    fig_optimizer_race()
    fig_adamw()
    fig_warmup_cosine()
    fig_measurement_conditions()
    fig_fitting_regimes()
    fig_mixup_cutmix()
