"""Illustrations for Notebook 07 (errors, calibration, robustness). Uses the trained baselines.

Writes figures/07_*.png and figures/07_*.gif. Run from the repository root:
    python tools/figures/make_all.py 07
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import animation
from matplotlib.patches import Circle, Rectangle

from style import (C_CNN, C_HIGHLIGHT, C_INPUT, C_KERNEL, C_LIGHT, C_OUTPUT, C_VIT, arrow,
                   blank_axes, box, plt, save, save_gif, to_hwc)
import ie582_tutorial as T

torch.manual_seed(0)
DEV = T.get_device()
CNN, VIT = T.load_model("cnn"), T.load_model("vit_p4")
X_TEST, Y_TEST = T.load_split_tensors("test")
X_VAL, Y_VAL = T.load_split_tensors("val")
LOG_TEST = {"cnn": T.predict_tensor(CNN, X_TEST), "vit": T.predict_tensor(VIT, X_TEST)}
LOG_VAL = {"cnn": T.predict_tensor(CNN, X_VAL), "vit": T.predict_tensor(VIT, X_VAL)}
CLS = T.CIFAR10_CLASSES


def fig_test_discipline():
    """The three splits and what each one is allowed to influence."""
    fig, ax = blank_axes(figsize=(11.6, 3.9), xlim=(0, 64), ylim=(0, 21))
    parts = [(0, 45, "training: 45,000", C_INPUT,
              "fit the weights\n(Notebooks 04, 05, 08)"),
             (45, 5, "val:\n5,000", C_KERNEL,
              "choose models and epochs,\nfit the temperature T (§7.6)"),
             (50, 10, "test: 10,000", C_HIGHLIGHT,
              "touched once, in this notebook:\nanalysis only, no going back")]
    for x0, w, lab, col, use in parts:
        ax.add_patch(Rectangle((x0, 11), w, 5, fc=col, alpha=0.75, ec="white", lw=2))
        ax.text(x0 + w / 2, 13.5, lab, ha="center", va="center", color="white", fontsize=10.5,
                weight="bold")
    for xc, use, col in [(22.5, parts[0][4], C_INPUT), (47.5, parts[1][4], C_KERNEL),
                         (55, parts[2][4], C_HIGHLIGHT)]:
        arrow(ax, xc, 10.6, xc, 7.4, color=col)
    ax.text(14, 6.8, parts[0][4], ha="center", va="top", fontsize=10, color=C_INPUT)
    ax.text(48.2, 6.8, parts[1][4], ha="right", va="top", fontsize=10, color=C_KERNEL)
    ax.text(49.2, 6.8, parts[2][4], ha="left", va="top", fontsize=10, color=C_HIGHLIGHT)
    ax.text(0, 18.5, "CIFAR-10, 60,000 images, drawn to scale", fontsize=12, weight="bold")
    save(fig, "07_test_discipline")


def fig_confusion_guide():
    """How to read a row-normalized confusion matrix, on the real ViT test predictions."""
    pred = LOG_TEST["vit"].argmax(-1)
    cm = T.confusion_matrix(pred, Y_TEST).float()
    cm = cm / cm.sum(1, keepdim=True)
    sel = [3, 5, 4, 7]                                   # cat, dog, deer, horse
    sub = cm[sel][:, sel]
    other = 1 - sub.sum(1, keepdim=True)
    full = torch.cat([sub, other], 1).numpy()
    names = [CLS[i] for i in sel]

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.imshow(full, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(5):
            ax.text(j, i, f"{100 * full[i, j]:.0f}%", ha="center", va="center", fontsize=11,
                    color="white" if full[i, j] > 0.5 else "black")
    ax.set_xticks(range(5), names + ["all other\nclasses"])
    ax.set_yticks(range(4), names)
    ax.set_xlabel("predicted class", fontsize=11)
    ax.set_ylabel("true class", fontsize=11)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    for k in range(4):
        ax.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, ec=C_OUTPUT, lw=2.5))
    ax.add_patch(Rectangle((0.5, -0.5), 1, 1, fill=False, ec=C_HIGHLIGHT, lw=2.5))
    ax.set_xlim(-0.5, 4.5)
    ax.annotate(f"diagonal = recall:\n{100 * full[0, 0]:.0f}% of the cats\nare called cat",
                xy=(0.45, 0), xytext=(5.0, 0.6), fontsize=10, color=C_OUTPUT,
                arrowprops=dict(arrowstyle="-|>", color=C_OUTPUT), annotation_clip=False)
    ax.annotate(f"off-diagonal = error:\n{100 * full[0, 1]:.0f}% of the cats\nare called dog",
                xy=(1.45, -0.2), xytext=(5.0, 2.3), fontsize=10, color=C_HIGHLIGHT,
                arrowprops=dict(arrowstyle="-|>", color=C_HIGHLIGHT), annotation_clip=False)
    ax.text(5.0, 3.6, "each row sums to 100%:\nit is one class's error profile", fontsize=10,
            va="center")
    ax.set_title("Reading a row-normalized confusion matrix (ViT, test set, four animal classes)",
                 fontsize=11, pad=48)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "07_confusion_guide")


def _reliability(ax, probs, labels, title, annotate=True):
    ece, b = T.expected_calibration_error(probs, labels, 15)
    centers = (b["edges"][:-1] + b["edges"][1:]) / 2
    m = b["count"] > 0
    ax.bar(centers[m], b["acc"][m], width=1 / 15, color=C_INPUT, alpha=0.8, ec="white",
           label="accuracy in the bin")
    ax.bar(centers[m], (b["conf"] - b["acc"])[m], bottom=b["acc"][m], width=1 / 15,
           color=C_HIGHLIGHT, alpha=0.35, ec=C_HIGHLIGHT, label="gap to mean confidence")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence (max softmax probability)",
           ylabel="accuracy")
    ax.set_title(title, fontsize=10.5)
    return ece, b, centers


def fig_reliability_anatomy():
    """Anatomy of a reliability diagram with the real CNN test predictions."""
    probs = LOG_TEST["cnn"].softmax(-1)
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 7.4), gridspec_kw={"height_ratios": [3, 1.1]},
                             sharex=True)
    ece, b, centers = _reliability(axes[0], probs, Y_TEST,
                                   "Reliability diagram of the CNN (test set, 15 bins)")
    big = [k for k in range(15) if b["count"][k] >= 100]
    k = max(big, key=lambda i: b["conf"][i] - b["acc"][i])
    axes[0].annotate(f"bin {b['edges'][k]:.2f}-{b['edges'][k + 1]:.2f}: {int(b['count'][k])} images,\n"
                     f"mean confidence {b['conf'][k]:.2f}, accuracy {b['acc'][k]:.2f}\n"
                     "-> over-confident", xy=(centers[k], (b["conf"][k] + b["acc"][k]) / 2),
                     xytext=(0.05, 0.62), fontsize=9.5, color=C_HIGHLIGHT,
                     arrowprops=dict(arrowstyle="-|>", color=C_HIGHLIGHT))
    axes[0].text(0.05, 0.93, r"ECE $= \sum_m \frac{|B_m|}{n}\,|\mathrm{acc}(B_m) - "
                 r"\mathrm{conf}(B_m)|$" + f" = {100 * ece:.1f}%", fontsize=10)
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[1].bar(centers, b["count"], width=1 / 15, color=C_CNN, alpha=0.7)
    axes[1].set(yscale="log", ylabel="images\nper bin (log)", xlabel="confidence")
    axes[1].text(0.02, 0.75, f"{100 * b['count'][-1] / len(Y_TEST):.0f}% of all predictions fall "
                 "in the last bin: the ECE is dominated by the bins that hold many images",
                 transform=axes[1].transAxes, fontsize=8.5)
    fig.tight_layout()
    save(fig, "07_reliability_anatomy")


def gif_temperature():
    """Temperature scaling of the CNN: T from 0.5 to 3, reliability diagram and test NLL / ECE."""
    lt, lv = LOG_TEST["cnn"], LOG_VAL["cnn"]
    t_fit = T.fit_temperature(lv, Y_VAL)
    ts = np.round(np.concatenate([np.linspace(0.5, 3.0, 26)]), 2)
    nll = [F.cross_entropy(lt / t, Y_TEST).item() for t in ts]
    ece = [T.expected_calibration_error((lt / t).softmax(-1), Y_TEST)[0] for t in ts]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax2 = axes[1]
    ax2.plot(ts, nll, color=C_INPUT, label="test NLL")
    ax2b = ax2.twinx()
    ax2b.plot(ts, 100 * np.array(ece), color=C_HIGHLIGHT, label="test ECE (%)")
    ax2.axvline(t_fit, color="gray", ls=":", lw=1)
    ax2.text(t_fit + 0.03, max(nll) * 0.95, f"T fitted on\nvalidation = {t_fit:.2f}", fontsize=8.5)
    ax2.set(xlabel="temperature T", ylabel="NLL", title="one parameter, fitted on validation")
    ax2b.set_ylabel("ECE (%)", color=C_HIGHLIGHT)
    ax2b.spines["right"].set_visible(True)
    dot1, = ax2.plot([], [], "o", color=C_INPUT, ms=8)
    dot2, = ax2b.plot([], [], "o", color=C_HIGHLIGHT, ms=8)
    fig.suptitle("Temperature scaling (CNN): softmax(logits / T) changes confidence, never the "
                 "prediction", fontsize=11)

    def frame(i):
        axes[0].clear()
        t = ts[i]
        acc = ((lt / t).argmax(-1) == Y_TEST).float().mean().item()
        _reliability(axes[0], (lt / t).softmax(-1), Y_TEST,
                     f"T = {t:.2f}: ECE {100 * ece[i]:.1f}%, accuracy {100 * acc:.1f}%")
        axes[0].legend(fontsize=7, loc="upper left")
        dot1.set_data([t], [nll[i]])
        dot2.set_data([t], [100 * ece[i]])
        return dot1, dot2

    fig.subplots_adjust(left=0.08, right=0.92, wspace=0.38, top=0.83, bottom=0.14)
    anim = animation.FuncAnimation(fig, frame, frames=list(range(len(ts))) + [len(ts) - 1] * 3)
    save_gif(anim, "07_temperature_scaling", fps=4)


def fig_corruptions(idx: int = 3):
    """One test image under every implemented corruption at severities 1-5."""
    x = X_TEST[idx:idx + 1]
    names = list(T.CORRUPTIONS)
    fig, axes = plt.subplots(len(names), 6, figsize=(9.6, 1.75 * len(names)))
    for r, name in enumerate(names):
        axes[r, 0].imshow(to_hwc(x[0]))
        axes[r, 0].set_ylabel(name, fontsize=9.5, rotation=0, ha="right", va="center")
        for s in range(1, 6):
            axes[r, s].imshow(to_hwc(T.CORRUPTIONS[name](x, s)[0]), interpolation="nearest")
            if r == 0:
                axes[r, s].set_title(f"severity {s}", fontsize=10)
    axes[0, 0].set_title("clean", fontsize=10)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Six CIFAR-10-C style corruptions at five severities (test image {idx}, "
                 f"{CLS[int(Y_TEST[idx])]})", fontsize=11)
    fig.tight_layout()
    save(fig, "07_corruptions")


def _spectrum(img):
    gray = img.mean(0)
    spec = torch.fft.fftshift(torch.fft.fft2(gray))
    return np.log1p(spec.abs().numpy())


def fig_frequency(idx: int = 3, r: int = 4):
    """Centred spectrum, a low-pass and a high-pass radial mask, and the filtered images."""
    x = X_TEST[idx:idx + 1]
    low = T.fourier_filter(x, r, "low")[0].clamp(0, 1)
    high = T.fourier_filter(x, r, "high")[0]
    high_disp = (high - high.min()) / (high.max() - high.min())
    fy = torch.arange(32) - 16
    dist = torch.sqrt(fy[:, None].float() ** 2 + fy[None, :].float() ** 2)
    ext = [-16, 16, 16, -16]

    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
    axes[0, 0].imshow(to_hwc(x[0]))
    axes[0, 0].set_title("image (32x32)")
    axes[0, 1].imshow(_spectrum(x[0]), cmap="magma", extent=ext)
    axes[0, 1].add_patch(Circle((0, 0), r, fill=False, ec="cyan", lw=1.5))
    axes[0, 1].set_title(f"centred spectrum (log |FFT|)\ncircle: radius r = {r}")
    axes[0, 1].set(xlabel="horizontal frequency v", ylabel="vertical frequency u")
    axes[0, 2].imshow((dist <= r).numpy(), cmap="gray", extent=ext)
    axes[0, 2].set_title("low-pass mask: keep r <= 4")
    axes[0, 3].imshow(to_hwc(low))
    axes[0, 3].set_title("low-pass image: coarse\nshape and colour")
    axes[1, 0].axis("off")
    axes[1, 0].text(0.0, 0.55, "centre = slow variation\n(overall colour, large shapes)\n\n"
                    "edges and corners = fast variation\n(edges, texture, noise)",
                    fontsize=10, va="center", transform=axes[1, 0].transAxes)
    axes[1, 1].axis("off")
    axes[1, 2].imshow((dist > r).numpy(), cmap="gray", extent=ext)
    axes[1, 2].set_title("high-pass mask: keep r > 4")
    axes[1, 3].imshow(to_hwc(high_disp))
    axes[1, 3].set_title("high-pass image (contrast\nstretched): edges, texture")
    for ax in [axes[0, 0], axes[0, 3], axes[1, 3]]:
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in [axes[0, 2], axes[1, 2]]:
        ax.set_xticks([-16, 0, 15])
        ax.set_yticks([-16, 0, 15])
    fig.suptitle("Filtering in the Fourier domain: multiply the centred spectrum by a radial mask, "
                 "transform back", fontsize=11)
    fig.tight_layout()
    save(fig, "07_frequency_filtering")


def fig_fourier_basis():
    """Fourier basis images placed at their (u, v) position in the centred frequency plane."""
    freqs = [(0, 3), (6, 0), (5, 6), (0, 11), (-8, 7), (12, 12), (-13, -6), (10, -9)]
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.set_xlim(-17, 17)
    ax.set_ylim(-17, 17)
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.set(xlabel="horizontal frequency v", ylabel="vertical frequency u")
    ax.plot(0, 0, "o", color=C_HIGHLIGHT)
    ax.text(-0.6, -0.8, "zero frequency\n(mean colour)", fontsize=8.5, color=C_HIGHLIGHT,
            ha="right", va="top")
    for u, v in freqs:
        basis = T.fourier_basis(32, 32, u, v).numpy()
        ins = ax.inset_axes([v - 1.9, u - 1.9, 3.8, 3.8], transform=ax.transData)
        ins.imshow(basis, cmap="gray")
        ins.set_xticks([])
        ins.set_yticks([])
        ins.set_title(f"(u, v) = ({u}, {v})", fontsize=7.5, pad=2)
    for rr in (4, 8, 16):
        ax.add_patch(Circle((0, 0), rr, fill=False, ls="--", ec="gray", lw=0.8))
        ax.text(-rr * 0.71 - 0.3, -rr * 0.71 - 0.3, f"r = {rr}", fontsize=8, color="gray",
                ha="right", va="top")
    ax.set_title("Fourier basis images: each point (u, v) of the spectrum is one 2-D sinusoid;\n"
                 "farther from the centre = finer stripes", fontsize=10.5)
    save(fig, "07_fourier_basis")


if __name__ == "__main__":
    fig_test_discipline()
    fig_confusion_guide()
    fig_reliability_anatomy()
    gif_temperature()
    fig_corruptions()
    fig_frequency()
    fig_fourier_basis()
