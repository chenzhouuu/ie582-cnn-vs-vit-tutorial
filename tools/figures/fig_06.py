"""Illustrations for Notebook 06 (interpretability). Uses the trained baselines.

Writes figures/06_*.png and figures/06_*.gif. Run from the repository root:
    python tools/figures/make_all.py 06
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import animation
from matplotlib.patches import Rectangle

from style import (C_CNN, C_HIGHLIGHT, C_INPUT, C_KERNEL, C_LIGHT, C_OUTPUT, C_VIT, arrow,
                   blank_axes, box, plt, save, save_gif, to_hwc)
import ie582_tutorial as T

torch.manual_seed(0)
DEV = T.get_device()
CNN, VIT = T.load_model("cnn"), T.load_model("vit_p4")
IMAGES, LABELS = T.fixed_examples(12)
IMAGES = IMAGES.to(DEV)
with torch.no_grad():
    PRED_CNN = CNN(IMAGES).argmax(-1).cpu()
    PRED_VIT = VIT(IMAGES).argmax(-1).cpu()
# An image both models classify correctly, for the single-image illustrations.
IDX = next(i for i in range(12) if PRED_CNN[i] == LABELS[i] == PRED_VIT[i])
X = IMAGES[IDX:IDX + 1]
C = int(LABELS[IDX])
NAME = T.CIFAR10_CLASSES[C]


def img_at(ax, img, x0, y0, w, h, **kw):
    """Draw an [H,W,3] or [H,W] array with its lower-left corner at (x0, y0) in data units."""
    ax.imshow(img, extent=(x0, x0 + w, y0, y0 + h), interpolation="nearest", zorder=3, **kw)
    ax.add_patch(Rectangle((x0, y0), w, h, fill=False, lw=0.8, ec="black", zorder=4))


def overlay(img_hwc, heat, alpha=0.55):
    """Blend an image with a jet heatmap (both HxW)."""
    cmap = plt.get_cmap("jet")(heat)[..., :3]
    return (1 - alpha) * img_hwc + alpha * cmap


def fig_methods():
    """Three families of attribution methods, each with a real map for the same image."""
    grad = T.gradient_map(CNN, X, C)
    occ = T.occlusion_map(CNN, X, C)
    cam = T.grad_cam(CNN, X, C)[0]
    roll = T.attention_rollout(VIT, X)[0]
    occluded = X.clone()
    occluded[:, :, 12:20, 12:20] = torch.tensor(T.CIFAR10_MEAN, device=DEV).view(1, 3, 1, 1)
    img = to_hwc(X[0])

    fig, ax = blank_axes(figsize=(11, 6.4), xlim=(0, 22), ylim=(0, 13))
    rows = [
        ("Gradients", "how much does $f_c$ change\nfor a tiny change of each pixel?",
         r"$\partial f_c / \partial \mathbf{x}$", img, [("CNN gradient", grad)], C_INPUT),
        ("Perturbation", "how much does $p_c$ drop\nwhen a region is removed?",
         "occlude, re-run,\nrecord the drop", to_hwc(occluded[0]), [("CNN occlusion", occ)], C_KERNEL),
        ("Model internals", "read quantities computed\ninside one architecture",
         "feature maps (CNN)\nattention (ViT)", img,
         [("CNN Grad-CAM", cam), ("ViT rollout", roll)], C_VIT),
    ]
    for r, (title, question, op, inp, maps, col) in enumerate(rows):
        y = 9.0 - r * 4.3
        ax.text(0.0, y + 3.2, title, fontsize=13, weight="bold", color=col, va="bottom")
        ax.text(0.0, y + 1.5, question, fontsize=10, va="center")
        img_at(ax, inp, 6.2, y, 3, 3)
        arrow(ax, 9.5, y + 1.5, 11.3, y + 1.5)
        box(ax, 11.4, y + 0.6, 3.6, 1.8, op, fc=col, alpha=0.25, fontsize=9.5)
        arrow(ax, 15.2, y + 1.5, 16.0, y + 1.5)
        for k, (lab, m) in enumerate(maps):
            x0 = 16.2 + 3.0 * k
            img_at(ax, overlay(img, m), x0, y, 2.8, 2.8)
            ax.text(x0 + 1.4, y - 0.35, lab, ha="center", va="top", fontsize=9)
    ax.text(11, 12.9, f"Three ways to ask 'where is the evidence for class {NAME}?'",
            ha="center", fontsize=13, weight="bold")
    save(fig, "06_attribution_families")


@torch.no_grad()
def _logit(model, x, c):
    return model(x)[:, c]


def gif_integrated_gradients(steps: int = 24):
    """Integrated Gradients along the straight path from a black image to the input (CNN)."""
    alphas = (torch.arange(steps, device=DEV, dtype=X.dtype) + 0.5) / steps
    path = alphas.view(-1, 1, 1, 1) * X                       # black baseline
    grads = T.input_gradients(CNN, path, C)                    # [steps,3,H,W]
    contrib = (X[0] * grads / steps).sum(1).cpu()               # per-step contribution [steps,H,W]
    cum = contrib.cumsum(0)
    vmax = cum[-1].abs().flatten().quantile(0.99).item()      # robust colour scale
    fine = torch.linspace(0, 1, 101, device=DEV)
    f_curve = _logit(CNN, fine.view(-1, 1, 1, 1) * X, C).cpu().numpy()
    f0, f1 = f_curve[0], f_curve[-1]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), gridspec_kw={"width_ratios": [1, 1.4, 1]})
    im0 = axes[0].imshow(to_hwc(path[0]))
    axes[0].set_title("input on the path: $\\alpha\\,\\mathbf{x}$")
    axes[1].plot(fine.cpu().numpy(), f_curve, color=C_CNN)
    dot, = axes[1].plot([], [], "o", color=C_HIGHLIGHT, ms=9)
    axes[1].set(xlabel="$\\alpha$", ylabel=f"logit $f_c$ ({NAME})", xlim=(0, 1),
                title="the logit along the path")
    im2 = axes[2].imshow(cum[0], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[2].set_title("attribution summed so far")
    txt = fig.text(0.5, 0.01, "", ha="center", va="bottom", fontsize=10)
    for ax in (axes[0], axes[2]):
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Integrated Gradients (CNN): walk from a black image to the input and add up "
                 "the gradient x step", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))

    def frame(k):
        a = float(alphas[k])
        im0.set_data(to_hwc(path[k]))
        dot.set_data([a], [np.interp(a, fine.cpu().numpy(), f_curve)])
        im2.set_data(cum[k])
        txt.set_text(f"$\\alpha$ = {a:.2f}:  sum = {cum[k].sum():.2f}   "
                     f"(target $f(\\mathbf{{x}}) - f(\\mathbf{{0}})$ = {f1 - f0:.2f})")
        return im0, dot, im2, txt

    frames = list(range(steps)) + [steps - 1] * 6         # pause on the final frame
    anim = animation.FuncAnimation(fig, frame, frames=frames, blit=False)
    save_gif(anim, "06_integrated_gradients", fps=5)


@torch.no_grad()
def fig_occlusion():
    """Occlusion: slide a grey square, record the drop of p_c, average per pixel.

    Uses the correctly classified example with the lowest CNN confidence, so the drops are visible."""
    size, stride = 8, 4
    probs = CNN(IMAGES).softmax(-1).cpu()
    ok = [i for i in range(12) if PRED_CNN[i] == LABELS[i]]
    i_img = min(ok, key=lambda i: probs[i, LABELS[i]].item())
    x, c = IMAGES[i_img:i_img + 1], int(LABELS[i_img])
    fill = torch.tensor(T.CIFAR10_MEAN, device=DEV).view(1, 3, 1, 1)
    p0 = CNN(x).softmax(-1)[0, c].item()
    boxes = [(i, j) for i in range(0, 32 - size + 1, stride) for j in range(0, 32 - size + 1, stride)]
    batch = x.repeat(len(boxes), 1, 1, 1)
    for b, (i, j) in enumerate(boxes):
        batch[b, :, i:i + size, j:j + size] = fill[0]
    p = CNN(batch).softmax(-1)[:, c].cpu()
    order = (p0 - p).argsort(descending=True)
    picks = [order[0].item(), order[len(order) // 2].item(), order[-1].item()]
    heat = T.occlusion_map(CNN, x, c, size=size, stride=stride)

    fig, axes = plt.subplots(1, 5, figsize=(13, 3.4))
    axes[0].imshow(to_hwc(x[0]))
    axes[0].set_title(f"original\n$p$({T.CIFAR10_CLASSES[c]}) = {p0:.2f}", fontsize=10)
    for ax, b, lab in zip(axes[1:4], picks, ["largest drop", "median drop", "p rises the most"]):
        i, j = boxes[b]
        ax.imshow(to_hwc(batch[b]))
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), size, size, fill=False, ec=C_HIGHLIGHT, lw=2))
        ax.set_title(f"{lab}: $p$ = {p[b]:.2f}\n(drop {p0 - p[b].item():+.2f})", fontsize=10)
    axes[4].imshow(overlay(to_hwc(x[0]), heat))
    axes[4].set_title("mean drop per pixel\n(8x8 square, stride 4: 49 positions)", fontsize=10)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Occlusion sensitivity (CNN): slide a grey square, re-run the model, "
                 "record how much p(class) drops", fontsize=11, y=1.03)
    fig.tight_layout()
    save(fig, "06_occlusion")


def fig_gradcam_pipeline():
    """Grad-CAM drawn with the real tensors of SmallCNN (features.block3: 256x8x8)."""
    store = {}
    layer = CNN.gradcam_layer()

    def hook(_m, _i, out):
        store["A"] = out
        out.register_hook(lambda g: store.__setitem__("G", g))

    h = layer.register_forward_hook(hook)
    CNN.eval()
    logits = CNN(X)
    CNN.zero_grad(set_to_none=True)
    logits[0, C].backward()
    h.remove()
    A, G = store["A"][0].detach().cpu(), store["G"][0].detach().cpu()       # [256,8,8]
    alpha = G.mean(dim=(1, 2))                                               # [256]
    lin = (alpha[:, None, None] * A).sum(0)
    cam = lin.relu()
    up = F.interpolate(cam[None, None], size=(32, 32), mode="bilinear", align_corners=False)[0, 0]
    up = (up - up.min()) / (up.max() - up.min() + 1e-8)
    order_a = alpha.argsort(descending=True)
    top = [order_a[0].item(), order_a[128].item(), order_a[-1].item()]   # largest, middle, smallest alpha

    fig, ax = blank_axes(figsize=(13, 6.2), xlim=(0, 26), ylim=(0, 12.4))
    # forward row
    img_at(ax, to_hwc(X[0]), 0.3, 7.6, 3, 3)
    ax.text(1.8, 7.2, "x: 3x32x32", ha="center", fontsize=9)
    arrow(ax, 3.5, 9.1, 4.6, 9.1)
    box(ax, 4.7, 8.2, 3.2, 1.8, "SmallCNN\nblocks 1-3", fc=C_CNN, alpha=0.2)
    arrow(ax, 8.1, 9.1, 9.2, 9.1)
    for k, ch in enumerate(top):
        img_at(ax, A[ch].numpy(), 9.4 + 0.45 * k, 7.6 + 0.45 * (2 - k), 2.6, 2.6, cmap="viridis")
    ax.text(11.1, 7.1, "feature maps $A^k$\n256 x 8 x 8", ha="center", va="top", fontsize=9)
    arrow(ax, 13.4, 9.1, 14.5, 9.1)
    box(ax, 14.6, 8.2, 3.4, 1.8, "global avg. pool\n+ linear head", fc=C_CNN, alpha=0.2)
    arrow(ax, 18.2, 9.1, 19.3, 9.1)
    box(ax, 19.4, 8.3, 3.0, 1.6, f"logit $f_c$\n({NAME})", fc=C_OUTPUT, alpha=0.3)
    ax.text(0.3, 11.6, "forward", fontsize=11, weight="bold")
    # backward row
    ax.text(0.3, 5.6, "backward", fontsize=11, weight="bold", color=C_HIGHLIGHT)
    arrow(ax, 20.9, 8.1, 20.9, 4.3, color=C_HIGHLIGHT)
    ax.text(21.2, 6.2, r"$\partial f_c / \partial A^k_{ij}$", color=C_HIGHLIGHT, fontsize=11)
    for k, ch in enumerate(top):
        gmax = G.abs().max().item()
        img_at(ax, G[ch].numpy(), 17.0 + 0.45 * k, 1.6 + 0.45 * (2 - k), 2.6, 2.6, cmap="RdBu_r",
               vmin=-gmax, vmax=gmax)
    ax.text(18.7, 1.1, "gradients 256 x 8 x 8 (3 shown)\n(constant per map: GAP head)", ha="center",
            va="top", fontsize=9)
    arrow(ax, 16.8, 3.1, 15.4, 3.1, color=C_HIGHLIGHT)
    bar_ax = ax.inset_axes([11.0, 1.7, 4.2, 2.8], transform=ax.transData)
    order = alpha.argsort(descending=True)
    bar_ax.bar(range(256), alpha[order].numpy(), color=C_KERNEL, width=1.0)
    bar_ax.set_xticks([])
    bar_ax.tick_params(labelsize=7)
    bar_ax.set_title(r"$\alpha_k$ = mean over 8x8 (sorted)", fontsize=9)
    arrow(ax, 10.8, 3.1, 9.6, 3.1, color=C_HIGHLIGHT)
    v = abs(lin).max().item()
    img_at(ax, lin.numpy(), 6.7, 1.7, 2.8, 2.8, cmap="RdBu_r", vmin=-v, vmax=v)
    ax.text(8.1, 1.2, r"$\sum_k \alpha_k A^k$ (8x8)", ha="center", va="top", fontsize=9)
    arrow(ax, 6.5, 3.1, 4.9, 3.1, color=C_HIGHLIGHT)
    ax.text(5.7, 2.85, "ReLU,\nupsample", ha="center", va="top", fontsize=8.5)
    img_at(ax, overlay(to_hwc(X[0]), up.numpy()), 1.7, 1.7, 3.0, 3.0)
    ax.text(3.2, 1.2, "Grad-CAM (32x32)", ha="center", va="top", fontsize=9, weight="bold")
    ax.text(13, 12.1, "Grad-CAM on SmallCNN, with the real tensors for one image",
            ha="center", fontsize=13, weight="bold")
    save(fig, "06_gradcam_pipeline")


@torch.no_grad()
def fig_rollout():
    """Attention rollout with the real head-averaged attention of the four ViT blocks."""
    VIT.eval()
    VIT(X, save_attention=True)
    att = [blk.attn.last_attn[0].mean(0).cpu() for blk in VIT.blocks]      # 4 x [65,65]
    tilde = [(a + torch.eye(65)) / (a + torch.eye(65)).sum(-1, keepdim=True) for a in att]
    R = tilde[0]
    for t in tilde[1:]:
        R = t @ R
    cls_row = R[0, 1:]
    heat = F.interpolate(cls_row.view(1, 1, 8, 8), size=(32, 32), mode="bilinear",
                         align_corners=False)[0, 0]
    heat = ((heat - heat.min()) / (heat.max() - heat.min() + 1e-8)).numpy()

    fig, ax = blank_axes(figsize=(13, 5.6), xlim=(0, 27), ylim=(0, 11.2))
    for l, a in enumerate(att):
        x0 = 0.4 + 4.2 * l
        img_at(ax, a.numpy() ** 0.5, x0, 6.0, 3.3, 3.3, cmap="magma")
        ax.text(x0 + 1.65, 9.6, f"block {l}: $\\bar A^{{({l})}}$", ha="center", fontsize=10)
        ax.text(x0 + 1.65, 5.6, "65 x 65, heads averaged", ha="center", va="top", fontsize=8)
        if l < 3:
            ax.text(x0 + 3.75, 7.6, "", fontsize=12)
    ax.text(8.6, 4.5, r"each block: $\tilde A = \mathrm{rownorm}(\bar A + I)$   "
            "(+I models the residual connection)", ha="center", fontsize=10.5, color=C_VIT)
    arrow(ax, 17.2, 7.6, 18.3, 7.6)
    img_at(ax, R.numpy() ** 0.5, 18.5, 6.0, 3.3, 3.3, cmap="magma")
    ax.add_patch(Rectangle((18.5, 6.0 + 3.3 - 3.3 / 65), 3.3, 3.3 / 65, fill=False,
                           ec=C_HIGHLIGHT, lw=2.0, zorder=5))
    ax.text(20.15, 9.6, r"$R = \tilde A^{(3)}\tilde A^{(2)}\tilde A^{(1)}\tilde A^{(0)}$",
            ha="center", fontsize=10)
    ax.text(20.15, 5.6, "class-token row (red)", ha="center", va="top", fontsize=8,
            color=C_HIGHLIGHT)
    arrow(ax, 20.15, 4.9, 20.15, 3.9, color=C_HIGHLIGHT)
    img_at(ax, cls_row.view(8, 8).numpy(), 18.7, 0.6, 2.9, 2.9, cmap="magma")
    ax.text(17.9, 2.0, "64 patch\nentries\n-> 8x8", ha="right", va="center", fontsize=8.5)
    arrow(ax, 21.8, 2.05, 22.9, 2.05)
    img_at(ax, overlay(to_hwc(X[0]), heat), 23.1, 0.6, 2.9, 2.9)
    ax.text(24.55, 0.3, "rollout map", ha="center", va="top", fontsize=9, weight="bold")
    img_at(ax, to_hwc(X[0]), 23.1, 6.0, 2.9, 2.9)
    ax.text(24.55, 5.6, "input", ha="center", va="top", fontsize=9)
    ax.text(3.0, 2.0, "Uses only attention probabilities:\nno values, no MLPs, no head,\n"
            "so the map is the same for every class.", fontsize=9.5, va="center",
            bbox=dict(fc=C_LIGHT, ec="none"))
    ax.text(13.5, 10.9, "Attention rollout on SmallViT (p=4), real attention of one image "
            "(colour: square root, for visibility)", ha="center", fontsize=12, weight="bold")
    save(fig, "06_attention_rollout")


def fig_cascade():
    """Cascading randomization of SmallCNN with the resulting Grad-CAM maps and accuracy."""
    steps = ["head", "features.block3", "features.block2", "features.block1"]
    labels_short = ["head", "block 3", "block 2", "block 1"]
    loader = T.make_eval_loader("val", max_samples=1000)
    models, m = [CNN], CNN
    for s, step in enumerate(steps, start=1):
        m = T.randomize_module(m, step, seed=s)
        models.append(m)
    accs = [T.evaluate(mm, loader)["accuracy"] for mm in models]
    maps = [T.grad_cam(mm, X, C)[0] for mm in models]

    fig, axes = plt.subplots(2, 5, figsize=(13, 5.4), gridspec_kw={"height_ratios": [1.1, 1]})
    parts = ["head", "block 3", "block 2", "block 1"]
    for col, ax in enumerate(axes[0]):
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 5.4)
        ax.axis("off")
        n_random = col
        for k, part in enumerate(parts):
            randomized = k < n_random
            box(ax, 0.6, 4.3 - 1.05 * k, 2.8, 0.85, part,
                fc=C_HIGHLIGHT if randomized else C_OUTPUT, alpha=0.75 if randomized else 0.35,
                fontsize=9)
        title = "trained" if col == 0 else f"+ random {labels_short[col - 1]}"
        ax.set_title(f"{title}\naccuracy {accs[col]:.2f}", fontsize=10)
    for col, ax in enumerate(axes[1]):
        ax.imshow(overlay(to_hwc(X[0]), maps[col]))
        ax.set_xticks([])
        ax.set_yticks([])
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=10)
    fig.suptitle("Cascading randomization (Adebayo et al., 2018): re-initialize from the top down "
                 "(orange = random) and recompute the Grad-CAM map", fontsize=11)
    fig.tight_layout()
    save(fig, "06_cascading_randomization")


@torch.no_grad()
def fig_cka():
    """CKA: compare the image-by-image Gram matrices of two layers."""
    xs, ys = T.load_cifar10(False, T.build_transform("none")), []
    per = {c: [] for c in range(10)}
    for i in range(2000):
        img, lab = xs[i]
        if lab in (0, 1, 3, 7) and len(per[lab]) < 6:
            per[lab].append(img)
    batch = torch.stack([im for c in (0, 1, 3, 7) for im in per[c]]).to(DEV)
    feats = {}
    hc = CNN.features.block3.register_forward_hook(lambda m, i, o: feats.__setitem__("cnn", o))
    hv = VIT.blocks[3].register_forward_hook(lambda m, i, o: feats.__setitem__("vit", o))
    CNN(batch)
    VIT(batch)
    hc.remove()
    hv.remove()
    Xc, Yv = feats["cnn"].flatten(1).double().cpu(), feats["vit"].flatten(1).double().cpu()
    K, L = Xc @ Xc.T, Yv @ Yv.T
    Kc, Lc = T.center_gram(K), T.center_gram(L)
    value = T.cka(K, L)
    perm = torch.randperm(len(Yv))
    value_shuf = T.cka(K, (Yv[perm] @ Yv[perm].T))

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    for ax, M, title in [(axes[0], Kc, "CNN block 3:\n$HKH$, $K = XX^\\top$"),
                         (axes[1], Lc, "ViT block 3:\n$HLH$, $L = YY^\\top$"),
                         (axes[2], Kc * Lc, "element-wise product\n(summed = HSIC)")]:
        v = M.abs().max().item()
        ax.imshow(M.numpy(), cmap="RdBu_r", vmin=-v, vmax=v)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([2.5, 8.5, 14.5, 20.5], ["plane", "car", "cat", "horse"], fontsize=7.5)
        ax.set_yticks([2.5, 8.5, 14.5, 20.5], ["plane", "car", "cat", "horse"], fontsize=7.5)
    axes[3].axis("off")
    axes[3].text(0.0, 0.75, r"$\mathrm{CKA} = \frac{\langle HKH, HLH\rangle}"
                 r"{\|HKH\|\,\|HLH\|}$", fontsize=13, transform=axes[3].transAxes)
    axes[3].text(0.0, 0.45, f"these 24 images: CKA = {value:.2f}", fontsize=11,
                 transform=axes[3].transAxes, color=C_OUTPUT)
    axes[3].text(0.0, 0.30, f"ViT images shuffled: {value_shuf:.2f}", fontsize=11,
                 transform=axes[3].transAxes, color=C_HIGHLIGHT)
    axes[3].text(0.0, 0.05, "CKA compares which images each\nlayer considers alike, not the "
                 "features\nthemselves (24 test images, 6 per class).", fontsize=9,
                 transform=axes[3].transAxes)
    fig.suptitle("Centered kernel alignment between a CNN layer and a ViT layer", fontsize=11)
    fig.tight_layout()
    save(fig, "06_cka")


if __name__ == "__main__":
    print(f"example image {IDX}: {NAME}")
    fig_methods()
    gif_integrated_gradients()
    fig_occlusion()
    fig_gradcam_pipeline()
    fig_rollout()
    fig_cascade()
    fig_cka()
