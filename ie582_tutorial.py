"""Shared code for the IE 582 CNN-vs-ViT tutorial.

GENERATED FILE: do not edit. It collects every notebook code cell marked ``#| export``
(the d2l convention); edit ``sources/*.nbsrc`` and run ``python tools/build.py``.
"""
# ruff: noqa
from __future__ import annotations

# ---- from 00_setup_data.ipynb ----
import copy
import dataclasses
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# ---- from 00_setup_data.ipynb ----
def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all GPUs)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:  # slower, but repeatable on the same GPU and software
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """The first GPU if one is available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def environment_info() -> Dict[str, object]:
    """Software and hardware versions, recorded next to every result."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "device": str(get_device()),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info

# ---- from 00_setup_data.ipynb ----
DATA_ROOT = Path("data")
CIFAR10_CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck")
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


CIFAR10_MIRROR = ("https://github.com/ie582-fall2026/ie582-cnn-vs-vit-tutorial/"
                  "releases/download/v1/cifar-10-python.tar.gz")


def _fetch_cifar10_archive() -> None:
    """Put the CIFAR-10 archive into DATA_ROOT from the tutorial's mirror (seconds instead of
    many minutes from the original server). torchvision then checks its MD5 and extracts it;
    if the mirror is unreachable, torchvision downloads from the original URL instead."""
    archive = DATA_ROOT / "cifar-10-python.tar.gz"
    if (DATA_ROOT / "cifar-10-batches-py").exists() or archive.exists():
        return
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(CIFAR10_MIRROR, archive)
    except (OSError, urllib.error.URLError):
        archive.unlink(missing_ok=True)


def load_cifar10(train: bool, transform: Optional[Callable] = None) -> datasets.CIFAR10:
    """The official CIFAR-10 training (50k) or test (10k) set; downloads once (~170 MB)."""
    _fetch_cifar10_archive()
    return datasets.CIFAR10(DATA_ROOT, train=train, download=True,
                            transform=transform or transforms.ToTensor())

# ---- from 00_setup_data.ipynb ----
def show_images(images: Sequence[torch.Tensor], titles: Optional[Sequence[str]] = None,
                ncols: int = 8, scale: float = 1.5, cmap: Optional[str] = None) -> plt.Figure:
    """Plot [3,H,W] (or [H,W]) tensors in a grid with optional titles."""
    n = len(images)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(scale * ncols, scale * nrows * 1.1),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, img in enumerate(images):
        img = img.detach().cpu()
        arr = img.permute(1, 2, 0).clamp(0, 1).numpy() if img.dim() == 3 else img.numpy()
        axes.flat[i].imshow(arr, cmap=cmap, interpolation="nearest")
        if titles is not None:
            axes.flat[i].set_title(titles[i], fontsize=8)
    fig.tight_layout()
    return fig

# ---- from 00_setup_data.ipynb ----
N_TRAIN, N_VAL = 45_000, 5_000


def split_indices(split_seed: int = 2026) -> Tuple[List[int], List[int]]:
    """A fixed 45k/5k partition of the 50k official training images."""
    perm = torch.randperm(50_000, generator=torch.Generator().manual_seed(split_seed)).tolist()
    return perm[:N_TRAIN], perm[N_TRAIN:]


def split_fingerprint(split_seed: int = 2026) -> str:
    """Short hash of the validation indices (identical hash <=> identical split)."""
    return hashlib.sha256(str(split_indices(split_seed)[1]).encode()).hexdigest()[:12]

# ---- from 00_setup_data.ipynb ----
AUGMENTATIONS = ("crop-flip", "flip", "none")


def build_transform(augment: str = "none") -> transforms.Compose:
    """'crop-flip' = RandomCrop(32, padding=4, black fill) + horizontal flip; 'none' = ToTensor."""
    if augment not in AUGMENTATIONS:
        raise ValueError(f"augment must be one of {AUGMENTATIONS}")
    steps: list = []
    if augment == "crop-flip":
        steps.append(transforms.RandomCrop(32, padding=4, fill=0))
    if augment in ("crop-flip", "flip"):
        steps.append(transforms.RandomHorizontalFlip())
    steps.append(transforms.ToTensor())
    return transforms.Compose(steps)

# ---- from 00_setup_data.ipynb ----
def interact(fn: Callable, **controls):
    """``ipywidgets.interact`` for the "# Interactive" cells of this tutorial.

    When the notebooks are executed without a browser (tools/run.sh sets IE582_HEADLESS=1),
    widgets cannot be used; ``fn`` is then called once with each control's starting value,
    so the saved notebook shows a static figure instead of an empty widget area."""
    if os.environ.get("IE582_HEADLESS") != "1":
        import ipywidgets
        return ipywidgets.interact(fn, **controls)
    import inspect
    params = inspect.signature(fn).parameters
    kwargs = {}
    for name, ctl in controls.items():
        if hasattr(ctl, "value"):                       # a widget
            kwargs[name] = ctl.value
        elif name in params and params[name].default is not inspect.Parameter.empty:
            kwargs[name] = params[name].default         # abbreviation, e.g. (0, 10)
        elif isinstance(ctl, (list, tuple)) and ctl and isinstance(ctl[0], str):
            kwargs[name] = ctl[0]                       # dropdown options
        else:
            kwargs[name] = ctl
    return fn(**kwargs)

# ---- from 00_setup_data.ipynb ----
def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def _loader(ds, batch_size: int, shuffle: bool, seed: int = 0, workers: int = 2) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), worker_init_fn=_seed_worker,
                      generator=torch.Generator().manual_seed(seed),
                      persistent_workers=workers > 0)


def make_loaders(batch_size: int = 128, augment: str = "crop-flip", subset: int = 0,
                 seed: int = 42, workers: int = 2) -> Dict[str, DataLoader]:
    """'train' (augmented, shuffled), 'train_clean' and 'val' (no augmentation, fixed order).

    ``subset`` keeps only the first ``subset`` training images (validation is always 5,000).
    """
    train_ids, val_ids = split_indices()
    if subset:
        train_ids = train_ids[:subset]
    aug = load_cifar10(True, build_transform(augment))
    clean = load_cifar10(True, build_transform("none"))
    return {
        "train": _loader(Subset(aug, train_ids), batch_size, True, seed, workers),
        "train_clean": _loader(Subset(clean, train_ids), batch_size, False, workers=workers),
        "val": _loader(Subset(clean, val_ids), batch_size, False, workers=workers),
    }


def make_eval_loader(split: str, batch_size: int = 256, max_samples: int = 0,
                     workers: int = 2) -> DataLoader:
    """Fixed-order, unaugmented loader for 'val' (development) or 'test' (final reporting)."""
    if split == "test":
        ds, ids = load_cifar10(False, build_transform("none")), list(range(10_000))
    elif split == "val":
        ds, ids = load_cifar10(True, build_transform("none")), split_indices()[1]
    else:
        raise ValueError("split must be 'val' or 'test'")
    if max_samples:
        ids = ids[:max_samples]
    return _loader(Subset(ds, ids), batch_size, False, workers=workers)

# ---- from 00_setup_data.ipynb ----
class Normalize(nn.Module):
    """Per-channel (x - mean) / std with fixed statistics; the first layer of every model."""

    def __init__(self, mean: Sequence[float] = CIFAR10_MEAN, std: Sequence[float] = CIFAR10_STD):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

# ---- from 01_convolution_cnn.ipynb ----
def corr2d(X: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """2-D cross-correlation of a single-channel input X with kernel K (from d2l.ai §7.2)."""
    h, w = K.shape
    Y = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i:i + h, j:j + w] * K).sum()
    return Y

# ---- from 01_convolution_cnn.ipynb ----
def conv_output_size(n: int, k: int, p: int = 0, s: int = 1) -> int:
    """Spatial output size of a convolution or pooling layer."""
    return (n + 2 * p - k) // s + 1

# ---- from 01_convolution_cnn.ipynb ----
def receptive_fields(layers: Sequence[Tuple[str, int, int]]) -> List[Tuple[str, int, int]]:
    """layers: (name, kernel, stride). Returns (name, receptive field, jump) after each layer."""
    r, j, out = 1, 1, []
    for name, k, s in layers:
        r, j = r + (k - 1) * j, j * s
        out.append((name, r, j))
    return out

# ---- from 01_convolution_cnn.ipynb ----
MODEL_REGISTRY: Dict[str, type] = {}


def register_model(name: str):
    """Class decorator: make a model constructible as build_model(name, **kwargs)."""
    def decorator(cls):
        MODEL_REGISTRY[name] = cls
        return cls
    return decorator


def build_model(name: str, **kwargs) -> nn.Module:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)


def count_params(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)

# ---- from 01_convolution_cnn.ipynb ----
def conv_bn_relu(c_in: int, c_out: int) -> nn.Sequential:
    """3x3 convolution (zero padding 1, no bias) -> BatchNorm -> ReLU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
    )


@register_model("cnn")
class SmallCNN(nn.Module):
    """VGG-style CIFAR-10 CNN, about 1.15M parameters."""

    def __init__(self, num_classes: int = 10, widths: Tuple[int, int, int] = (64, 128, 256)):
        super().__init__()
        w1, w2, w3 = widths
        self.normalize = Normalize()
        self.features = nn.Sequential(OrderedDict([
            ("block1", nn.Sequential(conv_bn_relu(3, w1), conv_bn_relu(w1, w1))),
            ("pool1", nn.MaxPool2d(2)),
            ("block2", nn.Sequential(conv_bn_relu(w1, w2), conv_bn_relu(w2, w2))),
            ("pool2", nn.MaxPool2d(2)),
            ("block3", nn.Sequential(conv_bn_relu(w2, w3), conv_bn_relu(w3, w3))),
        ]))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(w3, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Raw images [b,3,32,32] -> final feature maps [b,256,8,8]."""
        return self.features(self.normalize(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.forward_features(x)).flatten(1))

    def final_feature_block(self) -> Tuple[str, nn.Module]:
        """The last feature-extraction block (randomized in the sanity check of Notebook 06)."""
        return "features.block3", self.features.block3

    def gradcam_layer(self) -> nn.Module:
        """Layer whose 8x8 output maps Grad-CAM uses (Notebook 06)."""
        return self.features.block3

# ---- from 01_convolution_cnn.ipynb ----
def trace_shapes(model: nn.Module, x: torch.Tensor, modules: Sequence[str]) -> None:
    """Print the output shape of the named submodules for input x."""
    named = dict(model.named_modules())
    handles = [named[m].register_forward_hook(
        lambda _m, _i, out, m=m: print(f"{m:24s} -> {tuple(out.shape)}")) for m in modules]
    try:
        with torch.no_grad():
            model.eval()(x)
    finally:
        for h in handles:
            h.remove()

# ---- from 01_convolution_cnn.ipynb ----
def count_macs(model: nn.Module, x: torch.Tensor) -> Dict[str, int]:
    """Multiply-accumulates of each Conv2d / Linear layer for one forward pass of x
    (per image). Attention matmuls without weights are not included."""
    macs: Dict[str, int] = {}

    def hook(name):
        def fn(m, inp, out):
            if isinstance(m, nn.Conv2d):
                k = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
                macs[name] = k * out[0].numel()
            elif isinstance(m, nn.Linear):
                macs[name] = m.in_features * out[0].numel()
        return fn

    handles = [m.register_forward_hook(hook(n)) for n, m in model.named_modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        with torch.no_grad():
            model.eval()(x[:1].to(next(model.parameters()).device))
    finally:
        for h in handles:
            h.remove()
    return macs

# ---- from 02_attention_transformer.ipynb ----
def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                 mask: Optional[torch.Tensor] = None
                                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    """q: [..., n, d], k: [..., m, d], v: [..., m, dv]; mask (bool, True = keep): [..., n, m].
    Returns (output [..., n, dv], attention weights [..., n, m])."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights

# ---- from 02_attention_transformer.ipynb ----
class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with a fused QKV projection; optionally stores the
    attention probabilities of the last forward pass in ``last_attn`` ([b, heads, n, n])."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)
        self.last_attn: Optional[torch.Tensor] = None

    def attention_scores(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Pre-softmax scores [b, heads, n, n]; subclasses may change this (Notebook 05)."""
        return q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor, save_attention: bool = False) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                     # each [b, heads, n, head_dim]
        attn = self.attention_scores(q, k).softmax(dim=-1)   # [b, heads, n, n]
        self.last_attn = attn.detach() if save_attention else None
        out = (self.attn_drop(attn) @ v).transpose(1, 2).reshape(b, n, d)   # concat heads
        return self.proj_drop(self.proj(out))

# ---- from 02_attention_transformer.ipynb ----
def attention_macs(n: int, dim: int) -> Dict[str, int]:
    """MACs of one multi-head self-attention layer on n tokens of width dim."""
    return {"qkv": 3 * n * dim * dim, "scores": n * n * dim,
            "weighted_sum": n * n * dim, "out_proj": n * dim * dim}

# ---- from 02_attention_transformer.ipynb ----
def sinusoidal_positional_encoding(n: int, dim: int, base: float = 10000.0) -> torch.Tensor:
    """[n, dim] fixed sinusoidal encoding (Vaswani et al., 2017); dim must be even."""
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = base ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    pe = torch.zeros(n, dim)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe

# ---- from 02_attention_transformer.ipynb ----
class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block: x + MSA(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0,
                 attn_cls: type = MultiHeadSelfAttention):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = attn_cls(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, save_attention: bool = False) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), save_attention=save_attention)
        return x + self.mlp(self.norm2(x))

# ---- from 03_vision_transformer.ipynb ----
def img_to_patches(x: torch.Tensor, p: int) -> torch.Tensor:
    """[b, c, H, W] -> [b, N, c*p*p], patches in row-major order, each flattened as (c, i, j)."""
    b, c, h, w = x.shape
    if h % p or w % p:
        raise ValueError("patch size must divide the image size")
    x = x.reshape(b, c, h // p, p, w // p, p)          # [b, c, gh, p, gw, p]
    x = x.permute(0, 2, 4, 1, 3, 5)                    # [b, gh, gw, c, p, p]
    return x.reshape(b, (h // p) * (w // p), c * p * p)

# ---- from 03_vision_transformer.ipynb ----
@register_model("vit")
class SmallViT(nn.Module):
    """Pre-norm Vision Transformer for small images (about 1.2M parameters at p=4).

    Args:
        patch_size: side of the square patches (must divide image_size).
        dim, depth, heads, mlp_ratio, dropout: Transformer width, blocks, heads, MLP expansion.
        use_pos_embed: add a learned positional embedding (False: the model sees a set of patches).
        pool: 'cls' (class token) or 'mean' (average of the patch tokens).
        attn_cls: attention module used in every block (Notebook 05 swaps it).
    """

    def __init__(self, patch_size: int = 4, dim: int = 192, depth: int = 4, heads: int = 3,
                 mlp_ratio: float = 2.0, dropout: float = 0.1, num_classes: int = 10,
                 use_pos_embed: bool = True, pool: str = "cls", image_size: int = 32,
                 attn_cls: type = MultiHeadSelfAttention):
        super().__init__()
        if image_size % patch_size:
            raise ValueError("patch_size must divide image_size")
        if pool not in ("cls", "mean"):
            raise ValueError("pool must be 'cls' or 'mean'")
        self.patch_size, self.dim, self.pool_type = patch_size, dim, pool
        self.grid = image_size // patch_size
        self.num_patches = self.grid ** 2
        self.num_prefix = 1 if pool == "cls" else 0       # tokens before the patch tokens

        self.normalize = Normalize()
        self.patch_embed = self.make_patch_embed(patch_size, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim)) if pool == "cls" else None
        if use_pos_embed:
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_prefix + self.num_patches, dim))
        else:
            self.register_parameter("pos_embed", None)
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, heads, mlp_ratio, dropout, attn_cls) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self._init_weights()

    def make_patch_embed(self, patch_size: int, dim: int) -> nn.Module:
        """p x p convolution with stride p (= shared linear map of flattened patches)."""
        return nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

    def _init_weights(self) -> None:
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def embed_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Raw images [b, 3, H, W] -> patch tokens [b, N, dim] in row-major order."""
        return self.patch_embed(self.normalize(x)).flatten(2).transpose(1, 2)

    def forward_tokens(self, tokens: torch.Tensor, save_attention: bool = False,
                       return_all: bool = False) -> torch.Tensor:
        """Patch tokens [b, N, dim] -> logits [b, classes] (or all final tokens if return_all)."""
        if self.cls_token is not None:
            tokens = torch.cat([self.cls_token.expand(tokens.size(0), -1, -1), tokens], dim=1)
        if self.pos_embed is not None:
            tokens = tokens + self.pos_embed
        x = self.pos_drop(tokens)
        for block in self.blocks:
            x = block(x, save_attention=save_attention)
        x = self.norm(x)
        if return_all:
            return x
        pooled = x[:, 0] if self.cls_token is not None else x.mean(dim=1)
        return self.head(pooled)

    def forward(self, x: torch.Tensor, save_attention: bool = False) -> torch.Tensor:
        return self.forward_tokens(self.embed_patches(x), save_attention=save_attention)

    def final_feature_block(self) -> Tuple[str, nn.Module]:
        """The last Transformer block (randomized in the sanity check of Notebook 06)."""
        return f"blocks.{len(self.blocks) - 1}", self.blocks[-1]

# ---- from 03_vision_transformer.ipynb ----
def vit_macs(model: SmallViT) -> Dict[str, int]:
    """Per-image MACs of a SmallViT: weight layers plus attention products."""
    layer = sum(count_macs(model, torch.rand(1, 3, 32, 32)).values())
    n = model.num_prefix + model.num_patches
    attn = len(model.blocks) * 2 * n * n * model.dim
    return {"weight layers": layer, "attention products": attn, "total": layer + attn}


def measure_step(model: nn.Module, batch: int = 128, steps: int = 10) -> Dict[str, float]:
    """Mean time of a forward+backward pass and peak GPU memory (MB) for one batch."""
    dev = get_device()
    model = model.to(dev).train()
    x = torch.rand(batch, 3, 32, 32, device=dev)
    y = torch.randint(0, 10, (batch,), device=dev)
    for _ in range(3):                                   # warm-up (kernel selection, caches)
        F.cross_entropy(model(x), y).backward()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(steps):
        F.cross_entropy(model(x), y).backward()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    out = {"ms_per_step": 1000 * (time.perf_counter() - t0) / steps}
    out["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else float("nan")
    return out

# ---- from 04_training.ipynb ----
def param_groups(model: nn.Module, weight_decay: float) -> List[dict]:
    """AdamW parameter groups: no weight decay on biases, norm parameters, class token
    and positional embedding (anything with fewer than two dimensions, plus the ViT tokens)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        skip = p.ndim <= 1 or name.endswith(("cls_token", "pos_embed"))
        (no_decay if skip else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]

# ---- from 04_training.ipynb ----
def warmup_cosine(optimizer: torch.optim.Optimizer, warmup_steps: int,
                  total_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    """Per-iteration linear warm-up followed by cosine decay to zero."""
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

# ---- from 04_training.ipynb ----
@dataclass(frozen=True)
class TrainConfig:
    """Everything that defines a training run (saved with every checkpoint)."""
    model: str                                   # name in MODEL_REGISTRY
    model_kwargs: Dict[str, object] = field(default_factory=dict)
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_epochs: float = 2.0
    augment: str = "crop-flip"                  # see build_transform
    mix: str = "none"                           # 'none' | 'mixup' | 'cutmix'
    mix_alpha: float = 1.0                      # Beta(alpha, alpha) for the mixing weight
    label_smoothing: float = 0.0
    subset: int = 0                             # 0 = all 45k training images
    seed: int = 42
    amp: bool = False

    def build(self) -> nn.Module:
        return build_model(self.model, **self.model_kwargs)

# ---- from 04_training.ipynb ----
def mix_batch(x: torch.Tensor, y: torch.Tensor, mode: str, alpha: float
              ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Mixup or CutMix: returns (mixed images, labels a, labels b, weight of a)."""
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    if mode == "mixup":
        return lam * x + (1 - lam) * x[perm], y, y[perm], lam
    if mode == "cutmix":
        h, w = x.shape[-2:]
        rh, rw = int(round(h * math.sqrt(1 - lam))), int(round(w * math.sqrt(1 - lam)))
        cy, cx = np.random.randint(h), np.random.randint(w)
        y0, y1 = max(cy - rh // 2, 0), min(cy + rh - rh // 2, h)
        x0, x1 = max(cx - rw // 2, 0), min(cx + rw - rw // 2, w)
        out = x.clone()
        out[..., y0:y1, x0:x1] = x[perm][..., y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)            # actual area kept
        return out, y, y[perm], lam
    raise ValueError(f"unknown mix mode {mode!r}")


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer, scheduler, scaler,
                    cfg: TrainConfig) -> Dict[str, float]:
    """One pass over the augmented training data in train mode (online loss and accuracy)."""
    dev = next(model.parameters()).device
    model.train()
    correct, seen, loss_sum = 0.0, 0, 0.0
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        if cfg.mix != "none":
            x, ya, yb, lam = mix_batch(x, y, cfg.mix, cfg.mix_alpha)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            logits = model(x)
            if cfg.mix != "none":
                loss = lam * F.cross_entropy(logits, ya, label_smoothing=cfg.label_smoothing) + \
                    (1 - lam) * F.cross_entropy(logits, yb, label_smoothing=cfg.label_smoothing)
            else:
                loss = F.cross_entropy(logits, y, label_smoothing=cfg.label_smoothing)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        pred = logits.argmax(-1)
        if cfg.mix != "none":
            correct += (lam * (pred == ya).float() + (1 - lam) * (pred == yb).float()).sum().item()
        else:
            correct += (pred == y).sum().item()
        seen += y.size(0)
        loss_sum += loss.item() * y.size(0)
    return {"loss": loss_sum / seen, "accuracy": correct / seen}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, train_mode: bool = False
            ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Logits and labels for a whole loader (eval mode unless train_mode=True), on the CPU.

    In train mode a deep copy is used, so BatchNorm running statistics of the caller's model
    are not updated by the evaluation."""
    dev = next(model.parameters()).device
    if train_mode:
        model = copy.deepcopy(model)
    was_training = model.training
    model.train(train_mode)
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(dev, non_blocking=True)).float().cpu())
        labels.append(y)
    model.train(was_training)
    return torch.cat(logits), torch.cat(labels)


def evaluate(model: nn.Module, loader: DataLoader, train_mode: bool = False) -> Dict[str, float]:
    """Mean cross-entropy and accuracy (eval mode unless train_mode=True)."""
    logits, labels = predict(model, loader, train_mode)
    return {"loss": F.cross_entropy(logits, labels).item(),
            "accuracy": (logits.argmax(-1) == labels).float().mean().item()}

# ---- from 04_training.ipynb ----
RESULTS_DIR, CKPT_DIR = Path("results"), Path("checkpoints")
RELEASE_URL = "https://github.com/ie582-fall2026/ie582-cnn-vs-vit-tutorial/releases/download/v1"


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def train_model(name: str, cfg: TrainConfig, verbose: bool = True) -> nn.Module:
    """Train with the shared protocol; write logs to results/<name>/ and checkpoints/<name>.pt."""
    set_seed(cfg.seed)
    dev = get_device()
    model = cfg.build().to(dev)
    loaders = make_loaders(cfg.batch_size, cfg.augment, cfg.subset, cfg.seed)
    steps = len(loaders["train"])
    total = cfg.epochs * steps
    warmup = min(int(cfg.warmup_epochs * steps), int(0.2 * total))
    optimizer = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr)
    scheduler = warmup_cosine(optimizer, warmup, total)
    scaler = torch.amp.GradScaler(dev.type, enabled=cfg.amp and dev.type == "cuda")
    run_dir = RESULTS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(
        {"name": name, "config": dataclasses.asdict(cfg), "parameters": count_params(model),
         "environment": environment_info(), "split_fingerprint": split_fingerprint()},
        indent=2, default=str))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history = []
    for epoch in range(1, cfg.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        _sync()
        t0 = time.perf_counter()
        tr = train_one_epoch(model, loaders["train"], optimizer, scheduler, scaler, cfg)
        _sync()
        t1 = time.perf_counter()
        va = evaluate(model, loaders["val"])
        history.append({"epoch": epoch, "lr": lr, "train_loss": tr["loss"],
                        "train_acc_online": tr["accuracy"], "val_loss": va["loss"],
                        "val_acc": va["accuracy"], "train_seconds": t1 - t0})
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs):
            print(f"[{name}] epoch {epoch:2d}/{cfg.epochs}  train loss {tr['loss']:.3f} "
                  f"acc {tr['accuracy']:.3f} | val loss {va['loss']:.3f} acc {va['accuracy']:.3f} "
                  f"| {t1 - t0:.1f} s")
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else None
    summary = {"name": name, "parameters": count_params(model),
               "final_val_acc": history[-1]["val_acc"],
               "best_val_acc": max(h["val_acc"] for h in history),
               "train_minutes": sum(h["train_seconds"] for h in history) / 60,
               "peak_gpu_mb": peak, "device": environment_info().get("gpu", "cpu")}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    CKPT_DIR.mkdir(exist_ok=True)
    torch.save({"name": name, "config": dataclasses.asdict(cfg), "model": model.state_dict()},
               CKPT_DIR / f"{name}.pt")
    return model.eval()


def load_model(name: str) -> nn.Module:
    """Load checkpoints/<name>.pt (downloading it from the release if necessary)."""
    path = CKPT_DIR / f"{name}.pt"
    if not path.exists():
        CKPT_DIR.mkdir(exist_ok=True)
        urllib.request.urlretrieve(f"{RELEASE_URL}/{name}.pt", path)
    payload = torch.load(path, map_location=get_device(), weights_only=False)
    cfg = TrainConfig(**payload["config"])
    kwargs = dict(cfg.model_kwargs)
    if cfg.model.endswith("_pretrained"):
        kwargs["pretrained"] = False          # the checkpoint already holds every weight
    model = build_model(cfg.model, **kwargs).to(get_device())
    model.load_state_dict(payload["model"])
    return model.eval()


def train_or_load(name: str, cfg: TrainConfig, quick: bool = False,
                  retrain: bool = False) -> nn.Module:
    """Return a trained model: load it (local file or release download) or train it."""
    if quick:
        name, cfg = name + "_quick", replace(cfg, epochs=2, subset=2000)
    if not retrain and not quick:
        try:
            model = load_model(name)
            print(f"[{name}] loaded saved model")
            return model
        except (OSError, urllib.error.URLError) as err:
            print(f"[{name}] no saved model ({type(err).__name__}); training it now")
    return train_model(name, cfg)


def load_history(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / name / "history.csv")


def load_summary(name: str) -> dict:
    return json.loads((RESULTS_DIR / name / "summary.json").read_text())

# ---- from 04_training.ipynb ----
BASELINES = {
    "cnn": TrainConfig(model="cnn"),
    "vit_p4": TrainConfig(model="vit", model_kwargs={"patch_size": 4}),
}


def load_baselines(quick: bool = False, retrain: bool = False) -> Dict[str, nn.Module]:
    """The two baseline models of Notebook 04 (loaded, downloaded or trained)."""
    return {name: train_or_load(name, cfg, quick=quick, retrain=retrain)
            for name, cfg in BASELINES.items()}

# ---- from 04_training.ipynb ----
def plot_histories(names: Sequence[str], labels: Optional[Sequence[str]] = None) -> plt.Figure:
    """Loss and accuracy curves (online training vs validation) of saved runs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    for i, name in enumerate(names):
        h = load_history(name)
        lab = labels[i] if labels else name
        axes[0].plot(h.epoch, h.train_loss, "--", color=f"C{i}", label=f"{lab} train (online)")
        axes[0].plot(h.epoch, h.val_loss, "-", color=f"C{i}", label=f"{lab} validation")
        axes[1].plot(h.epoch, h.train_acc_online, "--", color=f"C{i}", label=f"{lab} train (online)")
        axes[1].plot(h.epoch, h.val_acc, "-", color=f"C{i}", label=f"{lab} validation")
    axes[0].set(xlabel="epoch", ylabel="cross-entropy", title="loss")
    axes[1].set(xlabel="epoch", ylabel="accuracy", title="accuracy")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return fig

# ---- from 05_inductive_bias.ipynb ----
def translate_right(images: torch.Tensor, pixels: int, fill: float = 0.0) -> torch.Tensor:
    """Shift [..., H, W] images right by `pixels`; vacated columns get `fill` (0.0 = black).
    No resizing; the columns pushed past the right edge are dropped."""
    width = images.shape[-1]
    if not 0 <= pixels <= width:
        raise ValueError(f"shift must be in [0, {width}]")
    out = torch.full_like(images, fill)
    out[..., pixels:] = images[..., :width - pixels]
    return out


def swap_permutation(swaps: int, seed: int, index: int, grid: int = 4) -> torch.Tensor:
    """Region permutation for one image: `swaps` disjoint pair swaps among grid*grid regions.

    perm[r] is the source region for destination r. The random order depends only on
    (seed, index), so stronger perturbations extend weaker ones (nested)."""
    n = grid * grid
    if not 0 <= 2 * swaps <= n:
        raise ValueError(f"swaps must be in [0, {n // 2}]")
    gen = torch.Generator().manual_seed(seed * 1_000_003 + index)
    order = torch.randperm(n, generator=gen)
    perm = torch.arange(n)
    for j in range(swaps):
        a, b = order[2 * j].item(), order[2 * j + 1].item()
        perm[a], perm[b] = b, a
    return perm


def shuffle_regions(images: torch.Tensor, swaps: int, seed: int = 123,
                    indices: Optional[torch.Tensor] = None, grid: int = 4) -> torch.Tensor:
    """Cut [b, c, H, W] images into grid x grid regions and apply `swaps` disjoint pairwise
    swaps per image. `indices` are the images' positions in their split (per-image seeds)."""
    b, c, h, w = images.shape
    if h % grid or w % grid:
        raise ValueError("image size must be divisible by grid")
    rh, rw = h // grid, w // grid
    if indices is None:
        indices = torch.arange(b)
    perms = torch.stack([swap_permutation(swaps, seed, int(i), grid) for i in indices])
    regions = images.reshape(b, c, grid, rh, grid, rw).permute(0, 2, 4, 1, 3, 5)
    regions = regions.reshape(b, grid * grid, c, rh, rw)
    shuffled = regions[torch.arange(b)[:, None], perms.to(images.device)]
    return shuffled.reshape(b, grid, grid, c, rh, rw).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)


@torch.no_grad()
def predict_under(model: nn.Module, loader: DataLoader,
                  fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Logits and labels (CPU) in eval mode, with fn(images, indices) applied to each batch."""
    dev = next(model.parameters()).device
    model.eval()
    logits, labels, offset = [], [], 0
    for x, y in loader:
        idx = torch.arange(offset, offset + x.size(0))
        offset += x.size(0)
        if fn is not None:
            x = fn(x, idx)
        logits.append(model(x.to(dev, non_blocking=True)).float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def accuracy_under(model: nn.Module, loader: DataLoader,
                   fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None) -> float:
    """Accuracy in eval mode with fn(images, indices) applied to every batch."""
    logits, labels = predict_under(model, loader, fn)
    return (logits.argmax(-1) == labels).float().mean().item()

# ---- from 05_inductive_bias.ipynb ----
def vit_token_grid(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Patch tokens after the final LayerNorm of a SmallViT, as a grid [b, dim, g, g]."""
    tokens = model.forward_tokens(model.embed_patches(x), return_all=True)[:, model.num_prefix:]
    b, n, d = tokens.shape
    return tokens.transpose(1, 2).reshape(b, d, model.grid, model.grid)


@torch.no_grad()
def equivariance_errors(feature_fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor,
                        shifts: Sequence[int], jump: int) -> Dict[str, List[float]]:
    """Relative error of f(shift(x)) against the shifted and the unshifted f(x).

    Fractional grid shifts s/jump use linear interpolation between feature columns."""
    f0 = feature_fn(x)
    g = f0.shape[-1]
    out = {"vs shifted features": [], "vs unshifted features": []}
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    for s in shifts:
        fs = feature_fn(translate_right(x, s))
        t = s / jump
        k, a = int(math.floor(t)), t - math.floor(t)
        cols = torch.arange(k + 1, g)
        expected = (1 - a) * f0[..., cols - k] + a * f0[..., cols - k - 1]
        out["vs shifted features"].append(rel(fs[..., cols], expected))
        out["vs unshifted features"].append(rel(fs[..., cols], f0[..., cols]))
    return out

# ---- from 05_inductive_bias.ipynb ----
ABLATIONS = {
    "vit_p4_nopos": TrainConfig(model="vit", model_kwargs={"patch_size": 4, "use_pos_embed": False}),
    "vit_p2": TrainConfig(model="vit", model_kwargs={"patch_size": 2}),
    "vit_p8": TrainConfig(model="vit", model_kwargs={"patch_size": 8}),
    "vit_p4_mean": TrainConfig(model="vit", model_kwargs={"patch_size": 4, "pool": "mean"}),
}

# ---- from 05_inductive_bias.ipynb ----
def run_table(runs: Dict[str, nn.Module], suffix: str = "") -> pd.DataFrame:
    """Final validation accuracy, cost and size of trained runs (from their saved logs)."""
    rows = []
    for name, m in runs.items():
        s = load_summary(name + suffix)
        tokens = (m.num_prefix + m.num_patches) if hasattr(m, "num_patches") else None
        rows.append({"run": name, "params": s["parameters"], "tokens": tokens,
                     "val acc (final)": s["final_val_acc"], "train min": s["train_minutes"],
                     "peak GPU MB": s["peak_gpu_mb"]})
    return pd.DataFrame(rows).set_index("run")

# ---- from 05_inductive_bias.ipynb ----
@torch.no_grad()
def mean_attention_distance(model: nn.Module, images: torch.Tensor, batch: int = 250) -> torch.Tensor:
    """[depth, heads] attention-weighted pixel distance between query and key patches
    (class token excluded, weights renormalized), averaged over queries and images."""
    dev = next(model.parameters()).device
    model.eval()
    g, p, pre = model.grid, model.patch_size, model.num_prefix
    rc = torch.stack(torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij"), -1)
    dist = (torch.cdist(rc.reshape(-1, 2).float(), rc.reshape(-1, 2).float()) * p).to(dev)
    heads = model.blocks[0].attn.heads
    total, n = torch.zeros(len(model.blocks), heads), 0
    for i in range(0, len(images), batch):
        x = images[i:i + batch].to(dev)
        model(x, save_attention=True)
        for layer, blk in enumerate(model.blocks):
            a = blk.attn.last_attn[:, :, pre:, pre:]
            a = a / a.sum(-1, keepdim=True)
            total[layer] += (a * dist).sum(-1).mean(-1).sum(0).cpu()
        n += x.size(0)
    for blk in model.blocks:
        blk.attn.last_attn = None
    return total / n


def uniform_attention_distance(model: nn.Module) -> float:
    """Mean distance between patch centres: the value for uniform attention."""
    g, p = model.grid, model.patch_size
    rc = torch.stack(torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij"), -1).reshape(-1, 2).float()
    return (torch.cdist(rc, rc) * p).mean().item()

# ---- from 05_inductive_bias.ipynb ----
class ShiftedPatchTokenizer(nn.Module):
    """Shifted Patch Tokenization (Lee et al., 2021): original + 4 diagonal half-patch shifts,
    concatenated on channels, patchified, LayerNorm, linear projection. Output [b, dim, g, g]."""

    def __init__(self, patch_size: int, dim: int, in_ch: int = 3):
        super().__init__()
        self.p, self.s = patch_size, max(1, patch_size // 2)
        self.norm = nn.LayerNorm(5 * in_ch * patch_size ** 2)
        self.proj = nn.Linear(5 * in_ch * patch_size ** 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        s = self.s
        xp = F.pad(x, (s, s, s, s))                      # zero padding (after standardization)
        shifted = [x] + [xp[..., s + dy:s + dy + h, s + dx:s + dx + w]
                         for dy, dx in [(-s, -s), (-s, s), (s, -s), (s, s)]]
        patches = img_to_patches(torch.cat(shifted, dim=1), self.p)    # [b, N, 15 p^2]
        tokens = self.proj(self.norm(patches))                         # [b, N, dim]
        g = h // self.p
        return tokens.transpose(1, 2).reshape(b, -1, g, g)


class LocalitySelfAttention(MultiHeadSelfAttention):
    """Locality Self-Attention (Lee et al., 2021): learnable temperature and diagonal masking."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__(dim, heads, dropout)
        self.temperature = nn.Parameter(torch.tensor(math.sqrt(self.head_dim)))

    def attention_scores(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        scores = q @ k.transpose(-2, -1) / self.temperature
        n = scores.size(-1)
        eye = torch.eye(n, dtype=torch.bool, device=scores.device)
        return scores.masked_fill(eye, float("-inf"))


@register_model("vit_spt_lsa")
class SPTLSAViT(SmallViT):
    """SmallViT with Shifted Patch Tokenization and Locality Self-Attention."""

    def __init__(self, **kwargs):
        super().__init__(attn_cls=LocalitySelfAttention, **kwargs)

    def make_patch_embed(self, patch_size: int, dim: int) -> nn.Module:
        return ShiftedPatchTokenizer(patch_size, dim)


@register_model("vit_convstem")
class ConvStemViT(SmallViT):
    """SmallViT whose patch embedding is a small convolutional stem (Xiao et al., 2021):
    log2(p) x [3x3 conv stride 2, BN, ReLU], then a 1x1 convolution to dim channels."""

    def make_patch_embed(self, patch_size: int, dim: int) -> nn.Module:
        n_down = int(round(math.log2(patch_size)))
        if 2 ** n_down != patch_size:
            raise ValueError("the convolutional stem needs a power-of-two patch size")
        layers, c_in = [], 3
        for i in range(n_down):
            c_out = dim // 2 ** (n_down - i)              # e.g. 48, 96 for dim 192, p 4
            layers += [nn.Conv2d(c_in, c_out, 3, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(c_out), nn.ReLU()]
            c_in = c_out
        layers.append(nn.Conv2d(c_in, dim, kernel_size=1))
        return nn.Sequential(*layers)


LOCALITY_VITS = {
    "vit_p4_spt_lsa": TrainConfig(model="vit_spt_lsa", model_kwargs={"patch_size": 4}),
    "vit_p4_convstem": TrainConfig(model="vit_convstem", model_kwargs={"patch_size": 4}),
}

# ---- from 06_interpretability.ipynb ----
def fixed_examples(n: int = 12, split: str = "val") -> Tuple[torch.Tensor, torch.Tensor]:
    """The first image of every class in the split, then the following images, up to n."""
    ds = make_eval_loader(split).dataset
    chosen, seen = [], set()
    for i in range(len(ds)):
        if ds[i][1] not in seen:
            seen.add(ds[i][1])
            chosen.append(i)
        if len(seen) == 10:
            break
    extra = [i for i in range(len(ds)) if i not in chosen][: max(0, n - len(chosen))]
    idx = (chosen + extra)[:n]
    return torch.stack([ds[i][0] for i in idx]), torch.tensor([ds[i][1] for i in idx])


def normalize01(m: torch.Tensor) -> np.ndarray:
    """Rescale a map to [0, 1] (a constant map becomes all zeros)."""
    m = m.detach().float().cpu()
    m = m - m.min()
    return (m / m.max()).numpy() if m.max() > 0 else m.numpy()


def show_maps(images: torch.Tensor, rows: Dict[str, Sequence[np.ndarray]],
              titles: Optional[Sequence[str]] = None, scale: float = 1.45,
              alpha: float = 0.55) -> plt.Figure:
    """First row: the images; then one row of heat-map overlays per entry of ``rows``."""
    n, r = len(images), 1 + len(rows)
    fig, axes = plt.subplots(r, n, figsize=(scale * n, scale * r * 1.05), squeeze=False)
    for j, img in enumerate(images):
        rgb = img.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy()
        axes[0, j].imshow(rgb)
        if titles is not None:
            axes[0, j].set_title(titles[j], fontsize=7)
        for i, (label, maps) in enumerate(rows.items(), start=1):
            axes[i, j].imshow(rgb)
            axes[i, j].imshow(maps[j], cmap="jet", alpha=alpha, vmin=0, vmax=1)
            if j == 0:
                axes[i, j].set_ylabel(label, fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig

# ---- from 06_interpretability.ipynb ----
def input_gradients(model: nn.Module, x: torch.Tensor, target: int) -> torch.Tensor:
    """Gradients of logit[target] w.r.t. a batch of inputs x [b,3,H,W] (eval mode)."""
    model.eval()
    x = x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        logits = model(x)
        (grad,) = torch.autograd.grad(logits[:, target].sum(), x)
    return grad


def gradient_map(model: nn.Module, image: torch.Tensor, target: int) -> np.ndarray:
    """Vanilla gradient saliency of one image [1,3,H,W]: max over channels of |gradient|."""
    return normalize01(input_gradients(model, image, target)[0].abs().amax(0))


def smoothgrad_map(model: nn.Module, image: torch.Tensor, target: int,
                   n: int = 32, sigma: float = 0.15, seed: int = 0) -> np.ndarray:
    """SmoothGrad: mean gradient over n noisy copies (noise std sigma, pixels in [0,1])."""
    gen = torch.Generator(device=image.device).manual_seed(seed)
    noise = torch.randn((n,) + tuple(image.shape[1:]), generator=gen, device=image.device) * sigma
    grad = input_gradients(model, image + noise, target).mean(0)
    return normalize01(grad.abs().amax(0))


def integrated_gradients(model: nn.Module, image: torch.Tensor, target: int,
                         steps: int = 32, baseline: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Integrated Gradients [3,H,W] with a midpoint Riemann sum (default baseline: black image)."""
    baseline = torch.zeros_like(image) if baseline is None else baseline
    alphas = (torch.arange(steps, device=image.device, dtype=image.dtype) + 0.5) / steps
    path = baseline + alphas.view(-1, 1, 1, 1) * (image - baseline)        # [steps,3,H,W]
    grads = input_gradients(model, path, target).mean(0)
    return ((image - baseline)[0] * grads).detach()


def ig_map(model: nn.Module, image: torch.Tensor, target: int) -> np.ndarray:
    return normalize01(integrated_gradients(model, image, target).abs().sum(0))

# ---- from 06_interpretability.ipynb ----
@torch.no_grad()
def occlusion_map(model: nn.Module, image: torch.Tensor, target: int, size: int = 8,
                  stride: int = 4, fill: Optional[Sequence[float]] = None) -> np.ndarray:
    """Mean drop in p(target) when an occluding square covers each pixel (clipped at 0)."""
    model.eval()
    h, w = image.shape[-2:]
    fill_t = torch.tensor(fill or CIFAR10_MEAN, device=image.device).view(1, 3, 1, 1)
    boxes = [(i, j) for i in range(0, h - size + 1, stride) for j in range(0, w - size + 1, stride)]
    batch = image.repeat(len(boxes), 1, 1, 1)
    for b, (i, j) in enumerate(boxes):
        batch[b, :, i:i + size, j:j + size] = fill_t[0]
    p0 = model(image).softmax(-1)[0, target]
    p = model(batch).softmax(-1)[:, target]
    heat, count = torch.zeros(h, w), torch.zeros(h, w)
    for (i, j), pb in zip(boxes, (p0 - p).cpu()):
        heat[i:i + size, j:j + size] += pb
        count[i:i + size, j:j + size] += 1
    return normalize01((heat / count).clamp(min=0))

# ---- from 06_interpretability.ipynb ----
def grad_cam(model: nn.Module, image: torch.Tensor, target: Optional[int] = None,
             layer: Optional[nn.Module] = None) -> Tuple[np.ndarray, int]:
    """Grad-CAM map [H,W] in [0,1] and the explained class, for one image [1,3,H,W].

    ``layer`` defaults to ``model.gradcam_layer()``. A layer with output [1,C,h,w] is a CNN
    feature map; an output [1,n,d] is treated as ViT tokens (prefix tokens are dropped and
    the patch tokens are arranged on the patch grid).
    """
    model.eval()
    layer = layer if layer is not None else model.gradcam_layer()
    store: Dict[str, torch.Tensor] = {}

    def hook(_module, _inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = model(image)
            k = int(logits.argmax(-1)) if target is None else int(target)
            model.zero_grad(set_to_none=True)
            logits[0, k].backward()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
    act, grad = store["act"].detach(), store["grad"].detach()
    if act.dim() == 4:                                        # CNN feature maps [1, C, h, w]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1, keepdim=True).relu()
    else:                                                     # ViT tokens [1, n, d]
        start = act.size(1) - model.num_patches
        a, g = act[:, start:], grad[:, start:]
        cam = (g.mean(dim=1, keepdim=True) * a).sum(-1).relu()
        cam = cam.reshape(1, 1, model.grid, model.grid)
    cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return normalize01(cam), k

# ---- from 06_interpretability.ipynb ----
@torch.no_grad()
def cls_attention(model: nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Attention of the class token to every patch, per block and head: [blocks, heads, g, g]."""
    model.eval()
    model(image, save_attention=True)
    maps = [blk.attn.last_attn[0, :, 0, model.num_prefix:] for blk in model.blocks]
    return torch.stack(maps).reshape(len(model.blocks), -1, model.grid, model.grid).cpu()

# ---- from 06_interpretability.ipynb ----
@torch.no_grad()
def attention_rollout(model: nn.Module, image: torch.Tensor,
                      discard_ratio: float = 0.0) -> Tuple[np.ndarray, int]:
    """Attention rollout map [H,W] in [0,1] and the predicted class, for one image [1,3,H,W]."""
    model.eval()
    logits = model(image, save_attention=True)
    joint = None
    for blk in model.blocks:
        a = blk.attn.last_attn[0].mean(dim=0)                   # [n, n], heads averaged
        if discard_ratio > 0:
            flat = a.flatten().clone()
            k = int(flat.numel() * discard_ratio)
            low = flat.topk(k, largest=False).indices
            flat[low[low != 0]] = 0                              # keep cls -> cls
            a = flat.view_as(a)
        a = a + torch.eye(a.size(-1), device=a.device)
        a = a / a.sum(dim=-1, keepdim=True)
        joint = a if joint is None else a @ joint
    start = model.num_prefix
    scores = joint[0, start:] if start == 1 else joint.mean(dim=0)  # class-token row (or mean)
    grid = scores.reshape(1, 1, model.grid, model.grid)
    heat = F.interpolate(grid, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return normalize01(heat), int(logits.argmax(-1))

# ---- from 06_interpretability.ipynb ----
def _as_tensor(m) -> torch.Tensor:
    return torch.as_tensor(np.asarray(m), dtype=torch.float64).flatten()


def spearman(a, b) -> float:
    """Spearman rank correlation of two maps (0 if either map is constant)."""
    ra = _as_tensor(a).argsort().argsort().double()
    rb = _as_tensor(b).argsort().argsort().double()
    if _as_tensor(a).std() == 0 or _as_tensor(b).std() == 0:
        return 0.0
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / torch.sqrt((ra ** 2).sum() * (rb ** 2).sum()))


def ssim(a, b, window: int = 7, sigma: float = 1.5, c1: float = 0.01 ** 2,
         c2: float = 0.03 ** 2) -> float:
    """Single-scale SSIM of two maps in [0,1] with a Gaussian window (valid positions only)."""
    a = torch.as_tensor(np.asarray(a), dtype=torch.float64)[None, None]
    b = torch.as_tensor(np.asarray(b), dtype=torch.float64)[None, None]
    coords = torch.arange(window, dtype=torch.float64) - (window - 1) / 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    kernel = (g[:, None] * g[None, :] / g.sum() ** 2)[None, None]
    mu_a, mu_b = F.conv2d(a, kernel), F.conv2d(b, kernel)
    var_a = F.conv2d(a * a, kernel) - mu_a ** 2
    var_b = F.conv2d(b * b, kernel) - mu_b ** 2
    cov = F.conv2d(a * b, kernel) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(s.mean())


def topk_iou(a, b, frac: float = 0.2) -> float:
    """Intersection over union of the top-`frac` pixels of two maps."""
    a, b = _as_tensor(a), _as_tensor(b)
    k = max(1, int(frac * a.numel()))
    ma = torch.zeros_like(a, dtype=torch.bool)
    mb = torch.zeros_like(b, dtype=torch.bool)
    ma[a.topk(k).indices] = True
    mb[b.topk(k).indices] = True
    return float((ma & mb).sum() / (ma | mb).sum())


def map_similarity(maps_a: Sequence, maps_b: Sequence) -> Dict[str, float]:
    """Mean Spearman, SSIM and top-20% IoU over pairs of maps."""
    return {"spearman": float(np.mean([spearman(x, y) for x, y in zip(maps_a, maps_b)])),
            "ssim": float(np.mean([ssim(x, y) for x, y in zip(maps_a, maps_b)])),
            "top20_iou": float(np.mean([topk_iou(x, y) for x, y in zip(maps_a, maps_b)]))}

# ---- from 06_interpretability.ipynb ----
@torch.no_grad()
def randomize_module(model: nn.Module, module_name: str, seed: int = 0) -> nn.Module:
    """A deep copy of `model` with submodule `module_name` re-initialized (in place in the copy).

    Layers are reset with their default PyTorch initialization; in a SmallViT, linear layers
    use the ViT initialization (truncated normal, std 0.02, zero bias) as in training.
    BatchNorm layers also reset their running statistics.
    """
    new = copy.deepcopy(model)
    target = new.get_submodule(module_name)
    devices = list(range(torch.cuda.device_count()))
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for m in target.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
            if isinstance(new, SmallViT) and isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
    return new.eval()

# ---- from 06_interpretability.ipynb ----
def center_gram(K: torch.Tensor) -> torch.Tensor:
    """H K H with H = I - 11^T / n."""
    return K - K.mean(dim=0, keepdim=True) - K.mean(dim=1, keepdim=True) + K.mean()


def cka(K: torch.Tensor, L: torch.Tensor) -> float:
    """CKA of two Gram matrices (the 1/(n-1)^2 factors cancel)."""
    Kc, Lc = center_gram(K.double()), center_gram(L.double())
    return float((Kc * Lc).sum() / torch.sqrt((Kc * Kc).sum() * (Lc * Lc).sum()))


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Linear CKA of activations X [n, ...] and Y [n, ...] (flattened per example)."""
    X, Y = X.flatten(1).double(), Y.flatten(1).double()
    return cka(X @ X.T, Y @ Y.T)


@torch.no_grad()
def layer_grams(model: nn.Module, layer_names: Sequence[str], loader: DataLoader) -> Dict[str, torch.Tensor]:
    """Linear Gram matrices [n, n] of the flattened outputs of the named layers."""
    model.eval()
    dev = next(model.parameters()).device
    named = dict(model.named_modules())
    feats: Dict[str, list] = {n: [] for n in layer_names}
    hooks = [named[n].register_forward_hook(
        lambda _m, _i, out, n=n: feats[n].append(out.flatten(1).half().cpu())) for n in layer_names]
    try:
        for x, _ in loader:
            model(x.to(dev))
    finally:
        for h in hooks:
            h.remove()
    grams = {}
    for n in layer_names:
        X = torch.cat(feats[n]).to(dev).float()
        grams[n] = (X @ X.T).double().cpu()
        feats[n] = None
    return grams

# ---- from 07_error_analysis_robustness.ipynb ----
@torch.no_grad()
def predict_tensor(model: nn.Module, images: torch.Tensor, batch_size: int = 500) -> torch.Tensor:
    """Logits (on the CPU) of a model in eval mode for a tensor of raw images [n, 3, H, W]."""
    dev = next(model.parameters()).device
    model.eval()
    return torch.cat([model(images[i:i + batch_size].to(dev)).float().cpu()
                      for i in range(0, len(images), batch_size)])


def load_split_tensors(split: str, max_samples: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """All images and labels of the 'val' or 'test' split as two tensors (fixed order)."""
    xs, ys = zip(*make_eval_loader(split, max_samples=max_samples))
    return torch.cat(xs), torch.cat(ys)

# ---- from 07_error_analysis_robustness.ipynb ----
def confusion_matrix(pred: torch.Tensor, labels: torch.Tensor, k: int = 10) -> torch.Tensor:
    """Counts [k, k]: rows = true class, columns = predicted class."""
    return torch.bincount(labels * k + pred, minlength=k * k).reshape(k, k)


def plot_confusion(cm: torch.Tensor, ax: plt.Axes, title: str) -> None:
    """Row-normalized confusion matrix with percentages."""
    cmn = (cm / cm.sum(1, keepdim=True)).numpy()
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(cmn.shape[0]):
        for j in range(cmn.shape[1]):
            ax.text(j, i, f"{100 * cmn[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(10))
    ax.set_xticklabels(CIFAR10_CLASSES, rotation=60, fontsize=8)
    ax.set_yticks(range(10))
    ax.set_yticklabels(CIFAR10_CLASSES, fontsize=8)
    ax.set(xlabel="predicted", ylabel="true", title=title)

# ---- from 07_error_analysis_robustness.ipynb ----
def top_confident_errors(logits: torch.Tensor, labels: torch.Tensor, k: int = 30) -> torch.Tensor:
    """Indices of the k wrong predictions with the highest max-softmax probability."""
    probs = logits.softmax(-1)
    conf, pred = probs.max(-1)
    wrong = (pred != labels).nonzero().flatten()
    return wrong[conf[wrong].argsort(descending=True)[:k]]

# ---- from 07_error_analysis_robustness.ipynb ----
def expected_calibration_error(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15
                               ) -> Tuple[float, Dict[str, np.ndarray]]:
    """ECE with equal-width confidence bins; also returns per-bin accuracy, confidence, counts."""
    conf, pred = probs.max(-1)
    correct = (pred == labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    bin_id = torch.bucketize(conf, edges[1:-1], right=True)
    counts = torch.bincount(bin_id, minlength=n_bins).float()
    acc = torch.bincount(bin_id, weights=correct, minlength=n_bins) / counts.clamp(min=1)
    avg_conf = torch.bincount(bin_id, weights=conf, minlength=n_bins) / counts.clamp(min=1)
    ece = ((counts / len(labels)) * (acc - avg_conf).abs()).sum().item()
    return ece, {"acc": acc.numpy(), "conf": avg_conf.numpy(), "count": counts.numpy(),
                 "edges": edges.numpy()}


def reliability_diagram(probs: torch.Tensor, labels: torch.Tensor, ax: plt.Axes, title: str,
                        n_bins: int = 15) -> float:
    """Bar plot of per-bin accuracy against confidence; returns the ECE."""
    ece, b = expected_calibration_error(probs, labels, n_bins)
    centers = (b["edges"][:-1] + b["edges"][1:]) / 2
    width = 1 / n_bins
    mask = b["count"] > 0
    ax.bar(centers[mask], b["acc"][mask], width=width, edgecolor="k", alpha=0.8, label="accuracy")
    ax.bar(centers[mask], (b["conf"] - b["acc"])[mask], bottom=b["acc"][mask], width=width,
           color="C3", alpha=0.35, edgecolor="C3", label="gap to confidence")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="confidence", ylabel="accuracy", xlim=(0, 1), ylim=(0, 1),
           title=f"{title}\nECE = {100 * ece:.2f}%")
    ax.legend(fontsize=7, loc="upper left")
    return ece

# ---- from 07_error_analysis_robustness.ipynb ----
def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 100) -> float:
    """Temperature T minimizing the NLL of softmax(logits / T); fit on held-out data."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().item()

# ---- from 07_error_analysis_robustness.ipynb ----
def corrupt_gaussian_noise(x: torch.Tensor, severity: int, seed: int = 0) -> torch.Tensor:
    sigma = [0.04, 0.06, 0.08, 0.09, 0.10][severity - 1]
    g = torch.Generator(device=x.device).manual_seed(seed)
    return (x + sigma * torch.randn(x.shape, generator=g, device=x.device)).clamp(0, 1)


def gaussian_kernel1d(sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def corrupt_gaussian_blur(x: torch.Tensor, severity: int) -> torch.Tensor:
    sigma = [0.4, 0.6, 0.7, 0.8, 1.0][severity - 1]
    k = gaussian_kernel1d(sigma).to(x.device)
    r, c = len(k) // 2, x.size(1)
    y = F.pad(x, (r, r, 0, 0), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)      # horizontal
    y = F.pad(y, (0, 0, r, r), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)      # vertical
    return y.clamp(0, 1)


def corrupt_contrast(x: torch.Tensor, severity: int) -> torch.Tensor:
    c = [0.75, 0.5, 0.4, 0.3, 0.15][severity - 1]
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return (mean + c * (x - mean)).clamp(0, 1)


def corrupt_brightness(x: torch.Tensor, severity: int) -> torch.Tensor:
    c = [0.05, 0.1, 0.15, 0.2, 0.3][severity - 1]
    return (x + c).clamp(0, 1)


def corrupt_jpeg(x: torch.Tensor, severity: int) -> torch.Tensor:
    from torchvision.io import decode_jpeg, encode_jpeg
    q = [80, 65, 58, 50, 40][severity - 1]
    out = []
    for img in x.cpu():
        data = encode_jpeg((img * 255).round().to(torch.uint8), quality=q)
        out.append(decode_jpeg(data).float() / 255)
    return torch.stack(out).to(x.device)


def corrupt_pixelate(x: torch.Tensor, severity: int) -> torch.Tensor:
    c = [0.95, 0.9, 0.85, 0.75, 0.65][severity - 1]
    h, w = x.shape[-2:]
    small = F.interpolate(x, size=(int(h * c), int(w * c)), mode="area")
    return F.interpolate(small, size=(h, w), mode="nearest")


CORRUPTIONS: Dict[str, Callable[[torch.Tensor, int], torch.Tensor]] = {
    "gaussian noise": corrupt_gaussian_noise, "gaussian blur": corrupt_gaussian_blur,
    "contrast": corrupt_contrast, "brightness": corrupt_brightness,
    "jpeg": corrupt_jpeg, "pixelate": corrupt_pixelate,
}

# ---- from 07_error_analysis_robustness.ipynb ----
def fourier_filter(images: torch.Tensor, radius: float, kind: str = "low") -> torch.Tensor:
    """Keep spatial frequencies within ('low') or outside ('high') a radius around the zero
    frequency (per channel, centred spectrum). Output is real and not clipped."""
    h, w = images.shape[-2:]
    fy = torch.arange(h, device=images.device) - h // 2
    fx = torch.arange(w, device=images.device) - w // 2
    dist = torch.sqrt(fy[:, None].float() ** 2 + fx[None, :].float() ** 2)
    mask = (dist <= radius) if kind == "low" else (dist > radius)
    spec = torch.fft.fftshift(torch.fft.fft2(images), dim=(-2, -1))
    out = torch.fft.ifft2(torch.fft.ifftshift(spec * mask, dim=(-2, -1)))
    return out.real

# ---- from 07_error_analysis_robustness.ipynb ----
def fourier_basis(h: int, w: int, u: int, v: int) -> torch.Tensor:
    """Unit-L2-norm real 2-D sinusoid for centred frequency (u, v) on an h x w grid."""
    spec = torch.zeros(h, w, dtype=torch.complex64)
    spec[(u + h // 2) % h, (v + w // 2) % w] = 1.0
    basis = torch.fft.ifft2(torch.fft.ifftshift(spec)).real
    return basis / basis.norm()


@torch.no_grad()
def fourier_sensitivity(model: nn.Module, images: torch.Tensor, labels: torch.Tensor,
                        eps: float = 4.0, step: int = 2, seed: int = 0) -> np.ndarray:
    """Error rate when adding eps * (+/-) Fourier basis images, on a grid of centred frequencies."""
    h, w = images.shape[-2:]
    freqs = list(range(-h // 2, h // 2, step))
    g = torch.Generator().manual_seed(seed)
    signs = (torch.randint(0, 2, (len(images), 3, 1, 1), generator=g) * 2 - 1).float().to(images.device)
    err = np.zeros((len(freqs), len(freqs)))
    for i, u in enumerate(freqs):
        for j, v in enumerate(freqs):
            basis = fourier_basis(h, w, u, v).to(images.device)
            x = (images + eps * signs * basis).clamp(0, 1)
            err[i, j] = (predict_tensor(model, x).argmax(-1) != labels).float().mean().item()
    return err

# ---- from 08_scale_pretraining.ipynb ----
SCALING_SIZES = (2_500, 5_000, 11_250, 22_500)
SCALING = {
    f"{prefix}_n{n}": replace(cfg, subset=n)
    for n in SCALING_SIZES
    for prefix, cfg in [("cnn", BASELINES["cnn"]), ("vit_p4", BASELINES["vit_p4"])]
}

# ---- from 08_scale_pretraining.ipynb ----
EQUAL_STEPS = {
    f"{prefix}_n5000_steps": replace(cfg, subset=5_000, epochs=270, warmup_epochs=18.0)
    for prefix, cfg in [("cnn", BASELINES["cnn"]), ("vit_p4", BASELINES["vit_p4"])]
}

# ---- from 08_scale_pretraining.ipynb ----
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PretrainedClassifier(nn.Module):
    """A torchvision ImageNet model for raw [0,1] CIFAR images: resize -> ImageNet
    normalization -> backbone -> new num_classes head. The only imported architectures
    in the tutorial (pre-trained weights require the implementation that produced them)."""

    def __init__(self, arch: str, num_classes: int = 10, pretrained: bool = True,
                 size: int = 224):
        super().__init__()
        self.arch, self.size = arch, size
        self.normalize = Normalize(IMAGENET_MEAN, IMAGENET_STD)
        tvm = torchvision.models
        if arch == "resnet18":
            net = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None,
                                progress=False)
            net.fc = nn.Linear(net.fc.in_features, num_classes)
        elif arch == "vit_b_16":
            net = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None,
                                progress=False)
            net.heads.head = nn.Linear(net.heads.head.in_features, num_classes)
        else:
            raise ValueError(f"unknown arch {arch!r}")
        self.net = net

    def prepare(self, x: torch.Tensor) -> torch.Tensor:
        """Raw [b,3,32,32] in [0,1] -> [b,3,size,size], ImageNet-standardized."""
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return self.normalize(x)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Penultimate features (the input of the classification head)."""
        n, x = self.net, self.prepare(x)
        if self.arch == "resnet18":
            x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
            return torch.flatten(n.avgpool(x), 1)
        x = n._process_input(x)                                   # patch embedding
        x = torch.cat([n.class_token.expand(x.size(0), -1, -1), x], dim=1)
        return n.encoder(x)[:, 0]                                 # pos. embedding, blocks, LN

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.prepare(x))


@register_model("resnet18_pretrained")
class PretrainedResNet18(PretrainedClassifier):
    def __init__(self, **kwargs):
        super().__init__("resnet18", **kwargs)


@register_model("vitb16_pretrained")
class PretrainedViTB16(PretrainedClassifier):
    def __init__(self, **kwargs):
        super().__init__("vit_b_16", **kwargs)

# ---- from 08_scale_pretraining.ipynb ----
FINETUNE = {
    "resnet18_ft": TrainConfig(model="resnet18_pretrained", epochs=3, batch_size=128, lr=1e-4,
                               weight_decay=0.0, warmup_epochs=0.3, amp=True),
    "vitb16_ft": TrainConfig(model="vitb16_pretrained", epochs=3, batch_size=64, lr=3e-5,
                             weight_decay=0.0, warmup_epochs=0.3, amp=True),
}

# ---- from 08_scale_pretraining.ipynb ----
@torch.no_grad()
def extract_features(model: nn.Module, loader: DataLoader, amp: bool = True
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Penultimate features (model.embed) and labels of a loader, eval mode, on the CPU."""
    dev = next(model.parameters()).device
    model.eval()
    feats, labels = [], []
    for x, y in loader:
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
            feats.append(model.embed(x.to(dev, non_blocking=True)).float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def fit_linear_probe(train_x: torch.Tensor, train_y: torch.Tensor, val_x: torch.Tensor,
                     val_y: torch.Tensor, epochs: int = 100, lr: float = 1e-3,
                     weight_decay: float = 1e-4, batch_size: int = 1024, seed: int = 0
                     ) -> Dict[str, float]:
    """Multinomial logistic regression on standardized frozen features."""
    torch.manual_seed(seed)
    dev = get_device()
    mu, sd = train_x.mean(0), train_x.std(0) + 1e-6
    tx, vx = ((train_x - mu) / sd).to(dev), ((val_x - mu) / sd).to(dev)
    ty, vy = train_y.to(dev), val_y.to(dev)
    probe = nn.Linear(tx.size(1), int(ty.max()) + 1).to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        for idx in torch.randperm(tx.size(0), device=dev).split(batch_size):
            loss = F.cross_entropy(probe(tx[idx]), ty[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return {"train acc": (probe(tx).argmax(-1) == ty).float().mean().item(),
                "val acc": (probe(vx).argmax(-1) == vy).float().mean().item()}
