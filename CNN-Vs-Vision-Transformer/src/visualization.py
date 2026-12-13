"""All figures of the study (matplotlib only).

Visual conventions, identical in every figure:

* each model keeps one colour everywhere (ResNet-50 blue, ViT-B/16 orange, the
  extensions in a fixed order after them), and every chart with two or more
  models has a legend or direct labels, so colour is never the only cue;
* hairline grids, no top/right spines, numbers printed only where they matter;
* confusion matrices use a single-hue blue scale; the difference between two
  models uses a diverging scale in the two models' colours around neutral grey;
* saliency maps use a perceptually uniform heat scale with a colour bar.

Every ``plot_*`` function shows its figure and, if ``save_path`` is given,
also writes it as a PNG.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm, TwoSlopeNorm
from matplotlib.lines import Line2D

from .config import CIFAR10_CLASSES

# ----------------------------------------------------------------------------- palette
INK = "#191919"          # primary text
INK_2 = "#666666"        # secondary text, ticks
GRID = "#e7e7e7"         # gridlines
AXIS = "#c2c2c2"         # axes, connectors, background points
NEUTRAL = "#efefef"      # diverging midpoint
WRONG = "#dc3c3d"        # status colour for a wrong prediction (always paired with a cross)
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MODEL_ORDER = ("resnet50", "vit_b16", "efficientnet_b0", "deit_s16", "swin_t")
MODEL_COLORS = dict(zip(MODEL_ORDER, SERIES))
CHANNEL_COLORS = {"Red": "#ec4647", "Green": "#008a17", "Blue": "#257de0"}
BLUES = LinearSegmentedColormap.from_list(
    "study_blues", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                    "#2370cd", "#1757ac", "#0e3d7e"])
HEAT = "inferno"

METRICS = (("accuracy", "Accuracy"), ("precision_macro", "Precision"),
           ("recall_macro", "Recall"), ("f1_macro", "F1-score"))


def set_style() -> None:
    """Matplotlib defaults used by every figure of the project."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10, "text.color": INK,
        "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 9, "axes.titlecolor": INK,
        "axes.labelsize": 9.5, "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2.0, "lines.markersize": 6,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "figure.titlesize": 12.5, "figure.titleweight": "bold",
    })


set_style()


# ----------------------------------------------------------------------------- helpers
def model_color(key: str) -> str:
    return MODEL_COLORS.get(key, INK_2)


def model_label(key: str) -> str:
    from .models import MODEL_SPECS
    return MODEL_SPECS[key].display_name if key in MODEL_SPECS else key


def _finish(fig, save_path=None, show: bool = True) -> None:
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def _suptitle(fig, text: str) -> None:
    """Figure title, left-aligned like the axes titles."""
    fig.suptitle(text, x=0.01, ha="left")


def _image_axis(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _to_hwc(img) -> np.ndarray:
    """(3, H, W) tensor/array in [0, 1] or (H, W, 3) uint8 -> float (H, W, 3) in [0, 1]."""
    if hasattr(img, "detach"):
        img = img.detach().cpu().numpy()
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = img.transpose(1, 2, 0)
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    return np.clip(img.astype(np.float32), 0.0, 1.0)


def _upsample(img_hwc: np.ndarray, size: int = 224) -> np.ndarray:
    """Bilinear upsampling for display (the same resize the models use)."""
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(img_hwc)).permute(2, 0, 1)[None].float()
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t[0].permute(1, 2, 0).clamp(0, 1).numpy()


def _fmt(v: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if abs(v) >= 100:
        return f"{v:,.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _model_legend(fig, keys: Sequence[str], lines: bool = True, loc: str = "outside upper center",
                  **kw) -> None:
    """Legend with one entry per model (a line+dot key for line charts, a dot for dot plots)."""
    handles = [Line2D([], [], color=model_color(k), marker="o", markersize=8 if not lines else 7,
                      linewidth=2 if lines else 0, linestyle="-" if lines else "none",
                      markeredgecolor="white", markeredgewidth=1.5) for k in keys]
    fig.legend(handles, [model_label(k) for k in keys], loc=loc, ncol=len(keys), **kw)


def _share(n: int, total: int) -> str:
    share = n / total
    return f"{share:.0%}" if share >= 0.01 or share == 0 else f"{share:.1%}"


# ============================================================================= EDA
def plot_class_distribution(split_counts: dict, class_names=CIFAR10_CLASSES,
                            save_path=None, show: bool = True) -> None:
    """Images per class in each split (one panel per split)."""
    n = len(split_counts)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n + 1.0, 3.6), sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    y = np.arange(len(class_names))
    for ax, (split, counts) in zip(axes, split_counts.items()):
        counts = np.asarray(counts)
        ax.barh(y, counts, height=0.55, color=SERIES[0])
        ax.set_title(f"{split}: {counts.sum():,} images", fontsize=10.5)
        ax.set_xlim(0, counts.max() * 1.25)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        if counts.min() == counts.max():
            ax.set_xlabel(f"images per class ({counts.max():,} each)")
        else:
            ax.set_xlabel("images per class")
            for yi, c in zip(y, counts):
                ax.annotate(f"{c:,}", (c, yi), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(class_names)
    axes[0].invert_yaxis()
    _suptitle(fig, "Class balance of the splits")
    _finish(fig, save_path, show)


def plot_image_grid(images, labels, class_names=CIFAR10_CLASSES, n_per_class: int = 8,
                    seed: int = 0, title: str = "Random training images per class",
                    save_path=None, show: bool = True) -> None:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    fig, axes = plt.subplots(len(class_names), n_per_class,
                             figsize=(0.95 * n_per_class + 1.0, 0.98 * len(class_names)),
                             layout="constrained")
    for c, name in enumerate(class_names):
        idx = rng.choice(np.flatnonzero(labels == c), n_per_class, replace=False)
        for j, i in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(_to_hwc(images[i]), interpolation="nearest")
            _image_axis(ax)
        axes[c, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9.5, color=INK)
    _suptitle(fig, title)
    _finish(fig, save_path, show)


def plot_class_means(images, labels, class_names=CIFAR10_CLASSES, save_path=None,
                     show: bool = True) -> None:
    """Average image of every class: colour and layout priors the models can exploit."""
    labels = np.asarray(labels)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.6), layout="constrained")
    for c, ax in enumerate(axes.flat):
        mean = images[labels == c].astype(np.float32).mean(0) / 255.0
        ax.imshow(np.clip(mean, 0, 1), interpolation="bilinear")
        ax.set_title(class_names[c], fontsize=10)
        _image_axis(ax)
    _suptitle(fig, "Mean image per class")
    _finish(fig, save_path, show)


def plot_channel_histograms(images, save_path=None, show: bool = True) -> dict:
    """Pixel-intensity distribution of each colour channel. Returns mean/std per channel."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0), sharey=True, layout="constrained")
    stats = {}
    x = np.arange(256)
    for c, (ax, (name, color)) in enumerate(zip(axes, CHANNEL_COLORS.items())):
        values = np.ascontiguousarray(images[..., c]).ravel()
        share = np.bincount(values, minlength=256) / values.size
        ax.fill_between(x, share, step="mid", color=color, alpha=0.12, linewidth=0)
        ax.plot(x, share, color=color, linewidth=1.6, drawstyle="steps-mid")
        mean, std = values.mean() / 255.0, values.std() / 255.0
        stats[name] = dict(mean=float(mean), std=float(std))
        ax.set_title(f"{name} channel", fontsize=10.5)
        ax.text(0.98, 0.95, f"mean {mean:.3f}\nstd {std:.3f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color=INK_2)
        ax.set_xlim(0, 255)
        ax.set_xlabel("pixel value")
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=1))
    axes[0].set_ylabel("share of pixels")
    _suptitle(fig, "Pixel intensity per channel (training set)")
    _finish(fig, save_path, show)
    return stats


def plot_pca_projection(images, labels, class_names=CIFAR10_CLASSES, n: int = 5000,
                        seed: int = 0, save_path=None, show: bool = True) -> float:
    """2-D PCA of raw pixels, one panel per class. Returns the explained variance."""
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    idx = rng.choice(len(images), size=min(n, len(images)), replace=False)
    X = images[idx].reshape(len(idx), -1).astype(np.float32) / 255.0
    y = labels[idx]
    pca = PCA(n_components=2, random_state=seed)
    Z = pca.fit_transform(X)
    explained = float(pca.explained_variance_ratio_.sum())
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.4), sharex=True, sharey=True, layout="constrained")
    for c, ax in enumerate(axes.flat):
        ax.scatter(Z[:, 0], Z[:, 1], s=2, color=AXIS, alpha=0.35, linewidths=0, rasterized=True)
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=4, color=SERIES[0], alpha=0.75, linewidths=0, rasterized=True)
        ax.set_title(class_names[c], fontsize=10)
        ax.tick_params(labelsize=8)
    fig.supxlabel("principal component 1", color=INK_2, fontsize=9.5)
    fig.supylabel("principal component 2", color=INK_2, fontsize=9.5)
    _suptitle(fig, f"Raw pixels projected to 2-D with PCA ({explained:.0%} of the variance); "
                   "each panel highlights one class")
    _finish(fig, save_path, show)
    return explained


def plot_augmentations(train_dataset, index: int, n: int = 7, seed: int = 0,
                       save_path=None, show: bool = True) -> None:
    """The training augmentation applied several times to one image."""
    import torch
    torch.manual_seed(seed)
    original = train_dataset.data[index]
    label = train_dataset.classes[train_dataset.targets[index]]
    fig, axes = plt.subplots(1, n + 1, figsize=(1.55 * (n + 1), 2.2), layout="constrained")
    axes[0].imshow(original, interpolation="nearest")
    axes[0].set_title("original", fontsize=9)
    for i, ax in enumerate(axes[1:], start=1):
        ax.imshow(_to_hwc(train_dataset[index][0]), interpolation="nearest")
        ax.set_title(f"augmented {i}", fontsize=9, color=INK_2)
    for ax in axes:
        _image_axis(ax)
    _suptitle(fig, f"Training augmentation on a '{label}': random crop (4 px padding) + horizontal flip")
    _finish(fig, save_path, show)


def plot_preprocessing_pipeline(image, adapters: dict, seed: int = 0, save_path=None,
                                show: bool = True) -> None:
    """One image through the full pipeline: augment (CPU) -> resize + normalise (GPU).

    ``adapters`` maps a model name to its ``models.InputAdapter``.
    """
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from .dataset import train_transform

    torch.manual_seed(seed)
    aug = train_transform()(Image.fromarray(np.asarray(image)))
    up = F.interpolate(aug[None], size=(224, 224), mode="bilinear", align_corners=False)[0]
    panels = [("1. original\n32x32", image, "nearest"),
              ("2. crop + flip (CPU)\n32x32", aug, "nearest"),
              ("3. resize (GPU)\n224x224", up, "bilinear")]
    with torch.no_grad():
        for name, adapter in adapters.items():
            z = adapter.cpu()(aug[None])[0].contiguous()
            lo, hi = float(z.min()), float(z.max())
            panels.append((f"4. normalise for {name}\nvalues in [{lo:.1f}, {hi:.1f}]",
                           (z - lo) / (hi - lo + 1e-8), "bilinear"))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.35 * len(panels), 2.9), layout="constrained")
    for ax, (title, img, interp) in zip(axes, panels):
        ax.imshow(_to_hwc(img), interpolation=interp)
        ax.set_title(title, fontsize=9, loc="center")
        _image_axis(ax)
    _suptitle(fig, "Preprocessing pipeline (normalised panels are rescaled for display)")
    _finish(fig, save_path, show)


# ============================================================================= training
def plot_training_curves(histories: dict, title: Optional[str] = None, save_path=None,
                         show: bool = True) -> None:
    """Loss and accuracy per epoch. ``histories`` maps model key -> history DataFrame."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    handles, names, epochs = [], [], set()
    for key, h in histories.items():
        if h is None or len(h) == 0:
            continue
        epochs.update(int(e) for e in h["epoch"])
        color, name = model_color(key), model_label(key)
        val = h.dropna(subset=["val_acc"])
        marker = dict(marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        ax_loss.plot(h["epoch"], h["train_loss"], color=color, alpha=0.4, linewidth=1.8, **marker)
        ax_loss.plot(val["epoch"], val["val_loss"], color=color, **marker)
        ax_acc.plot(h["epoch"], 100 * h["train_acc"], color=color, alpha=0.4, linewidth=1.8, **marker)
        ax_acc.plot(val["epoch"], 100 * val["val_acc"], color=color, **marker)
        if len(val):
            best = val.loc[val["val_acc"].idxmax()]
            ax_acc.annotate(f"{100 * best['val_acc']:.2f}%", (best["epoch"], 100 * best["val_acc"]),
                            xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5)
        handles += [Line2D([], [], color=color, **marker),
                    Line2D([], [], color=color, alpha=0.4, linewidth=1.8, **marker)]
        names += [f"{name}: validation", f"{name}: train"]
    ax_loss.set_title("Loss")
    ax_loss.set_ylabel("cross-entropy (label smoothing 0.1)")
    ax_acc.set_title("Accuracy")
    ax_acc.set_ylabel("accuracy (%)")
    for ax in (ax_loss, ax_acc):
        ax.set_xlabel("epoch")
        if 0 < len(epochs) <= 15:
            ax.set_xticks(sorted(epochs))
        else:
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        ax.margins(x=0.06, y=0.14)
    fig.legend(handles, names, loc="outside lower center" if title else "outside upper center",
               ncol=min(4, len(names)))
    if title:
        _suptitle(fig, title)
    _finish(fig, save_path, show)


# ============================================================================= confusion matrices
def _cm_percent(cm) -> np.ndarray:
    cm = np.asarray(cm, dtype=float)
    return 100.0 * cm / np.maximum(cm.sum(1, keepdims=True), 1)


def _draw_cm(ax, pct, class_names, title):
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=100)
    im = ax.imshow(pct, cmap=BLUES, norm=norm)
    n = len(class_names)
    ax.set_xticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            v = pct[i, j]
            if v < 0.5 and i != j:
                continue
            text = "100" if v >= 99.95 else f"{v:.1f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5,
                    color="white" if norm(v) > 0.6 else INK)
    return im


def _cm_colorbar(fig, im, ax):
    cb = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.02)
    cb.set_ticks([0, 1, 5, 10, 25, 50, 100])
    cb.set_label("% of the true class (square-root scale)", color=INK_2)
    cb.outline.set_visible(False)


def plot_confusion_matrix(cm, class_names=CIFAR10_CLASSES, title: str = "Confusion matrix",
                          save_path=None, show: bool = True) -> None:
    """Row-normalised confusion matrix (each row sums to 100 %)."""
    fig, ax = plt.subplots(figsize=(6.8, 5.8), layout="constrained")
    im = _draw_cm(ax, _cm_percent(cm), class_names, title)
    _cm_colorbar(fig, im, ax)
    _finish(fig, save_path, show)


def plot_confusion_matrices(cms: dict, class_names=CIFAR10_CLASSES, save_path=None,
                            show: bool = True) -> None:
    """Confusion matrices of several models side by side (shared scale)."""
    keys = list(cms)
    fig, axes = plt.subplots(1, len(keys), figsize=(5.9 * len(keys) + 0.9, 5.5), layout="constrained")
    axes = np.atleast_1d(axes)
    im = None
    for ax, key in zip(axes, keys):
        im = _draw_cm(ax, _cm_percent(cms[key]), class_names, model_label(key))
    _cm_colorbar(fig, im, list(axes))
    _suptitle(fig, "Confusion matrices (row-normalised, %)")
    _finish(fig, save_path, show)


def plot_confusion_difference(cm_a, cm_b, key_a: str, key_b: str, class_names=CIFAR10_CLASSES,
                              save_path=None, show: bool = True) -> np.ndarray:
    """Cell-by-cell difference of two row-normalised confusion matrices (B - A, in pp)."""
    diff = _cm_percent(cm_b) - _cm_percent(cm_a)
    limit = max(1.0, float(np.abs(diff).max()))
    cmap = LinearSegmentedColormap.from_list("diff", [model_color(key_a), NEUTRAL, model_color(key_b)])
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    name_a, name_b = model_label(key_a), model_label(key_b)
    fig, ax = plt.subplots(figsize=(6.9, 6.0), layout="constrained")
    im = ax.imshow(diff, cmap=cmap, norm=norm)
    n = len(class_names)
    ax.set_xticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(n):
        for j in range(n):
            d = diff[i, j]
            if abs(d) >= 0.5:
                ax.text(j, i, f"{d:+.1f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(norm(d) - 0.5) > 0.36 else INK)
    ax.set_title(f"{name_b} minus {name_a} (percentage points)")
    cb = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.02)
    cb.set_label(f"more for {name_a}   <-  0  ->   more for {name_b}", color=INK_2)
    cb.outline.set_visible(False)
    fig.text(0.01, -0.02, "Diagonal: difference in per-class recall.  Off-diagonal: which model makes "
             "that confusion more often.  Cells under 0.5 pp are left blank.",
             fontsize=8.5, color=INK_2)
    _finish(fig, save_path, show)
    return diff


# ============================================================================= comparison charts
def plot_metric_comparison(records: list, save_path=None, show: bool = True) -> None:
    """Dot plot of accuracy / precision / recall / F1 (macro) for each model."""
    n = len(records)
    offsets = np.linspace(-0.16, 0.16, n) if n > 1 else np.zeros(1)
    y = np.arange(len(METRICS))
    values = np.array([[100 * r[m] for m, _ in METRICS] for r in records])
    fig, ax = plt.subplots(figsize=(8.2, 1.0 + 0.75 * len(METRICS)), layout="constrained")
    for k, r in enumerate(records):
        ax.scatter(values[k], y + offsets[k], s=70, color=model_color(r["model"]),
                   edgecolor="white", linewidth=1.5, zorder=3)
        for v, yy in zip(values[k], y + offsets[k]):
            ax.annotate(f"{v:.2f}%", (v, yy), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8.5, annotation_clip=False)
    lo, hi = values.min(), values.max()
    pad = max(0.4, 0.25 * (hi - lo))
    ax.set_xlim(max(0.0, lo - pad), min(100.0, hi + pad))
    ax.set_yticks(y)
    ax.set_yticklabels([label for _, label in METRICS])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("test set (%); precision, recall and F1 are macro-averaged over the 10 classes")
    _model_legend(fig, [r["model"] for r in records], lines=False)
    ax.set_title("Classification performance")
    _finish(fig, save_path, show)


def plot_per_class_scores(records: list, metric: str = "f1", class_names=CIFAR10_CLASSES,
                          save_path=None, show: bool = True) -> None:
    """Per-class score of each model, hardest classes on top (dumbbell chart)."""
    data = np.array([[100 * r["per_class"][c][metric] for c in class_names] for r in records])
    order = np.argsort(data.mean(0))
    y = np.arange(len(class_names))
    fig, ax = plt.subplots(figsize=(7.8, 4.9), layout="constrained")
    for j, c in enumerate(order):
        ax.plot([data[:, c].min(), data[:, c].max()], [j, j], color=AXIS, linewidth=2, zorder=1)
    for k, r in enumerate(records):
        ax.scatter(data[k, order], y, s=64, color=model_color(r["model"]), edgecolor="white",
                   linewidth=1.5, zorder=3)
    if len(records) >= 2:  # label the class where the two first models differ most
        gaps = data[1] - data[0]
        c = int(np.argmax(np.abs(gaps)))
        j = int(np.flatnonzero(order == c)[0])
        ax.annotate(f"{gaps[c]:+.1f} pp", (data[:, c].max(), j), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels([class_names[c] for c in order])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    label = {"f1": "F1-score", "precision": "precision", "recall": "recall"}.get(metric, metric)
    ax.set_xlabel(f"per-class {label} (%)")
    ax.set_title(f"Per-class {label}, hardest classes first")
    _model_legend(fig, [r["model"] for r in records], lines=False)
    _finish(fig, save_path, show)


def plot_efficiency(records: list, save_path=None, show: bool = True) -> None:
    """Parameters, FLOPs, latency and throughput side by side."""
    panels = (("params_m", "Parameters", "millions", "lower is better"),
              ("gflops", "Compute", "GFLOPs per image", "lower is better"),
              ("latency_ms", "Latency", "ms per image (batch 1)", "lower is better"),
              ("throughput_img_s", "Throughput",
               f"images / s (batch {records[0].get('timing_batch_size', '?')})", "higher is better"))
    x = np.arange(len(records))
    colors = [model_color(r["model"]) for r in records]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.7), layout="constrained")
    for ax, (key, title, unit, better) in zip(axes, panels):
        vals = [float(r.get(key) or 0.0) for r in records]
        ax.bar(x, vals, width=0.22, color=colors)
        for xi, v in zip(x, vals):
            ax.annotate(_fmt(v), (xi, v), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([r["display_name"] for r in records], fontsize=9)
        ax.set_xlim(-0.6, len(records) - 0.4)
        ax.set_ylim(0, max(vals + [1e-9]) * 1.2)
        ax.set_title(title, pad=17)
        ax.text(0, 1.02, better, transform=ax.transAxes, fontsize=8.5, color=INK_2, va="bottom")
        ax.set_ylabel(unit)
        ax.grid(axis="x", visible=False)
    device = records[0].get("timing_device", "")
    amp = " with fp16" if records[0].get("timing_amp") else ""
    _suptitle(fig, f"Model cost and speed (timed on {device}{amp})")
    _finish(fig, save_path, show)


def plot_accuracy_vs_cost(records: list, x_key: str = "latency_ms", save_path=None,
                          show: bool = True) -> None:
    """Each model as a point: speed on x, accuracy on y; labelled directly."""
    xlabels = {"latency_ms": "latency, ms per image (batch 1); lower is better",
               "gflops": "GFLOPs per image; lower is better",
               "params_m": "parameters (millions); lower is better"}
    fig, ax = plt.subplots(figsize=(6.8, 4.3), layout="constrained")
    xs = [float(r.get(x_key) or 0) for r in records]
    ys = [100 * r["accuracy"] for r in records]
    for r, xv, yv in zip(records, xs, ys):
        ax.scatter(xv, yv, s=90, color=model_color(r["model"]), edgecolor="white", linewidth=2, zorder=3)
        flops = f" | {r['gflops']:.1f} GFLOPs" if r.get("gflops") else ""
        ax.annotate(f"{r['display_name']}  {yv:.2f}%\n{r['params_m']:.1f}M params{flops}", (xv, yv),
                    xytext=(10, 0), textcoords="offset points", va="center", fontsize=8.5,
                    annotation_clip=False)
    xpad = (max(xs) - min(xs)) * 0.25 + max(xs) * 0.1
    ypad = max(0.3, (max(ys) - min(ys)) * 0.4)
    ax.set_xlim(max(0, min(xs) - xpad), max(xs) + 2.2 * xpad)
    ax.set_ylim(min(ys) - ypad, max(ys) + ypad)
    ax.set_xlabel(xlabels.get(x_key, x_key))
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Accuracy vs. cost")
    _finish(fig, save_path, show)


# ============================================================================= robustness
def plot_robustness(df, save_path=None, show: bool = True) -> None:
    """Accuracy vs. corruption severity, one panel per corruption."""
    from .experiments import CORRUPTION_LABELS
    corruptions = [c for c in dict.fromkeys(df["corruption"]) if c != "clean"]
    models = list(dict.fromkeys(df["model"]))
    clean = df[df["corruption"] == "clean"].set_index("model")["accuracy"]
    ncols = 3
    nrows = math.ceil(len(corruptions) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.2 * nrows + 0.6), sharex=True,
                             sharey=True, layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax, corruption in zip(axes, corruptions):
        for m in models:
            d = df[(df["model"] == m) & (df["corruption"] == corruption)].sort_values("severity")
            xs = [0] + d["severity"].tolist()
            ys = [100 * clean[m]] + (100 * d["accuracy"]).tolist()
            ax.plot(xs, ys, color=model_color(m), marker="o", markersize=5.5,
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.set_title(CORRUPTION_LABELS.get(corruption, corruption), fontsize=10.5)
        ax.set_xticks(range(6))
        ax.set_xticklabels(["clean", "1", "2", "3", "4", "5"])
    for ax in axes[len(corruptions):]:
        ax.set_visible(False)
    for ax in axes[max(0, len(corruptions) - ncols):len(corruptions)]:
        ax.set_xlabel("severity")
        ax.xaxis.set_tick_params(labelbottom=True)
    fig.supylabel("accuracy (%)", color=INK_2, fontsize=9.5)
    _model_legend(fig, models, loc="outside lower center")
    _suptitle(fig, "Robustness to common corruptions (CIFAR-10-C-style, applied at 32x32)")
    _finish(fig, save_path, show)


def plot_fgsm(df, save_path=None, show: bool = True) -> None:
    """Accuracy under white-box FGSM attacks of growing strength."""
    models = list(dict.fromkeys(df["model"]))
    fig, ax = plt.subplots(figsize=(6.8, 4.1), layout="constrained")
    eps = sorted(df["epsilon"].unique())
    for m in models:
        d = df[df["model"] == m].sort_values("epsilon")
        ax.plot(d["epsilon"] * 255, 100 * d["accuracy"], color=model_color(m), marker="o",
                markersize=6, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xticks([e * 255 for e in eps])
    ax.set_xticklabels([f"{e * 255:g}" for e in eps])
    ax.set_xlabel("perturbation budget epsilon (x / 255 per pixel)")
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("Adversarial robustness: FGSM, white-box")
    _model_legend(fig, models)
    _finish(fig, save_path, show)


# ============================================================================= data efficiency
def plot_data_efficiency(df, full_data: Optional[dict] = None, full_train_size: int = 45000,
                         save_path=None, show: bool = True) -> None:
    """Test accuracy vs. number of training images (log scale).

    ``full_data`` maps model key -> (n_train, accuracy) of the main full-data run,
    drawn as a hollow marker for reference.
    """
    models = list(dict.fromkeys(df["model"]))
    fig, ax = plt.subplots(figsize=(7.6, 4.5), layout="constrained")
    ticks = set()
    for m in models:
        d = df[df["model"] == m].sort_values("n_train")
        ax.plot(d["n_train"], 100 * d["test_acc"], color=model_color(m), marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5)
        ticks.update(d["n_train"].tolist())
        if full_data and m in full_data:
            n, acc = full_data[m]
            ax.scatter([n], [100 * acc], s=60, facecolor="white", edgecolor=model_color(m),
                       linewidth=2, zorder=4)
            ticks.add(n)
    ax.set_xscale("log")
    ticks = sorted(ticks)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{n:,}\n({_share(n, full_train_size)})" for n in ticks], fontsize=8.5)
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel("training images (log scale; share of the 45,000-image training split)")
    ax.set_ylabel("test accuracy (%)")
    steps = df["steps"].iloc[0] if "steps" in df else None
    ax.set_title("Data efficiency" + (f": every subset gets the same {steps} training steps" if steps else ""))
    handles = [Line2D([], [], color=model_color(m), marker="o", markersize=7, linewidth=2,
                      markeredgecolor="white", markeredgewidth=1.5) for m in models]
    names = [model_label(m) for m in models]
    if full_data:
        handles.append(Line2D([], [], color=INK_2, marker="o", markersize=7, linestyle="none",
                              markerfacecolor="white", markeredgewidth=2))
        names.append("full training set (main run, reference)")
    fig.legend(handles, names, loc="outside upper center", ncol=len(names))
    _finish(fig, save_path, show)


# ============================================================================= explainability
def plot_explanations(images, rows: list, labels, class_names=CIFAR10_CLASSES, alpha: float = 0.55,
                      title: Optional[str] = None, save_path=None, show: bool = True) -> None:
    """Input images (top row) and one row of heat-maps per method.

    ``rows``: list of dicts with ``title``, ``heatmaps`` (N, H, W) in [0, 1] and
    ``pred`` (N,) predicted labels.
    """
    labels = np.asarray(labels)
    n, r = len(images), 1 + len(rows)
    fig, axes = plt.subplots(r, n, figsize=(1.72 * n + 1.3, 1.85 * r + 0.5), layout="constrained",
                             squeeze=False)
    for j in range(n):
        img = _upsample(_to_hwc(images[j]), 224)
        axes[0, j].imshow(img)
        axes[0, j].set_title(class_names[labels[j]], fontsize=9, loc="center")
        _image_axis(axes[0, j])
        for i, row in enumerate(rows, start=1):
            ax = axes[i, j]
            heat = np.asarray(row["heatmaps"][j])
            ax.imshow(img)
            ax.imshow(heat, cmap=HEAT, alpha=alpha, vmin=0, vmax=1,
                      extent=(-0.5, img.shape[1] - 0.5, img.shape[0] - 0.5, -0.5))
            pred = int(row["pred"][j])
            ok = pred == labels[j]
            ax.set_title(("✓ " if ok else "✗ ") + class_names[pred], fontsize=8.5,
                         color=INK if ok else WRONG, loc="center")
            _image_axis(ax)
    axes[0, 0].set_ylabel("input\n(true class)", fontsize=9, color=INK)
    for i, row in enumerate(rows, start=1):
        axes[i, 0].set_ylabel(row["title"], fontsize=9, color=INK)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=HEAT), ax=axes[1:, :],
                      shrink=0.7, pad=0.01)
    cb.set_label("relevance (per image)", color=INK_2)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["low", "high"])
    cb.outline.set_visible(False)
    _suptitle(fig, title or "What each model looks at (titles: prediction, ✓ correct / ✗ wrong)")
    _finish(fig, save_path, show)


def plot_misclassified(images, y_true, y_pred, probs, class_names=CIFAR10_CLASSES, n: int = 16,
                       title: Optional[str] = None, save_path=None, show: bool = True) -> None:
    """The model's most confident mistakes."""
    y_true, y_pred, probs = np.asarray(y_true), np.asarray(y_pred), np.asarray(probs)
    wrong = np.flatnonzero(y_true != y_pred)
    if len(wrong) == 0:
        print("No misclassified images.")
        return
    confidence = probs[wrong, y_pred[wrong]]
    pick = wrong[np.argsort(-confidence)[:n]]
    cols = min(8, len(pick))
    rows = math.ceil(len(pick) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(1.65 * cols, 1.95 * rows + 0.5),
                             layout="constrained", squeeze=False)
    for ax in axes.flat:
        _image_axis(ax)
        ax.set_visible(False)
    for ax, i in zip(axes.flat, pick):
        ax.set_visible(True)
        ax.imshow(_upsample(_to_hwc(images[i]), 96))
        ax.set_title(f"{class_names[y_true[i]]} -> {class_names[y_pred[i]]}\n"
                     f"{probs[i, y_pred[i]]:.0%} confident", fontsize=8, loc="center")
    _suptitle(fig, title or "Most confident mistakes (true -> predicted)")
    _finish(fig, save_path, show)


# ============================================================================= ViT internals
def plot_patch_grid(image, patch_size: int = 16, img_size: int = 224, save_path=None,
                    show: bool = True) -> None:
    """How ViT-B/16 sees an image: a grid of 16x16 patches, each becoming one token."""
    img = _upsample(_to_hwc(image), img_size)
    g = img_size // patch_size
    gap = 3
    side = g * patch_size + (g - 1) * gap
    canvas = np.ones((side, side, 3), dtype=np.float32)
    for r in range(g):
        for c in range(g):
            canvas[r * (patch_size + gap): r * (patch_size + gap) + patch_size,
                   c * (patch_size + gap): c * (patch_size + gap) + patch_size] = \
                img[r * patch_size:(r + 1) * patch_size, c * patch_size:(c + 1) * patch_size]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 5.4), layout="constrained")
    ax1.imshow(img)
    for k in range(1, g):
        ax1.axhline(k * patch_size - 0.5, color="white", linewidth=0.9)
        ax1.axvline(k * patch_size - 0.5, color="white", linewidth=0.9)
    _image_axis(ax1)
    ax1.set_title(f"{img_size}x{img_size} input, {g}x{g} = {g * g} patches", fontsize=10.5)
    ax2.imshow(canvas)
    _image_axis(ax2)
    ax2.set_title(f"each patch -> {patch_size}x{patch_size}x3 = {patch_size * patch_size * 3} "
                  "values -> linear projection -> 1 token", fontsize=10.5)
    _suptitle(fig, f"Patch embedding: the image becomes a sequence of {g * g} tokens (+1 [CLS] token)")
    _finish(fig, save_path, show)


def plot_position_embedding_similarity(pos_embed, grid_size=(14, 14), num_prefix_tokens: int = 1,
                                       save_path=None, show: bool = True) -> None:
    """Cosine similarity between learned position embeddings (cf. Dosovitskiy et al., Fig. 7).

    Tile (r, c) shows how similar the embedding of patch (r, c) is to the
    embedding of every other patch position.
    """
    import torch
    import torch.nn.functional as F
    pe = torch.as_tensor(pos_embed).detach().float().cpu()
    pe = pe.reshape(-1, pe.shape[-1])[num_prefix_tokens:]
    pe = F.normalize(pe, dim=-1)
    sim = (pe @ pe.T).numpy()
    gh, gw = grid_size
    gap = 1
    canvas = np.full((gh * (gh + gap) - gap, gw * (gw + gap) - gap), np.nan)
    for r in range(gh):
        for c in range(gw):
            canvas[r * (gh + gap): r * (gh + gap) + gh, c * (gw + gap): c * (gw + gap) + gw] = \
                sim[r * gw + c].reshape(gh, gw)
    cmap = BLUES.copy()
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(6.6, 6.0), layout="constrained")
    im = ax.imshow(canvas, cmap=cmap, vmin=float(np.nanmin(sim)), vmax=1.0)
    centres = [k * (gh + gap) + (gh - 1) / 2 for k in range(gh)]
    ax.set_xticks(centres)
    ax.set_xticklabels(range(1, gw + 1), fontsize=7.5)
    ax.set_yticks(centres)
    ax.set_yticklabels(range(1, gh + 1), fontsize=7.5)
    ax.set_xlabel("input patch column")
    ax.set_ylabel("input patch row")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("cosine similarity", color=INK_2)
    cb.outline.set_visible(False)
    ax.set_title("Position-embedding similarity")
    _finish(fig, save_path, show)
