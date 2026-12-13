"""Comparative experiments (roadmap step 6).

* **Robustness to common corruptions** - six CIFAR-10-C-style corruptions at
  five severities. Each corrupted test set is generated once and fed to every
  model, so all models see exactly the same images.
* **Adversarial robustness** - white-box FGSM at several perturbation budgets.
* **Data efficiency** - fine-tune on class-balanced 1 % / 5 % / 10 % / 25 %
  subsets with the same number of optimisation steps per run.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .config import ProjectPaths, get_config
from .dataset import build_dataloaders
from .evaluate import predict
from .models import build_model
from .train import fit
from .utils import autocast, format_duration, set_seed

# Severity parameters 1-5. Values follow CIFAR-10-C (Hendrycks & Dietterich,
# ICLR 2019) where the corruption exists there; occlusion is added because
# ViTs are reported to be unusually robust to it (Naseer et al., NeurIPS 2021).
CORRUPTIONS = {
    "gaussian_noise": (0.04, 0.06, 0.08, 0.09, 0.10),   # noise std
    "gaussian_blur": (0.4, 0.6, 0.7, 0.8, 1.0),         # kernel sigma, pixels
    "contrast": (0.75, 0.5, 0.4, 0.3, 0.15),            # contrast factor
    "brightness": (0.05, 0.1, 0.15, 0.2, 0.3),          # added brightness
    "pixelate": (0.95, 0.9, 0.85, 0.75, 0.65),          # downsampling factor
    "occlusion": (0.05, 0.10, 0.20, 0.30, 0.40),        # share of the image hidden by a grey square
}
CORRUPTION_LABELS = {
    "gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur", "contrast": "Contrast",
    "brightness": "Brightness", "pixelate": "Pixelate", "occlusion": "Occlusion (grey square)",
}


# --------------------------------------------------------------------------- #
# Corruptions (all operate on (B, 3, H, W) tensors in [0, 1])
# --------------------------------------------------------------------------- #
def gaussian_blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernel = torch.exp(-x ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    c = images.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    vertical = kernel.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    out = F.conv2d(F.pad(images, (radius, radius, 0, 0), mode="reflect"), horizontal, groups=c)
    out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode="reflect"), vertical, groups=c)
    return out.clamp(0, 1)


def corrupt(images: torch.Tensor, name: str, value: float,
            generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Apply one corruption with severity parameter ``value``."""
    if name == "gaussian_noise":
        noise = torch.randn(images.shape, generator=generator, device=images.device) * value
        return (images + noise).clamp(0, 1)
    if name == "gaussian_blur":
        return gaussian_blur(images, value)
    if name == "contrast":
        mean = images.mean(dim=(2, 3), keepdim=True)
        return ((images - mean) * value + mean).clamp(0, 1)
    if name == "brightness":
        return (images + value).clamp(0, 1)
    if name == "pixelate":
        h, w = images.shape[-2:]
        small = F.interpolate(images, size=(max(1, int(h * value)), max(1, int(w * value))), mode="area")
        return F.interpolate(small, size=(h, w), mode="nearest")
    if name == "occlusion":
        b, _, h, w = images.shape
        side = max(1, int(round(h * math.sqrt(value))))
        top = torch.randint(0, h - side + 1, (b,), generator=generator, device=images.device)
        left = torch.randint(0, w - side + 1, (b,), generator=generator, device=images.device)
        rows = torch.arange(h, device=images.device).view(1, h, 1)
        cols = torch.arange(w, device=images.device).view(1, 1, w)
        mask = ((rows >= top.view(b, 1, 1)) & (rows < (top + side).view(b, 1, 1)) &
                (cols >= left.view(b, 1, 1)) & (cols < (left + side).view(b, 1, 1)))
        return torch.where(mask.unsqueeze(1), torch.full_like(images, 0.5), images)
    raise ValueError(f"Unknown corruption {name!r}; choose from {list(CORRUPTIONS)}")


@torch.no_grad()
def accuracy_on_tensor(model, images: torch.Tensor, labels: torch.Tensor, batch_size: int = 256,
                       amp: bool = True) -> float:
    """Accuracy of ``model`` on an in-memory image tensor."""
    device = next(model.parameters()).device
    model.eval()
    correct = 0
    for i in range(0, len(images), batch_size):
        x = images[i:i + batch_size].to(device, non_blocking=True)
        y = labels[i:i + batch_size].to(device, non_blocking=True)
        with autocast(device, amp):
            correct += (model(x).argmax(1) == y).sum().item()
    return correct / len(images)


def evaluate_corruptions(models: dict, images: torch.Tensor, labels: torch.Tensor,
                         corruptions: Optional[dict] = None, seed: int = 0, batch_size: int = 256,
                         amp: bool = True) -> pd.DataFrame:
    """Accuracy of every model on clean and corrupted copies of ``images``.

    Returns a long table: model, corruption, severity (0 = clean), value, accuracy.
    """
    corruptions = corruptions or CORRUPTIONS
    device = next(next(iter(models.values())).parameters()).device
    images, labels = images.to(device), labels.to(device)
    rows = [dict(model=key, corruption="clean", severity=0, value=0.0,
                 accuracy=accuracy_on_tensor(m, images, labels, batch_size, amp))
            for key, m in models.items()]
    total = sum(len(v) for v in corruptions.values())
    with tqdm(total=total, desc="corruptions") as pbar:
        for c_idx, (name, values) in enumerate(corruptions.items()):
            for severity, value in enumerate(values, start=1):
                generator = torch.Generator(device=device).manual_seed(seed + 100 * c_idx + severity)
                corrupted = corrupt(images, name, value, generator)
                for key, model in models.items():
                    rows.append(dict(model=key, corruption=name, severity=severity, value=value,
                                     accuracy=accuracy_on_tensor(model, corrupted, labels, batch_size, amp)))
                pbar.update(1)
    return pd.DataFrame(rows)


def summarise_corruptions(df: pd.DataFrame) -> pd.DataFrame:
    """Per model: clean accuracy, mean corrupted accuracy and their ratio, plus per-corruption means."""
    clean = df[df["corruption"] == "clean"].set_index("model")["accuracy"]
    corrupted = df[df["corruption"] != "clean"]
    per_corruption = corrupted.pivot_table(index="model", columns="corruption", values="accuracy",
                                           aggfunc="mean")
    per_corruption = per_corruption[[c for c in CORRUPTIONS if c in per_corruption.columns]]
    out = pd.DataFrame({"clean": clean, "mean corrupted": corrupted.groupby("model")["accuracy"].mean()})
    out["relative robustness"] = out["mean corrupted"] / out["clean"]
    out = out.join(per_corruption.rename(columns=CORRUPTION_LABELS))
    return out.loc[list(dict.fromkeys(df["model"]))]


def fgsm_accuracy(models: dict, images: torch.Tensor, labels: torch.Tensor, epsilons,
                  batch_size: int = 32) -> pd.DataFrame:
    """Accuracy under the Fast Gradient Sign Method (Goodfellow et al., 2015).

    x_adv = clip(x + eps * sign(grad_x loss), 0, 1), computed in full precision
    on the 32x32 image (the model then upsamples it). The gradient is computed
    once per batch and reused for every epsilon.
    """
    rows = []
    for key, model in models.items():
        device = next(model.parameters()).device
        model.eval()
        correct = np.zeros(len(epsilons), dtype=np.int64)
        for i in tqdm(range(0, len(images), batch_size), desc=f"FGSM {key}", leave=False):
            x = images[i:i + batch_size].to(device).requires_grad_(True)
            y = labels[i:i + batch_size].to(device)
            loss = F.cross_entropy(model(x), y)
            grad, = torch.autograd.grad(loss, x)
            sign = grad.sign()
            with torch.no_grad():
                for k, eps in enumerate(epsilons):
                    x_adv = (x + eps * sign).clamp(0, 1)
                    correct[k] += (model(x_adv).argmax(1) == y).sum().item()
        rows += [dict(model=key, epsilon=float(eps), accuracy=correct[k] / len(images))
                 for k, eps in enumerate(epsilons)]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Data efficiency
# --------------------------------------------------------------------------- #
def _share(fraction: float) -> str:
    return f"{fraction:.0%}" if fraction >= 0.01 else f"{fraction:.1%}"


def run_data_efficiency(model_names, fractions, paths: ProjectPaths, device, budget_steps: int = 400,
                        val_samples: Optional[int] = 1000, test_samples: Optional[int] = None,
                        force: bool = False, **overrides) -> pd.DataFrame:
    """Fine-tune each model on class-balanced subsets of the training split.

    Every run gets the same number of optimisation steps (``budget_steps``),
    so only the amount of data changes. Results are appended to
    ``results/metrics/data_efficiency.csv`` after each run; runs already in
    the file are skipped (``force=True`` re-runs them).
    """
    csv_path = paths.metrics / "data_efficiency.csv"
    done = pd.read_csv(csv_path) if csv_path.exists() and not force else pd.DataFrame()
    if force and csv_path.exists():
        csv_path.unlink()

    for key in model_names:
        for fraction in fractions:
            if len(done) and ((done["model"] == key) & np.isclose(done["fraction"], fraction)).any():
                print(f"{key} @ {_share(fraction)}: already in {csv_path.name}, skipping")
                continue
            cfg = get_config(key, train_fraction=fraction, max_val_samples=val_samples,
                             max_test_samples=test_samples, save_checkpoints=False, resume=False,
                             eval_every=0, **overrides)
            data = build_dataloaders(cfg, paths.data)
            steps_per_epoch = len(data.train)
            cfg = replace(cfg, epochs=max(1, math.ceil(budget_steps / steps_per_epoch)),
                          max_steps=budget_steps)
            set_seed(cfg.seed)
            model = build_model(key, pretrained=cfg.pretrained, arch=cfg.arch).to(device)
            print(f"{key} @ {_share(fraction)}: {len(data.train_indices):,} images, "
                  f"{budget_steps} steps ({cfg.epochs} epochs)")
            result = fit(model, data, cfg, paths=None, verbose=False)
            preds = predict(model, data.test, device, cfg.amp, verbose=False)
            test_acc = float((preds["y_true"] == preds["y_pred"]).mean())
            row = dict(model=key, fraction=fraction, n_train=len(data.train_indices),
                       epochs=cfg.epochs, steps=result.steps, val_acc=result.best_val_acc,
                       test_acc=test_acc, n_test=len(preds["y_true"]), train_time_s=result.train_time_s)
            print(f"    test accuracy {test_acc:.2%}  ({format_duration(result.train_time_s)})")
            pd.DataFrame([row]).to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)
            del model, data
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return pd.read_csv(csv_path)
