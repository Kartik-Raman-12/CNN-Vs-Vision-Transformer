"""CIFAR-10 loading, augmentation and the train / validation / test split.

Preprocessing is split into two stages so that it runs fast on Colab's two
CPU cores:

1. **CPU, at the native 32x32 resolution** (this module): random crop with
   4-pixel padding, random horizontal flip, conversion to a [0, 1] tensor.
2. **GPU, inside the model** (``models.InputAdapter``): resize to 224x224 and
   normalise with the statistics the backbone was pretrained with.

Cropping with 4 px of padding before upsampling is the same augmentation as
cropping with 28 px of padding after upsampling to 224, but it moves 49x fewer
pixels through the data loader. Keeping images in [0, 1] until they reach the
model also lets the robustness and explainability code work in pixel space.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .config import CIFAR10_CLASSES, TrainConfig


def train_transform() -> transforms.Compose:
    """Augmentation used for training (applied at 32x32)."""
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])


def eval_transform() -> transforms.Compose:
    """Deterministic transform for validation / test."""
    return transforms.Compose([transforms.ToTensor()])


def load_cifar10(data_dir, download: bool = True):
    """Return ``(train_aug, train_eval, test)`` CIFAR-10 datasets.

    ``train_aug`` and ``train_eval`` hold the same 50,000 training images (the
    pixel array is shared, not copied) with augmentation on and off - the
    validation split is drawn from the training images but must not be
    augmented.
    """
    train_aug = datasets.CIFAR10(str(data_dir), train=True, download=download,
                                 transform=train_transform())
    train_eval = copy.copy(train_aug)
    train_eval.transform = eval_transform()
    test = datasets.CIFAR10(str(data_dir), train=False, download=download,
                            transform=eval_transform())
    return train_aug, train_eval, test


def cifar10_arrays(data_dir, download: bool = True) -> dict:
    """Raw uint8 arrays (N, 32, 32, 3) and integer labels, for EDA."""
    train = datasets.CIFAR10(str(data_dir), train=True, download=download)
    test = datasets.CIFAR10(str(data_dir), train=False, download=download)
    return dict(
        train_images=train.data, train_labels=np.asarray(train.targets),
        test_images=test.data, test_labels=np.asarray(test.targets),
    )


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def split_train_val(targets, val_size: int = 5000, seed: int = 42):
    """Stratified hold-out: ``val_size / n_classes`` images per class go to validation."""
    targets = np.asarray(targets)
    classes = np.unique(targets)
    per_class = val_size // len(classes)
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in classes:
        idx = rng.permutation(np.flatnonzero(targets == c))
        val_idx.append(idx[:per_class])
        train_idx.append(idx[per_class:])
    return np.sort(np.concatenate(train_idx)), np.sort(np.concatenate(val_idx))


def stratified_subset(indices, targets, fraction: Optional[float] = None,
                      n: Optional[int] = None, seed: int = 0) -> np.ndarray:
    """Class-balanced subset of ``indices`` (give either ``fraction`` or ``n``).

    Classes keep their proportions; when they don't divide evenly the remainder
    goes to the classes with the largest fractional share.
    """
    indices = np.asarray(indices)
    targets = np.asarray(targets)
    if n is None:
        if fraction is None:
            raise ValueError("Give either fraction or n")
        n = int(round(len(indices) * fraction))
    n = int(min(max(n, 1), len(indices)))
    if n == len(indices):
        return np.sort(indices)

    sub_targets = targets[indices]
    classes, counts = np.unique(sub_targets, return_counts=True)
    exact = n * counts / counts.sum()
    take = np.floor(exact).astype(int)
    remainder = n - take.sum()
    if remainder > 0:
        take[np.argsort(-(exact - take))[:remainder]] += 1

    rng = np.random.default_rng(seed)
    chosen = [rng.permutation(indices[sub_targets == c])[:k] for c, k in zip(classes, take)]
    return np.sort(np.concatenate(chosen))


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
@dataclass
class DataBundle:
    """The three loaders plus the exact image indices they use."""

    train: DataLoader
    val: DataLoader
    test: DataLoader
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    classes: tuple = CIFAR10_CLASSES

    def summary(self) -> dict:
        return {
            "train images": len(self.train_indices),
            "validation images": len(self.val_indices),
            "test images": len(self.test_indices),
            "train batches / epoch": len(self.train),
            "batch size": self.train.batch_size,
        }


def build_dataloaders(cfg: TrainConfig, data_dir, download: bool = True,
                      eval_batch_size: Optional[int] = None) -> DataBundle:
    """Train / validation / test loaders for a ``TrainConfig``.

    * validation = a stratified 5,000-image hold-out from the training set
      (used for model selection; the test set is only used for final numbers);
    * ``cfg.train_fraction`` / ``cfg.max_*_samples`` take class-balanced subsets.
    """
    train_aug, train_eval, test = load_cifar10(data_dir, download)
    targets = np.asarray(train_aug.targets)
    test_targets = np.asarray(test.targets)

    train_idx, val_idx = split_train_val(targets, cfg.val_size, cfg.seed)
    if cfg.train_fraction < 1.0:
        train_idx = stratified_subset(train_idx, targets, fraction=cfg.train_fraction, seed=cfg.seed)
    if cfg.max_train_samples:
        train_idx = stratified_subset(train_idx, targets, n=cfg.max_train_samples, seed=cfg.seed)
    if cfg.max_val_samples:
        val_idx = stratified_subset(val_idx, targets, n=cfg.max_val_samples, seed=cfg.seed)
    test_idx = np.arange(len(test))
    if cfg.max_test_samples:
        test_idx = stratified_subset(test_idx, test_targets, n=cfg.max_test_samples, seed=cfg.seed)

    pin = torch.cuda.is_available()
    workers = cfg.num_workers
    eval_bs = eval_batch_size or 2 * cfg.batch_size
    generator = torch.Generator().manual_seed(cfg.seed)

    train_loader = DataLoader(
        Subset(train_aug, train_idx), batch_size=cfg.batch_size, shuffle=True,
        drop_last=len(train_idx) > cfg.batch_size,  # avoid a 1-image BatchNorm batch
        num_workers=workers, pin_memory=pin, persistent_workers=workers > 0,
        generator=generator,
    )
    val_loader = DataLoader(Subset(train_eval, val_idx), batch_size=eval_bs, shuffle=False,
                            num_workers=workers, pin_memory=pin)
    test_loader = DataLoader(Subset(test, test_idx), batch_size=eval_bs, shuffle=False,
                             num_workers=workers, pin_memory=pin)
    return DataBundle(train_loader, val_loader, test_loader, train_idx, val_idx, test_idx)


def load_test_subset(data_dir, n: Optional[int] = None, seed: int = 0):
    """Class-balanced test images as one tensor ``(n, 3, 32, 32)`` in [0, 1].

    Used by the robustness experiments, which corrupt the whole subset once
    and feed exactly the same corrupted images to every model.
    """
    test = datasets.CIFAR10(str(data_dir), train=False, download=True)
    targets = np.asarray(test.targets)
    idx = np.arange(len(targets))
    if n is not None and n < len(idx):
        idx = stratified_subset(idx, targets, n=n, seed=seed)
    images = torch.from_numpy(test.data[idx]).permute(0, 3, 1, 2).float().div_(255)
    labels = torch.from_numpy(targets[idx]).long()
    return images, labels, idx
