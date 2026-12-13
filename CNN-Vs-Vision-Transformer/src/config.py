"""Project-wide configuration.

Everything you might want to change between runs is defined here:

* where the project lives and where results go (``ProjectPaths``),
* CIFAR-10 metadata,
* the fine-tuning recipe (``TrainConfig``) and its per-model defaults,
* the sizes of the comparative experiments (full run vs. quick run).

The notebooks import these defaults and expose the most useful knobs as Colab
form fields, so you rarely need to edit this file directly.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Optional

PROJECT_NAME = "CNN-Vs-Vision-Transformer"

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
NUM_CLASSES = len(CIFAR10_CLASSES)

# The two models compared in the study (keys of ``models.MODEL_SPECS``).
CNN_MODEL = "resnet50"
VIT_MODEL = "vit_b16"


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ProjectPaths:
    """Folder layout of the project (mirrors the repository structure).

    Quick runs write to ``results/quick_run`` and ``checkpoints/quick_run`` so a
    pipeline check never overwrites the results of a full run.
    """

    root: Path
    quick_run: bool = False

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def checkpoints(self) -> Path:
        base = self.root / "checkpoints"
        return base / "quick_run" if self.quick_run else base

    @property
    def results(self) -> Path:
        base = self.root / "results"
        return base / "quick_run" if self.quick_run else base

    @property
    def graphs(self) -> Path:
        return self.results / "graphs"

    @property
    def confusion_matrices(self) -> Path:
        return self.results / "confusion_matrices"

    @property
    def metrics(self) -> Path:
        return self.results / "metrics"

    def create(self) -> "ProjectPaths":
        for folder in (self.data, self.checkpoints, self.graphs,
                       self.confusion_matrices, self.metrics):
            folder.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(project_dir, quick_run: bool = False) -> ProjectPaths:
    """Return the project's folders, creating any that are missing."""
    return ProjectPaths(Path(project_dir).expanduser().resolve(), quick_run).create()


# --------------------------------------------------------------------------- #
# Fine-tuning recipe
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    """Fine-tuning recipe, shared by every model so the comparison is fair.

    It follows the fine-tuning protocols of the original ViT (Dosovitskiy et
    al., 2021) and BiT (Kolesnikov et al., 2020) papers: SGD with momentum,
    cosine learning-rate decay after a linear warm-up, gradient clipping at
    norm 1 and no weight decay. Only the learning rate is set per architecture
    (see ``DEFAULT_CONFIGS``).
    """

    model_name: str = CNN_MODEL
    arch: Optional[str] = None          # override the pretrained checkpoint (see models.MODEL_SPECS)
    pretrained: bool = True

    # optimisation
    epochs: int = 5
    max_steps: Optional[int] = None     # stop after this many optimiser steps (data-efficiency runs)
    batch_size: int = 64
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05          # fraction of all steps used for the linear warm-up
    label_smoothing: float = 0.1
    grad_clip: Optional[float] = 1.0
    amp: bool = True                    # mixed precision (fp16) on GPU

    # data
    val_size: int = 5000                # stratified hold-out taken from the 50k training images
    train_fraction: float = 1.0         # < 1.0 -> class-balanced subset (data-efficiency study)
    max_train_samples: Optional[int] = None
    max_val_samples: Optional[int] = None
    max_test_samples: Optional[int] = None
    num_workers: int = 2
    seed: int = 42

    # bookkeeping
    eval_every: int = 1                 # validate every N epochs; 0 = only after the last epoch
    save_checkpoints: bool = True
    resume: bool = True                 # continue an interrupted run / skip a finished one

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_CONFIGS = {
    # The two models of the study
    "resnet50": TrainConfig(model_name="resnet50", lr=0.01),
    "vit_b16": TrainConfig(model_name="vit_b16", lr=0.003),
    # Extensions suggested in the project plan (same recipe)
    "efficientnet_b0": TrainConfig(model_name="efficientnet_b0", lr=0.01),
    "deit_s16": TrainConfig(model_name="deit_s16", lr=0.003),
    "swin_t": TrainConfig(model_name="swin_t", lr=0.003),
}

# A quick run checks the whole pipeline in a few minutes (1 epoch, small subsets).
QUICK_RUN_OVERRIDES = dict(epochs=1, max_train_samples=2000, max_val_samples=500,
                           max_test_samples=1000)


def get_config(model_name: str, quick_run: bool = False, **overrides) -> TrainConfig:
    """Default recipe for ``model_name`` with optional overrides."""
    if model_name not in DEFAULT_CONFIGS:
        raise KeyError(f"Unknown model '{model_name}'. Choose from {list(DEFAULT_CONFIGS)}")
    cfg = replace(DEFAULT_CONFIGS[model_name], **overrides)
    if quick_run:
        cfg = replace(cfg, **QUICK_RUN_OVERRIDES)
    return cfg


# --------------------------------------------------------------------------- #
# Sizes of the comparative experiments (notebook 04)
# --------------------------------------------------------------------------- #
EXPERIMENT_SETTINGS = {
    "full": dict(
        timing=dict(batch_size=64, n_warmup=10, n_iters=50),
        explain_images=8,
        robustness_images=2000,
        fgsm_images=1000,
        fgsm_epsilons=(0.0, 1 / 255, 2 / 255, 4 / 255, 8 / 255),
        data_fractions=(0.01, 0.05, 0.10, 0.25),
        data_steps=400,
        data_val_samples=1000,
        data_test_samples=None,
    ),
    "quick": dict(
        timing=dict(batch_size=16, n_warmup=3, n_iters=10),
        explain_images=4,
        robustness_images=256,
        fgsm_images=128,
        fgsm_epsilons=(0.0, 2 / 255, 8 / 255),
        data_fractions=(0.01, 0.05),
        data_steps=30,
        data_val_samples=200,
        data_test_samples=1000,
    ),
}


def experiment_settings(quick_run: bool = False) -> dict:
    """Settings for the experiments; a fresh copy you can edit freely."""
    return copy.deepcopy(EXPERIMENT_SETTINGS["quick" if quick_run else "full"])
