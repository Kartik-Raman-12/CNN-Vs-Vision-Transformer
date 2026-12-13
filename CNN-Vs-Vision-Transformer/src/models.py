"""Model zoo: ResNet-50 (CNN, torchvision) and ViT-B/16 (Vision Transformer, timm).

Every model is an ``ImageClassifier``:

    32x32 image in [0, 1] -> InputAdapter (resize to 224 + normalise, on the GPU)
                          -> pretrained backbone with a new 10-way head

so both architectures see exactly the same inputs and only differ in the
normalisation constants their pretrained weights expect.

The extensions suggested in the project plan (EfficientNet-B0, DeiT, Swin
Transformer) are registered too: train them by copying notebook 02 or 03 and
changing ``MODEL_NAME``; notebook 04 picks up every model that has results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NUM_CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    family: str                       # "CNN" or "Transformer"
    library: str                      # "torchvision" or "timm"
    arch: str                         # torchvision builder or timm model name (incl. pretrained tag)
    weights: Optional[str] = None     # torchvision weights enum member
    img_size: int = 224
    explainer: Optional[str] = None   # "gradcam" | "rollout"
    gradcam_layer: Optional[str] = None
    channels_last: bool = False       # faster convolutions with fp16 on tensor cores


MODEL_SPECS = {
    # ---- the two models of the study ----
    "resnet50": ModelSpec(
        "resnet50", "ResNet-50", "CNN", "torchvision", "resnet50", "IMAGENET1K_V2",
        explainer="gradcam", gradcam_layer="layer4", channels_last=True),
    "vit_b16": ModelSpec(
        "vit_b16", "ViT-B/16", "Transformer", "timm",
        "vit_base_patch16_224.augreg2_in21k_ft_in1k", explainer="rollout"),
    # ---- extensions ----
    "efficientnet_b0": ModelSpec(
        "efficientnet_b0", "EfficientNet-B0", "CNN", "torchvision", "efficientnet_b0",
        "IMAGENET1K_V1", explainer="gradcam", gradcam_layer="features", channels_last=True),
    "deit_s16": ModelSpec(
        "deit_s16", "DeiT-S/16", "Transformer", "timm", "deit_small_patch16_224.fb_in1k",
        explainer="rollout"),
    "swin_t": ModelSpec(
        "swin_t", "Swin-T", "Transformer", "timm", "swin_tiny_patch4_window7_224.ms_in1k"),
}


def describe_pretraining(spec: ModelSpec, arch: Optional[str] = None) -> str:
    """Human-readable pretraining data, e.g. 'ImageNet-21k -> ImageNet-1k'."""
    if spec.library == "torchvision":
        return "ImageNet-1k"
    tag = (arch or spec.arch).split(".")[-1]
    if "in21k_ft_in1k" in tag or "in22k_ft_in1k" in tag:
        return "ImageNet-21k -> ImageNet-1k"
    if "in21k" in tag or "in22k" in tag:
        return "ImageNet-21k"
    if "in1k" in tag:
        return "ImageNet-1k"
    return tag


class InputAdapter(nn.Module):
    """Upsample CIFAR images to the backbone's resolution and normalise them.

    Runs on the GPU as the first layer of the model, so the data loader only
    ever handles 32x32 images. Input: (B, 3, H, W) in [0, 1].
    """

    def __init__(self, size: int = 224, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                 channels_last: bool = False):
        super().__init__()
        self.size = int(size)
        self.channels_last = channels_last
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if tuple(x.shape[-2:]) != (self.size, self.size):
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    def extra_repr(self) -> str:
        mean = ", ".join(f"{v:.3f}" for v in self.mean.flatten().tolist())
        std = ", ".join(f"{v:.3f}" for v in self.std.flatten().tolist())
        return f"size={self.size}, mean=({mean}), std=({std})"


class ImageClassifier(nn.Module):
    """``InputAdapter`` followed by a pretrained backbone."""

    def __init__(self, backbone: nn.Module, adapter: InputAdapter, key: str, arch: str):
        super().__init__()
        self.adapter = adapter
        self.backbone = backbone
        self.key = key
        self.arch = arch

    @property
    def spec(self) -> ModelSpec:
        return MODEL_SPECS[self.key]

    @property
    def display_name(self) -> str:
        return self.spec.display_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.adapter(x))


def _replace_torchvision_head(model: nn.Module, num_classes: int) -> None:
    if isinstance(getattr(model, "fc", None), nn.Linear):              # ResNet family
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return
    classifier = getattr(model, "classifier", None)
    if isinstance(classifier, nn.Sequential) and isinstance(classifier[-1], nn.Linear):
        classifier[-1] = nn.Linear(classifier[-1].in_features, num_classes)  # EfficientNet etc.
        return
    if isinstance(classifier, nn.Linear):
        model.classifier = nn.Linear(classifier.in_features, num_classes)
        return
    raise ValueError(f"Don't know how to replace the head of {type(model).__name__}")


def build_model(key: str, num_classes: int = NUM_CLASSES, pretrained: bool = True,
                arch: Optional[str] = None) -> ImageClassifier:
    """Build a model from ``MODEL_SPECS`` with a fresh ``num_classes``-way head.

    ``arch`` overrides the pretrained checkpoint, e.g.
    ``build_model("vit_b16", arch="vit_base_patch16_224.augreg_in1k")`` for a
    ViT pretrained on ImageNet-1k only.
    """
    if key not in MODEL_SPECS:
        raise KeyError(f"Unknown model '{key}'. Choose from {list(MODEL_SPECS)}")
    spec = MODEL_SPECS[key]
    arch = arch or spec.arch

    if spec.library == "torchvision":
        import torchvision
        backbone = torchvision.models.get_model(arch, weights=spec.weights if pretrained else None)
        _replace_torchvision_head(backbone, num_classes)
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    elif spec.library == "timm":
        import timm
        backbone = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)
        cfg = getattr(backbone, "pretrained_cfg", None) or {}
        mean = tuple(cfg.get("mean", IMAGENET_MEAN))
        std = tuple(cfg.get("std", IMAGENET_STD))
    else:  # pragma: no cover
        raise ValueError(spec.library)

    adapter = InputAdapter(spec.img_size, mean, std, channels_last=spec.channels_last)
    model = ImageClassifier(backbone, adapter, key=key, arch=arch)
    if spec.channels_last:
        model = model.to(memory_format=torch.channels_last)
    return model


def load_trained_model(checkpoint_path, device="cpu") -> ImageClassifier:
    """Rebuild a model from a ``*_best.pt`` checkpoint written by ``train.fit``."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_name"], pretrained=False, arch=ckpt.get("arch"))
    model.load_state_dict(ckpt["model_state"])
    model.checkpoint_info = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model.to(device).eval()


# --------------------------------------------------------------------------- #
# Model statistics
# --------------------------------------------------------------------------- #
def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def model_size_mb(model: nn.Module) -> float:
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() * t.element_size() for t in tensors) / 1024 ** 2


@torch.no_grad()
def count_flops(model: nn.Module, input_size=(1, 3, 32, 32)) -> Optional[float]:
    """Forward-pass FLOPs for one image (multiply and add counted separately).

    Uses PyTorch's built-in ``FlopCounterMode``; the 32x32 input is upsampled
    to 224 inside the model, so this is the cost at 224x224.
    """
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:  # pragma: no cover - PyTorch < 2.1
        return None
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with FlopCounterMode(display=False) as counter:
            model(torch.rand(*input_size, device=device))
        return float(counter.get_total_flops())
    except Exception as err:  # pragma: no cover
        print(f"FLOP counting failed ({err}); continuing without it.")
        return None
    finally:
        model.train(was_training)


def model_summary(model: ImageClassifier) -> dict:
    total, trainable = count_parameters(model)
    flops = count_flops(model)
    spec = model.spec
    return dict(
        model=model.key,
        display_name=spec.display_name,
        family=spec.family,
        arch=model.arch,
        pretraining=describe_pretraining(spec, model.arch),
        input_resolution=spec.img_size,
        params_m=total / 1e6,
        trainable_params_m=trainable / 1e6,
        size_mb=model_size_mb(model),
        gflops=None if flops is None else flops / 1e9,
    )


@torch.no_grad()
def layer_output_shapes(model: ImageClassifier, layer_names: Iterable[str]) -> list[dict]:
    """Output shape of selected backbone layers for one CIFAR image.

    Shows the hierarchical feature maps of a CNN (``layer1``..``layer4``) or
    the token sequence of a ViT (``patch_embed``, ``blocks.0``, ...).
    """
    shapes, hooks = [], []
    for name in layer_names:
        module = model.backbone.get_submodule(name)

        def hook(_module, _inputs, output, name=name):
            out = output[0] if isinstance(output, (tuple, list)) else output
            shapes.append(dict(layer=name, output_shape=tuple(out.shape[1:])))
        hooks.append(module.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    try:
        model(torch.rand(1, 3, 32, 32, device=next(model.parameters()).device))
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    return shapes
