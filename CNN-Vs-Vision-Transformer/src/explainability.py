"""Explainability: Grad-CAM for CNNs and Attention Rollout for Vision Transformers.

Both methods return one heat-map per image, normalised to [0, 1] and upsampled
to the network's input resolution (224x224), so the two models can be shown
side by side on the same (upsampled) CIFAR-10 image.

* **Grad-CAM** (Selvaraju et al., ICCV 2017) weights the feature maps of the
  last convolutional stage by the gradient of the class score, then keeps the
  positive evidence. Here: ResNet-50 ``layer4`` (2048 x 7 x 7).
* **Attention Rollout** (Abnar & Zuidema, ACL 2020) multiplies the attention
  matrices of all 12 layers - each averaged over heads and mixed with the
  identity to account for residual connections - and reads off how much the
  [CLS] token draws from each of the 14 x 14 patches.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .models import ImageClassifier


def _normalise(maps: torch.Tensor) -> torch.Tensor:
    """Min-max normalise each map in a batch to [0, 1]."""
    flat = maps.flatten(1)
    lo = flat.min(1, keepdim=True).values
    hi = flat.max(1, keepdim=True).values
    return ((flat - lo) / (hi - lo).clamp_min(1e-8)).view_as(maps)


class GradCAM:
    """Grad-CAM on a chosen convolutional layer.

    >>> with GradCAM(model, model.backbone.layer4) as cam:
    ...     heatmaps, probs = cam(images)          # images: (B, 3, 32, 32) in [0, 1]
    """

    def __init__(self, model: ImageClassifier, target_layer: torch.nn.Module):
        self.model = model
        self._acts: Optional[torch.Tensor] = None
        self._grads: Optional[torch.Tensor] = None
        self._handle = target_layer.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        self._acts = output
        if output.requires_grad:
            output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self._grads = grad

    def __call__(self, images: torch.Tensor, target=None, output_size=None):
        """Heat-maps for ``target`` classes (default: the predicted class).

        Returns ``(heatmaps (B, H, W), probabilities (B, n_classes))`` on the CPU.
        """
        model = self.model
        was_training = model.training
        model.eval()
        output_size = output_size or (model.adapter.size, model.adapter.size)
        with torch.enable_grad():
            logits = model(images.detach())
            target = logits.argmax(1) if target is None else torch.as_tensor(target, device=logits.device)
            score = logits.gather(1, target.view(-1, 1)).sum()
            model.zero_grad(set_to_none=True)
            score.backward()
        acts = self._acts.detach().float()
        grads = self._grads.detach().float()
        weights = grads.mean(dim=(2, 3), keepdim=True)              # importance of each channel
        cam = F.relu((weights * acts).sum(1, keepdim=True))         # (B, 1, h, w)
        cam = F.interpolate(cam, size=output_size, mode="bilinear", align_corners=False)[:, 0]
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        return _normalise(cam).cpu(), logits.detach().float().softmax(1).cpu()

    def remove(self):
        self._handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False


def attention_rollout(attentions: list, head_fusion: str = "mean", discard_ratio: float = 0.0,
                      num_prefix_tokens: int = 1) -> torch.Tensor:
    """Combine per-layer attention maps (each ``(B, heads, N, N)``) into patch relevance.

    Returns ``(B, N - num_prefix_tokens)``: the rolled-out attention from the
    [CLS] token to every patch token.
    """
    batch, _, n, _ = attentions[0].shape
    eye = torch.eye(n, device=attentions[0].device).expand(batch, n, n)
    result = eye.clone()
    for attn in attentions:
        if head_fusion == "mean":
            a = attn.mean(1)
        elif head_fusion == "max":
            a = attn.amax(1)
        elif head_fusion == "min":
            a = attn.amin(1)
        else:
            raise ValueError(f"head_fusion must be mean, max or min, not {head_fusion!r}")
        if discard_ratio > 0:  # drop the weakest attention links (keeps CLS->CLS)
            flat = a.reshape(batch, -1)
            k = int(flat.shape[1] * discard_ratio)
            if k > 0:
                _, idx = flat.topk(k, dim=1, largest=False)
                kept = flat.scatter(1, idx, 0.0)
                kept[:, 0] = flat[:, 0]
                a = kept.view(batch, n, n)
        a = (a + eye) / 2                       # residual connection
        a = a / a.sum(dim=-1, keepdim=True)     # rows sum to 1
        result = a @ result
    return result[:, 0, num_prefix_tokens:]


class AttentionRollout:
    """Attention Rollout for a timm VisionTransformer (ViT, DeiT).

    timm normally uses a fused attention kernel that never materialises the
    attention matrix; while this object is alive the explicit path is used and
    each block's attention probabilities are captured from ``attn_drop``.

    >>> with AttentionRollout(model) as rollout:
    ...     heatmaps, probs = rollout(images)
    """

    def __init__(self, model: ImageClassifier, head_fusion: str = "mean", discard_ratio: float = 0.9):
        vit = model.backbone
        if not hasattr(vit, "blocks") or not hasattr(vit, "patch_embed"):
            raise TypeError("Attention Rollout needs a timm VisionTransformer-style backbone")
        self.model, self.vit = model, vit
        self.head_fusion, self.discard_ratio = head_fusion, discard_ratio
        self._attn: list = []
        self._handles, self._fused = [], []
        for block in vit.blocks:
            self._fused.append(getattr(block.attn, "fused_attn", False))
            block.attn.fused_attn = False
            self._handles.append(block.attn.attn_drop.register_forward_hook(self._hook))

    def _hook(self, _module, _inputs, output):
        self._attn.append(output.detach().float())

    @torch.no_grad()
    def __call__(self, images: torch.Tensor, output_size=None):
        """Returns ``(heatmaps (B, H, W), probabilities (B, n_classes))`` on the CPU."""
        was_training = self.model.training
        self.model.eval()
        self._attn = []
        output_size = output_size or (self.model.adapter.size, self.model.adapter.size)
        logits = self.model(images)
        relevance = attention_rollout(self._attn, self.head_fusion, self.discard_ratio,
                                      getattr(self.vit, "num_prefix_tokens", 1))
        gh, gw = self.vit.patch_embed.grid_size
        maps = relevance.reshape(-1, 1, gh, gw)
        maps = F.interpolate(maps, size=output_size, mode="bilinear", align_corners=False)[:, 0]
        self._attn = []
        self.model.train(was_training)
        return _normalise(maps).cpu(), logits.float().softmax(1).cpu()

    def remove(self):
        for handle in self._handles:
            handle.remove()
        for block, fused in zip(self.vit.blocks, self._fused):
            block.attn.fused_attn = fused

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False


def explain(model: ImageClassifier, images: torch.Tensor, batch_size: int = 16, **kwargs):
    """Heat-maps with the method that suits the architecture (see ``MODEL_SPECS``).

    ``images`` (B, 3, 32, 32) in [0, 1]. Returns ``(heatmaps, probs, method_name)``.
    """
    spec = model.spec
    device = next(model.parameters()).device
    if spec.explainer == "gradcam":
        explainer = GradCAM(model, model.backbone.get_submodule(spec.gradcam_layer))
        name = "Grad-CAM"
    elif spec.explainer == "rollout":
        explainer = AttentionRollout(model, **kwargs)
        name = "Attention Rollout"
    else:
        raise ValueError(f"No explainability method registered for {spec.display_name}")
    maps, probs = [], []
    with explainer:
        for i in range(0, len(images), batch_size):
            m, p = explainer(images[i:i + batch_size].to(device))
            maps.append(m)
            probs.append(p)
    return torch.cat(maps).numpy(), torch.cat(probs).numpy(), name


def pick_examples(y_true, pred_a, pred_b, n: int = 8, seed: int = 0) -> np.ndarray:
    """Indices of interesting test images for a side-by-side explanation figure.

    About half where both models are right (one per class where possible), and
    the rest split between "only A right" and "only B right".
    """
    rng = np.random.default_rng(seed)
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    both = np.flatnonzero(a_ok & b_ok)
    only_a = rng.permutation(np.flatnonzero(a_ok & ~b_ok))
    only_b = rng.permutation(np.flatnonzero(~a_ok & b_ok))

    n_disagree = min(n // 2, len(only_a) + len(only_b))
    take_b = min(len(only_b), (n_disagree + 1) // 2)
    take_a = min(len(only_a), n_disagree - take_b)
    take_b = min(len(only_b), n_disagree - take_a)
    picks = list(only_a[:take_a]) + list(only_b[:take_b])

    seen_classes = set()
    for i in rng.permutation(both):  # diverse classes among the "both right" images
        if len(picks) >= n:
            break
        if y_true[i] not in seen_classes:
            picks.append(i)
            seen_classes.add(y_true[i])
    chosen = set(picks)
    rest = [i for i in rng.permutation(np.arange(len(y_true))) if i not in chosen]
    picks += rest[: max(0, n - len(picks))]
    return np.asarray(picks[:n], dtype=int)
