"""CNN vs Vision Transformer: a comparative study on CIFAR-10.

Modules
-------
config         paths, CIFAR-10 metadata, fine-tuning recipe, experiment sizes
dataset        CIFAR-10 loading, augmentation, stratified splits
models         ResNet-50 / ViT-B/16 (+ extensions), FLOPs and parameter counts
train          fine-tuning loop with checkpointing and resume
evaluate       metrics, inference timing, statistical comparison
visualization  every figure of the study
explainability Grad-CAM (CNN) and Attention Rollout (ViT)
experiments    robustness (corruptions, FGSM) and data-efficiency studies
report         auto-generated results/REPORT.md
"""

__version__ = "1.0.0"
