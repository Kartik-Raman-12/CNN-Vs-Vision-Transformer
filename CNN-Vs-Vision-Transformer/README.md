# CNN vs Vision Transformer

**A comparative study of convolutional neural networks and vision transformers for image classification.**

An ImageNet-pretrained **ResNet-50** (CNN) and a **ViT-B/16** (Vision Transformer) are fine-tuned on **CIFAR-10**
with identical data, preprocessing and training recipe. They are then compared on accuracy, precision, recall,
F1, cost and speed, explainability (Grad-CAM vs Attention Rollout), robustness to corruptions and adversarial
noise, and data efficiency. Everything runs on a free Google Colab T4 GPU.

```mermaid
flowchart TD
    A["CIFAR-10 dataset<br/>training and testing images"] --> B["Preprocessing and data augmentation<br/>random crop, flip, resize to 224, normalise"]
    B --> C["CNN<br/>ResNet-50"]
    B --> D["Transformer<br/>ViT-B/16"]
    C --> E["Evaluation<br/>accuracy, precision, recall, F1, inference time"]
    D --> E
    E --> F["Comparative analysis<br/>performance graphs, confusion matrices, explainability,<br/>robustness, data efficiency"]
```

## Models

| | ResNet-50 (CNN) | ViT-B/16 (Vision Transformer) |
|---|---|---|
| Library | torchvision (PyTorch) | timm |
| Pretrained weights | `IMAGENET1K_V2` (ImageNet-1k) | `vit_base_patch16_224.augreg2_in21k_ft_in1k` (ImageNet-21k, then 1k) |
| Key ideas | convolutional layers, residual connections, hierarchical feature extraction, local spatial features | 16x16 patch embeddings, positional embeddings, multi-head self-attention, transformer encoder |
| Parameters (10-way head) | 23.5 M | 85.8 M |
| Compute per 224x224 image | 8.2 GFLOPs | 35.1 GFLOPs |
| Explainability method | Grad-CAM on `layer4` | Attention Rollout over 12 layers |

Prepared extensions (same pipeline, one line to switch): **EfficientNet-B0** (CNN), **DeiT-S/16** and
**Swin-T** (transformers).

## Experimental setup

| | Shared by both models |
|---|---|
| Data split | 45,000 train / 5,000 validation (stratified hold-out, used for model selection) / 10,000 test |
| Augmentation | random crop (4 px padding) + horizontal flip at 32x32, on the CPU |
| Input | bilinear resize to 224x224 + normalisation with each backbone's pretraining statistics, on the GPU |
| Optimiser | SGD, momentum 0.9, no weight decay (as in the ViT and BiT fine-tuning protocols) |
| Schedule | 5 epochs, batch 64, cosine decay after a 5 % linear warm-up, gradient clipping at norm 1 |
| Loss | cross-entropy with label smoothing 0.1 |
| Precision | mixed precision (fp16) |
| Learning rate | 0.01 for ResNet-50, 0.003 for ViT-B/16 (the only per-model setting) |

## Run it on Google Colab

1. **Put the project folder in your Google Drive** so the path is `My Drive/CNN-Vs-Vision-Transformer/`.
   If you downloaded a zip, upload it to *My Drive* and unzip it there. In a Colab cell, after mounting Drive:
   `!unzip -q /content/drive/MyDrive/CNN-Vs-Vision-Transformer.zip -d /content/drive/MyDrive/`
2. Open `notebooks/01_EDA.ipynb` from Drive (double-click, or *Open with → Google Colaboratory*).
3. For notebooks 02-04 choose **Runtime → Change runtime type → T4 GPU**.
4. Run the notebooks in order. The first cell mounts Drive and asks for permission.

| Notebook | Roadmap step | Runtime on a T4 (approx.) |
|---|---|---|
| `01_EDA.ipynb` | 1. Dataset preparation: download, EDA, preprocessing and augmentation | 2 min (no GPU needed) |
| `02_ResNet50.ipynb` | 2. CNN: fine-tune and evaluate ResNet-50 | 10-15 min |
| `03_ViT_B16.ipynb` | 3. Transformer: fine-tune and evaluate ViT-B/16 | 25-35 min |
| `04_Comparison.ipynb` | 4-7. Comparison, explainability, robustness, data efficiency, report | 5 min + 20-30 min for data efficiency |

**Tips**
* `QUICK_RUN = True` in any notebook runs the whole pipeline on small subsets in a few minutes. Its outputs go
  to `results/quick_run/` and `checkpoints/quick_run/`, so they never mix with real results.
* **Colab disconnects are handled:** training saves its state after every epoch and resumes when you re-run
  the notebook. A finished model is loaded from `checkpoints/` instead of being retrained, and finished
  data-efficiency runs are skipped.
* Everything is written to your Drive, so results survive the Colab session.

**Run locally instead:** `pip install -r requirements.txt`, then open the notebooks with Jupyter from the
`notebooks/` folder. The setup cell detects that it is not on Colab.

## Project structure

```
CNN-Vs-Vision-Transformer/
├── data/                       CIFAR-10 is downloaded here (about 170 MB)
├── notebooks/
│   ├── 01_EDA.ipynb            dataset statistics, sample images, preprocessing and augmentation
│   ├── 02_ResNet50.ipynb       fine-tune and evaluate ResNet-50
│   ├── 03_ViT_B16.ipynb        fine-tune and evaluate ViT-B/16 (+ patch and position-embedding figures)
│   └── 04_Comparison.ipynb     comparison, explainability, robustness, data efficiency, report
├── src/
│   ├── config.py               paths, training recipe, experiment sizes (quick vs full)
│   ├── dataset.py              CIFAR-10 loading, augmentation, stratified splits
│   ├── models.py               ResNet-50, ViT-B/16 (+ extensions), input adapter, FLOPs and parameters
│   ├── train.py                fine-tuning loop: AMP, cosine LR, checkpoint and resume
│   ├── evaluate.py             metrics, inference timing, McNemar test, summary tables
│   ├── visualization.py        all figures
│   ├── explainability.py       Grad-CAM and Attention Rollout
│   ├── experiments.py          corruptions, FGSM, data-efficiency study
│   ├── report.py               writes results/REPORT.md
│   └── utils.py                seeding, device, I/O helpers
├── results/
│   ├── graphs/                 every figure (PNG)
│   ├── confusion_matrices/     per-model and side-by-side confusion matrices
│   ├── metrics/                JSON / CSV / NPZ results, classification reports
│   └── REPORT.md               auto-generated results report (after notebook 04)
├── checkpoints/                fine-tuned weights (*_best.pt)
├── requirements.txt
└── README.md
```

## Results

Run notebook 04 to fill this in. It writes the full report to `results/REPORT.md` and the main table to
`results/metrics/comparison_summary.csv`.

| Model | Accuracy | Precision | Recall | F1 | Params | GFLOPs | Latency (ms) | Throughput (img/s) |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 | | | | | 23.5 M | 8.2 | | |
| ViT-B/16 | | | | | 85.8 M | 35.1 | | |

## Comparative experiments

* **Explainability:** Grad-CAM heat-maps for ResNet-50 and Attention Rollout maps for ViT-B/16 on the same
  test images, including images on which the models disagree.
* **Robustness:** six CIFAR-10-C-style corruptions (Gaussian noise, Gaussian blur, contrast, brightness,
  pixelation, occlusion) at five severities, with identical corrupted images for both models; plus white-box
  FGSM attacks at ε ∈ {1, 2, 4, 8}/255.
* **Data efficiency:** fine-tuning on class-balanced 1 %, 5 %, 10 % and 25 % subsets with the same number of
  optimisation steps per run.
* **Statistics:** 95 % Wilson intervals for accuracy and an exact McNemar test for the paired difference.

## Extending the study

* **More models:** copy notebook 02 or 03 and set `MODEL_NAME` to `efficientnet_b0`, `deit_s16` or `swin_t`.
  Notebook 04 includes every model that has results.
* **Pretraining-matched comparison:** in notebook 03 set `VIT_CHECKPOINT = "vit_base_patch16_224.augreg_in1k"`
  so both models are pretrained on ImageNet-1k only.
* **Different settings:** edit `src/config.py` (training recipe, experiment sizes) or the form fields at the
  top of each notebook.

## Limitations

* The default ViT was pretrained on more data (ImageNet-21k) than ResNet-50 (ImageNet-1k). Use the matched
  checkpoint above to separate architecture from pretraining data.
* CIFAR-10 images are upsampled from 32x32, so neither model sees genuine high-resolution detail.
* One run per model. Repeat with a few seeds before reading much into small gaps.

## References

1. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
2. A. Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021.
3. A. Steiner et al. *How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers.* TMLR 2022.
4. A. Kolesnikov et al. *Big Transfer (BiT): General Visual Representation Learning.* ECCV 2020.
5. R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
6. S. Abnar, W. Zuidema. *Quantifying Attention Flow in Transformers.* ACL 2020.
7. D. Hendrycks, T. Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR 2019.
8. I. Goodfellow, J. Shlens, C. Szegedy. *Explaining and Harnessing Adversarial Examples.* ICLR 2015.
9. M. Naseer et al. *Intriguing Properties of Vision Transformers.* NeurIPS 2021.
10. A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* Technical report, 2009.
11. H. Touvron et al. *Training data-efficient image transformers & distillation through attention.* ICML 2021.
12. Z. Liu et al. *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows.* ICCV 2021.
13. M. Tan, Q. Le. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019.
14. R. Wightman. *PyTorch Image Models (timm).* github.com/huggingface/pytorch-image-models
