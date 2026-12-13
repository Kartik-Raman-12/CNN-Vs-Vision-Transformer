"""Test-set evaluation and model comparison.

* ``evaluate_model`` - accuracy, precision, recall, F1 (macro and per class),
  confusion matrix and inference time; saves everything to ``results/metrics``.
* ``summary_table`` / ``per_class_table`` - side-by-side tables for notebook 04.
* ``mcnemar_test`` / ``wilson_interval`` - is the accuracy difference real?
"""

from __future__ import annotations

import math
import time
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from tqdm.auto import tqdm

from .config import CIFAR10_CLASSES, ProjectPaths
from .models import MODEL_SPECS, model_summary
from .utils import autocast, environment_info, format_duration, load_json, save_json


@torch.no_grad()
def predict(model, loader, device=None, amp: bool = True, verbose: bool = True,
            desc: str = "predict") -> dict:
    """Labels, predictions and class probabilities for every image in ``loader``."""
    device = device or next(model.parameters()).device
    model.eval()
    ys, preds, probs = [], [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for images, labels in tqdm(loader, desc=desc, leave=False, disable=not verbose):
        images = images.to(device, non_blocking=True)
        with autocast(device, amp):
            logits = model(images)
        p = logits.float().softmax(1)
        probs.append(p.cpu())
        preds.append(p.argmax(1).cpu())
        ys.append(labels)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return dict(y_true=torch.cat(ys).numpy(), y_pred=torch.cat(preds).numpy(),
                probs=torch.cat(probs).numpy(), seconds=seconds)


def compute_metrics(y_true, y_pred, class_names=CIFAR10_CLASSES) -> dict:
    """Accuracy, macro / weighted precision-recall-F1, per-class scores, confusion matrix."""
    labels = list(range(len(class_names)))
    kw = dict(labels=labels, zero_division=0)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", **kw)
    pw, rw, f1w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", **kw)
    pc, rc, f1c, support = precision_recall_fscore_support(y_true, y_pred, average=None, **kw)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_macro=float(p), recall_macro=float(r), f1_macro=float(f1),
        precision_weighted=float(pw), recall_weighted=float(rw), f1_weighted=float(f1w),
        n_test=int(len(y_true)),
        per_class={name: dict(precision=float(pc[i]), recall=float(rc[i]), f1=float(f1c[i]),
                              support=int(support[i]))
                   for i, name in enumerate(class_names)},
        confusion_matrix=cm.tolist(),
    )


@torch.no_grad()
def measure_inference_time(model, device=None, batch_size: int = 64, n_warmup: int = 10,
                           n_iters: int = 50, amp: bool = True, input_size=(3, 32, 32)) -> dict:
    """Latency (batch of 1) and throughput (batch of ``batch_size``) of a forward pass.

    Synthetic inputs, GPU-synchronised timers, warm-up iterations discarded;
    the median is reported. Includes the on-GPU resize to 224x224.
    """
    device = device or next(model.parameters()).device
    model.eval()

    def _time(bs: int) -> np.ndarray:
        x = torch.rand(bs, *input_size, device=device)
        times = []
        for i in range(n_warmup + n_iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with autocast(device, amp):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= n_warmup:
                times.append(time.perf_counter() - t0)
        return np.asarray(times)

    single, batch = _time(1), _time(batch_size)
    return dict(
        latency_ms=float(np.median(single) * 1e3),
        latency_ms_p90=float(np.percentile(single, 90) * 1e3),
        throughput_img_s=float(batch_size / np.median(batch)),
        timing_batch_size=int(batch_size),
        timing_iters=int(n_iters),
        timing_amp=bool(amp and device.type == "cuda"),
        timing_device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    )


def evaluate_model(model, data, paths: ProjectPaths, run_name: Optional[str] = None,
                   device=None, amp: bool = True, timing_kwargs: Optional[dict] = None,
                   training_info: Optional[dict] = None, verbose: bool = True) -> dict:
    """Evaluate on the test set and save metrics, predictions and the classification report.

    Files written to ``results/metrics``: ``<run>_metrics.json``,
    ``<run>_predictions.npz`` and ``<run>_classification_report.txt``.
    """
    device = device or next(model.parameters()).device
    run_name = run_name or model.key
    preds = predict(model, data.test, device, amp, verbose, desc="test")
    metrics = compute_metrics(preds["y_true"], preds["y_pred"], data.classes)
    timing = measure_inference_time(model, device, amp=amp, **(timing_kwargs or {}))

    record = dict(run_name=run_name, **model_summary(model), **metrics,
                  test_inference_s=preds["seconds"],
                  test_images_per_s=len(preds["y_true"]) / max(preds["seconds"], 1e-9),
                  **timing, training=training_info or {}, environment=environment_info(),
                  evaluated_at=datetime.now().isoformat(timespec="seconds"))
    save_json(record, paths.metrics / f"{run_name}_metrics.json")
    np.savez_compressed(paths.metrics / f"{run_name}_predictions.npz",
                        y_true=preds["y_true"], y_pred=preds["y_pred"],
                        probs=preds["probs"].astype(np.float32), test_indices=data.test_indices)
    report = classification_report(preds["y_true"], preds["y_pred"], labels=list(range(len(data.classes))),
                                   target_names=list(data.classes), digits=4, zero_division=0)
    (paths.metrics / f"{run_name}_classification_report.txt").write_text(report)

    if verbose:
        print(f"{record['display_name']} on {record['n_test']:,} test images: "
              f"accuracy {record['accuracy']:.2%} | precision {record['precision_macro']:.2%} | "
              f"recall {record['recall_macro']:.2%} | F1 {record['f1_macro']:.2%}")
        print(f"Inference: {record['latency_ms']:.2f} ms/image (batch 1), "
              f"{record['throughput_img_s']:,.0f} images/s (batch {record['timing_batch_size']}) "
              f"on {record['timing_device']}")
    return record


# --------------------------------------------------------------------------- #
# Loading saved results
# --------------------------------------------------------------------------- #
def find_runs(paths: ProjectPaths) -> list[str]:
    """Run names with saved metrics, in the canonical model order."""
    names = [p.name[: -len("_metrics.json")] for p in paths.metrics.glob("*_metrics.json")]
    order = {key: i for i, key in enumerate(MODEL_SPECS)}
    return sorted(names, key=lambda n: (order.get(n, len(order)), n))


def load_run(paths: ProjectPaths, run_name: str) -> dict:
    return load_json(paths.metrics / f"{run_name}_metrics.json")


def load_predictions(paths: ProjectPaths, run_name: str) -> dict:
    with np.load(paths.metrics / f"{run_name}_predictions.npz") as f:
        return {k: f[k] for k in f.files}


def load_history(paths: ProjectPaths, run_name: str) -> Optional[pd.DataFrame]:
    path = paths.metrics / f"{run_name}_history.csv"
    return pd.read_csv(path) if path.exists() else None


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def summary_table(records: list[dict]) -> pd.DataFrame:
    """One row per model: quality, cost and speed side by side."""
    rows = []
    for r in records:
        n = r["n_test"]
        lo, hi = wilson_interval(round(r["accuracy"] * n), n)
        train = r.get("training") or {}
        rows.append({
            "Model": r["display_name"],
            "Family": r["family"],
            "Pretraining": r["pretraining"],
            "Accuracy (%)": 100 * r["accuracy"],
            "95% CI (%)": f"{100 * lo:.2f}-{100 * hi:.2f}",
            "Precision (%)": 100 * r["precision_macro"],
            "Recall (%)": 100 * r["recall_macro"],
            "F1 (%)": 100 * r["f1_macro"],
            "Params (M)": r["params_m"],
            "GFLOPs": r.get("gflops"),
            "Latency (ms)": r["latency_ms"],
            "Throughput (img/s)": r["throughput_img_s"],
            "Train time": format_duration(train["train_time_s"]) if train.get("train_time_s") else "-",
            "Epochs": train.get("epochs", "-"),
        })
    return pd.DataFrame(rows).set_index("Model")


def per_class_table(records: list[dict], metric: str = "f1") -> pd.DataFrame:
    """Classes x models table of a per-class metric (in %)."""
    data = {r["display_name"]: {c: 100 * v[metric] for c, v in r["per_class"].items()}
            for r in records}
    return pd.DataFrame(data)


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on the images where exactly one of two models is right.

    ``p_value`` < 0.05 means the accuracy difference is unlikely to be chance.
    """
    from scipy.stats import binomtest

    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    only_a = int(np.sum(a_ok & ~b_ok))
    only_b = int(np.sum(~a_ok & b_ok))
    discordant = only_a + only_b
    p = binomtest(min(only_a, only_b), discordant, 0.5).pvalue if discordant else 1.0
    return dict(n=int(len(y_true)), both_correct=int(np.sum(a_ok & b_ok)), only_a_correct=only_a,
                only_b_correct=only_b, both_wrong=int(np.sum(~a_ok & ~b_ok)), p_value=float(p))
