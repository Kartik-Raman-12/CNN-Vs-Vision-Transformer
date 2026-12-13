"""Fine-tuning loop: SGD + momentum, cosine LR with linear warm-up, label
smoothing, mixed precision, gradient clipping, checkpointing and resume.

Colab sessions disconnect, so ``fit`` saves its full state after every epoch
and, when you re-run the cell, continues where it stopped. A run that has
already finished is not retrained: its best checkpoint is simply reloaded.
"""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .config import ProjectPaths, TrainConfig
from .dataset import DataBundle, build_dataloaders
from .models import ImageClassifier, build_model
from .utils import autocast, format_duration, load_json, make_grad_scaler, save_json

# With fp16 the first optimiser steps can be skipped by the GradScaler; the
# resulting scheduler-order warning is harmless.
warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler\.step\(\)`")


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                           weight_decay=cfg.weight_decay)


def build_scheduler(optimizer, total_steps: int, warmup_steps: int):
    """Linear warm-up to the base LR, then cosine decay to zero (per step)."""
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))

    def lr_lambda(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@dataclass
class FitResult:
    history: pd.DataFrame
    best_val_acc: float
    best_epoch: int
    train_time_s: float
    epochs_run: int
    steps: int

    def summary(self) -> dict:
        return dict(best_val_acc=float(self.best_val_acc), best_epoch=int(self.best_epoch),
                    train_time_s=float(self.train_time_s), epochs=int(self.epochs_run),
                    steps=int(self.steps))


def _signature(cfg: TrainConfig, steps_per_epoch: int) -> dict:
    """Settings that must match for a checkpoint to be resumed."""
    keys = ("model_name", "arch", "pretrained", "epochs", "max_steps", "batch_size", "lr",
            "momentum", "weight_decay", "warmup_ratio", "label_smoothing", "grad_clip",
            "val_size", "train_fraction", "max_train_samples", "max_val_samples", "seed")
    sig = {k: getattr(cfg, k) for k in keys}
    sig["steps_per_epoch"] = steps_per_epoch
    return json.loads(json.dumps(sig))


def train_one_epoch(model, loader, optimizer, scheduler, scaler, criterion, device,
                    cfg: TrainConfig, epoch: int, step_offset: int = 0, verbose: bool = True):
    """One pass over the training loader. Returns (loss, accuracy, steps taken)."""
    model.train()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    seen = steps = 0
    total = len(loader)
    if cfg.max_steps:
        total = max(0, min(total, cfg.max_steps - step_offset))
    pbar = tqdm(loader, total=total, desc=f"epoch {epoch}/{cfg.epochs}", leave=False,
                disable=not verbose)
    for images, labels in pbar:
        if steps >= total:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device, cfg.amp):
            logits = model(images)
            loss = criterion(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if cfg.grad_clip:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        batch = labels.size(0)
        loss_sum += loss.detach().float() * batch
        correct += (logits.argmax(1) == labels).sum()
        seen += batch
        steps += 1
        if verbose and (steps % 25 == 0 or steps == total):
            pbar.set_postfix(loss=f"{(loss_sum / seen).item():.4f}",
                             acc=f"{(correct.float() / seen).item():.4f}",
                             lr=f"{optimizer.param_groups[0]['lr']:.2e}")
    pbar.close()
    seen = max(seen, 1)
    return (loss_sum / seen).item(), (correct.float() / seen).item(), steps


@torch.no_grad()
def evaluate_loss_acc(model, loader, criterion, device, amp: bool = True,
                      verbose: bool = False, desc: str = "validate"):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    seen = 0
    for images, labels in tqdm(loader, desc=desc, leave=False, disable=not verbose):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast(device, amp):
            logits = model(images)
            loss = criterion(logits, labels)
        loss_sum += loss.float() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum()
        seen += labels.size(0)
    seen = max(seen, 1)
    return (loss_sum / seen).item(), (correct.float() / seen).item()


def fit(model: ImageClassifier, data: DataBundle, cfg: TrainConfig,
        paths: Optional[ProjectPaths] = None, run_name: Optional[str] = None,
        verbose: bool = True) -> FitResult:
    """Fine-tune ``model`` and return its history; the model ends on its best weights.

    Model selection uses the validation split. With ``paths`` given and
    ``cfg.save_checkpoints`` on, this writes

    * ``checkpoints/<run>_best.pt``      - best weights (kept),
    * ``checkpoints/<run>_last.pt``      - full state for resuming (removed when done),
    * ``results/metrics/<run>_history.csv`` and ``<run>_training.json``.
    """
    device = next(model.parameters()).device
    run_name = run_name or cfg.model_name
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = len(data.train)
    total_steps = cfg.epochs * steps_per_epoch
    if cfg.max_steps:
        total_steps = min(total_steps, cfg.max_steps)
    scheduler = build_scheduler(optimizer, total_steps, int(round(cfg.warmup_ratio * total_steps)))
    scaler = make_grad_scaler(device, cfg.amp)
    sig = _signature(cfg, steps_per_epoch)

    save = bool(cfg.save_checkpoints and paths is not None)
    if save:
        best_path = paths.checkpoints / f"{run_name}_best.pt"
        last_path = paths.checkpoints / f"{run_name}_last.pt"
        summary_path = paths.metrics / f"{run_name}_training.json"
        history_path = paths.metrics / f"{run_name}_history.csv"

    history: list[dict] = []
    start_epoch, global_step = 1, 0
    best_val_acc, best_epoch, time_before = -1.0, 0, 0.0
    best_state = None

    # ---------------- resume or skip ----------------
    if save and cfg.resume:
        if summary_path.exists() and best_path.exists():
            summary = load_json(summary_path)
            if summary.get("completed") and summary.get("signature") == sig:
                state = torch.load(best_path, map_location="cpu", weights_only=False)
                model.load_state_dict(state["model_state"])
                hist = pd.read_csv(history_path) if history_path.exists() else pd.DataFrame()
                if verbose:
                    print(f"'{run_name}' is already trained ({summary['epochs_run']} epochs, "
                          f"best val acc {summary['best_val_acc']:.4f}); loaded its best checkpoint.\n"
                          "Set RESUME = False to train it again from scratch.")
                return FitResult(hist, summary["best_val_acc"], summary["best_epoch"],
                                 summary["train_time_s"], summary["epochs_run"], summary["steps"])
        if last_path.exists():
            state = torch.load(last_path, map_location="cpu", weights_only=False)
            if state.get("signature") == sig:
                model.load_state_dict(state["model_state"])
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                scaler.load_state_dict(state["scaler"])
                history = state["history"]
                start_epoch = state["epoch"] + 1
                global_step = state["global_step"]
                best_val_acc, best_epoch = state["best_val_acc"], state["best_epoch"]
                time_before = state["train_time_s"]
                if verbose:
                    print(f"Resuming '{run_name}' from epoch {start_epoch}/{cfg.epochs}.")
            elif verbose:
                print(f"Found an unfinished '{run_name}' run with different settings; starting fresh.")

    if verbose and start_epoch == 1:
        print(f"Fine-tuning '{run_name}': {cfg.epochs} epoch{'s' if cfg.epochs != 1 else ''} x "
              f"{steps_per_epoch} steps "
              f"(batch {cfg.batch_size}, lr {cfg.lr}, {total_steps} steps in total)")

    # ---------------- training ----------------
    session_start = time.perf_counter()
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc, steps = train_one_epoch(
            model, data.train, optimizer, scheduler, scaler, criterion, device, cfg, epoch,
            step_offset=global_step, verbose=verbose)
        global_step += steps
        is_last = epoch == cfg.epochs or bool(cfg.max_steps and global_step >= cfg.max_steps)
        do_eval = is_last or (cfg.eval_every > 0 and epoch % cfg.eval_every == 0)

        val_loss = val_acc = float("nan")
        if do_eval:
            val_loss, val_acc = evaluate_loss_acc(model, data.val, criterion, device, cfg.amp)
        history.append(dict(epoch=epoch, step=global_step, train_loss=train_loss,
                            train_acc=train_acc, val_loss=val_loss, val_acc=val_acc,
                            lr=optimizer.param_groups[0]["lr"],
                            epoch_time_s=time.perf_counter() - t0))

        improved = do_eval and val_acc > best_val_acc
        if improved:
            best_val_acc, best_epoch = val_acc, epoch
            if save:
                torch.save(dict(model_name=cfg.model_name, arch=model.arch, config=cfg.to_dict(),
                                epoch=epoch, val_acc=val_acc, classes=list(data.classes),
                                model_state=model.state_dict()), best_path)
            else:
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

        elapsed = time_before + (time.perf_counter() - session_start)
        if save:
            pd.DataFrame(history).to_csv(history_path, index=False)
            if not is_last:
                torch.save(dict(signature=sig, epoch=epoch, global_step=global_step,
                                history=history, best_val_acc=best_val_acc, best_epoch=best_epoch,
                                train_time_s=elapsed, model_state=model.state_dict(),
                                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                scaler=scaler.state_dict()), last_path)
        if verbose:
            val_txt = f"val loss {val_loss:.4f} acc {val_acc:.4f}" if do_eval else "val skipped"
            print(f"Epoch {epoch}/{cfg.epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
                  f"{val_txt} | {format_duration(history[-1]['epoch_time_s'])}"
                  + ("  <- best" if improved else ""))
        if is_last:
            break

    train_time = time_before + (time.perf_counter() - session_start)

    # ---------------- finish: restore the best weights ----------------
    if save and best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=False)["model_state"])
    elif best_state is not None:
        model.load_state_dict(best_state)

    result = FitResult(pd.DataFrame(history), best_val_acc, best_epoch, train_time,
                       len(history), global_step)
    if save:
        save_json(dict(run_name=run_name, completed=True, signature=sig, config=cfg.to_dict(),
                       **result.summary(), epochs_run=result.epochs_run), summary_path)
        if last_path.exists():
            last_path.unlink()  # free Drive space - the best checkpoint is kept
    if verbose:
        print(f"Done: best val acc {best_val_acc:.4f} (epoch {best_epoch}) in {format_duration(train_time)}.")
    return result


def train_model(cfg: TrainConfig, paths: ProjectPaths, device, run_name: Optional[str] = None,
                verbose: bool = True):
    """Data + model + ``fit`` in one call. Returns ``(model, data, fit_result)``."""
    data = build_dataloaders(cfg, paths.data)
    model = build_model(cfg.model_name, pretrained=cfg.pretrained, arch=cfg.arch).to(device)
    result = fit(model, data, cfg, paths, run_name, verbose)
    return model, data, result
